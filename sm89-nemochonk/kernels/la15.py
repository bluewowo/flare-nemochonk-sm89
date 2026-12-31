from pathlib import Path
import triton
import triton.language as tl
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget


def emit(file, fn, types, constants, aligned, warps, shared):
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    sig = types.split()
    assert len(fn.arg_names) == len(sig) + len(constants)
    src = ASTSource(
        fn,
        signature=dict(zip(fn.arg_names, sig + ["constexpr"] * len(constants))),
        constexprs=dict(zip(fn.arg_names[len(sig) :], constants)),
        attrs={(i,): [["tt.divisibility", 16]] for i in aligned},
    )
    obj = triton.compile(
        src,
        target=GPUTarget("cuda", 89, 32),
        options={"num_warps": warps, "num_stages": 3},
    )
    assert obj.metadata.shared <= shared, (file, obj.metadata.shared)
    assert (
        not obj.metadata.global_scratch_size and not obj.metadata.profile_scratch_size
    )
    Path(file).write_bytes(obj.asm["cubin"])


from triton.language.extra.cuda import libdevice


@triton.jit(do_not_specialize=["num_tokens"])
def n4_exact(
    x_ptr,
    out_q_ptr,
    out_s_ptr,
    unused_ptr,
    x_row_stride,
    num_tokens,
    clamp_scale,
    inv_clamp_scale,
):
    WIDTH: tl.constexpr = 2048
    BLOCK_COLS: tl.constexpr = 2048
    row = tl.program_id(0).to(tl.int64)
    if row >= num_tokens:
        return
    groups_local = tl.arange(0, 64)
    col_base = 0
    offs_2d = groups_local[:, None] * 32 + tl.arange(0, 32)[None, :]
    cols_2d = col_base + offs_2d
    x = tl.load(x_ptr + row * x_row_stride + cols_2d).to(tl.float32)
    clamped = clamp_scale * libdevice.tanh(x * inv_clamp_scale)
    relu = tl.maximum(0.0, clamped, tl.PropagateNan.ALL)
    y_bf16 = (relu * relu).to(tl.bfloat16)
    y = y_bf16.to(tl.float32)

    amax = tl.max(tl.abs(y), axis=1)
    scaled_max = libdevice.div_rn(amax, 448.0)
    bits = scaled_max.to(tl.int32, bitcast=True)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    round_up = (mantissa != 0) & ((exponent != 0) | (mantissa > 0x400000))
    e8m0 = tl.where(amax == 0.0, 127, tl.minimum(exponent + round_up.to(tl.int32), 254))
    inv_bits = tl.where(e8m0 == 254, 0x00400000, (254 - e8m0) << 23)
    inv_scale = tl.where(amax == 0.0, 0.0, inv_bits.to(tl.float32, bitcast=True))
    q = tl.maximum(tl.minimum(y * inv_scale[:, None], 448.0), -448.0)
    wf = q.to(tl.float8e4nv, fp_downcast_rounding="rtne").to(tl.float32)
    e_u8 = e8m0.to(tl.uint32)
    sc32 = tl.where(
        e_u8 == 0,
        tl.full(e_u8.shape, 2.0**-127, tl.float32),
        (e_u8 << 23).to(tl.float32, bitcast=True),
    )
    val = wf * sc32[:, None]
    amax2 = tl.max(tl.abs(val))
    sc = tl.maximum(amax2 / 448.0, 1e-12)
    tl.store(out_s_ptr + row, sc)
    qout = (val * (1.0 / sc)).to(tl.float8e4nv)
    tl.store(out_q_ptr + row * WIDTH + cols_2d, qout)


@triton.jit
def nscore(
    q_ptr,
    w_ptr,
    k_ptr,
    ks_ptr,
    k_start_ptr,
    k_end_ptr,
    out_ptr,
    q_stride_row,
    w_stride_row,
    num_k_tiles,
    Q_ROWS,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
    CHUNK_K: tl.constexpr,
    TILE_Q: tl.constexpr,
    ST: tl.constexpr,
):
    qb = tl.program_id(0)
    kb = tl.program_id(1)
    q0 = qb * TILE_Q
    offs_q = q0 + tl.arange(0, TILE_Q)
    q_valid = offs_q < Q_ROWS
    ks = tl.load(k_start_ptr + offs_q, mask=q_valid, other=0)
    ke = tl.load(k_end_ptr + offs_q, mask=q_valid, other=0)
    max_ke = tl.max(ke, axis=0)
    min_ks = tl.min(ks, axis=0)
    start_c = min_ks // CHUNK_K
    end_c = tl.cdiv(max_ke, CHUNK_K)
    if start_c + kb >= end_c:
        return

    q_tile = q0 // BLOCK_Q
    q_local0 = q0 - q_tile * BLOCK_Q
    offs_qh = tl.arange(0, TILE_Q * NUM_HEADS)
    q_idx = q0 + (offs_qh // NUM_HEADS)
    h_idx = offs_qh % NUM_HEADS
    offs_d = tl.arange(0, HEAD_DIM)
    qh_valid = q_idx < Q_ROWS
    q_mat = tl.load(
        q_ptr
        + q_idx[:, None].to(tl.int64) * q_stride_row
        + h_idx[:, None].to(tl.int64) * HEAD_DIM
        + offs_d[None, :],
        mask=qh_valid[:, None],
        other=0.0,
    )
    offs_h = tl.arange(0, NUM_HEADS)
    w_mat = tl.load(
        w_ptr + offs_q[:, None].to(tl.int64) * w_stride_row + offs_h[None, :],
        mask=q_valid[:, None],
        other=0.0,
    ).to(tl.float32)

    for ix in tl.range(start_c + kb, end_c, tl.num_programs(1), num_stages=ST):
        k0 = ix * CHUNK_K
        offs_k = k0 + tl.arange(0, CHUNK_K)
        k_tile = k0 // BLOCK_K
        k_local = k0 - k_tile * BLOCK_K
        out_base = (
            q_tile.to(tl.int64) * num_k_tiles * (BLOCK_Q * BLOCK_K)
            + k_tile.to(tl.int64) * (BLOCK_Q * BLOCK_K)
            + (q_local0 + tl.arange(0, TILE_Q))[:, None].to(tl.int64) * BLOCK_K
            + k_local.to(tl.int64)
            + tl.arange(0, CHUNK_K)[None, :]
        )
        k_mat = tl.load(
            k_ptr + offs_k[:, None].to(tl.int64) * HEAD_DIM + offs_d[None, :]
        )
        dots = tl.dot(q_mat, tl.trans(k_mat), out_dtype=tl.float32)
        s_v = tl.load(ks_ptr + offs_k).to(tl.float32)
        dots3 = tl.reshape(dots, (TILE_Q, NUM_HEADS, CHUNK_K))
        acc = tl.sum(tl.maximum(dots3, 0.0) * w_mat[:, :, None], axis=1) * s_v[None, :]
        valid = (offs_k[None, :] >= ks[:, None]) & (offs_k[None, :] < ke[:, None])
        acc = tl.where(valid, acc, float("-inf"))
        tl.store(out_ptr + out_base, acc, mask=q_valid[:, None])


if __name__ == "__main__":
    emit(
        "fused4.cubin",
        n4_exact,
        "*bf16 *fp8e4nv *fp32 *fp32 i32 i32 fp32 fp32",
        [],
        range(5),
        4,
        16,
    )
    emit(
        "score.cubin",
        nscore,
        "*fp8e4nv *fp32 *fp8e4nv *fp32 *i32 *i32 *fp32 i32 i32 i32 i32",
        [4, 128, 32, 256, 64, 32, 2],
        [*range(8), 9, 10],
        4,
        28928,
    )
