"""Build each captured function with a fresh compiler cache and a dedicated process."""

import importlib.util
import os
from pathlib import Path
import struct
import sys

import torch


def variant(key, name):
    spec = importlib.util.spec_from_file_location(key, Path(name + ".py").resolve())
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


def compile_one(name):
    if name.startswith("ll"):
        from b12x.comm.pcie._oneshot_cute import _get_oneshot_launcher_cached

        _get_oneshot_launcher_cached(
            "bfloat16",
            2,
            int(name[-1]),
            True,
            True,
            0,
            "tp2_remote_push",
            256,
            0,
            False,
            0,
            False,
        )
        return b"_OneshotLaunch"
    if name == "attcut":
        import b12x.attention.paged

        mod = variant("b12x.attention.paged._selected_forward", name)

        def buf(*shape, dtype):
            return torch.empty(shape, dtype=dtype, device="cuda")

        q = buf(256, 16, 256, dtype=torch.bfloat16)
        cache = buf(256, 64, 1, 256, dtype=torch.float8_e4m3fn)
        scale = buf(256, 64, 1, 2, dtype=torch.float32)
        req = buf(256, dtype=torch.int32)
        mod._compile(
            query=q,
            key_cache=cache,
            value_cache=cache,
            request_ids=req,
            direct_output=True,
            return_lse=True,
            kv_warps=4,
            selected_forward_fp8=False,
            selection_width=2048,
            key_scales=scale,
            value_scales=scale,
        )
        return b"SelectedPositionPagedForwardKernel"
    import b12x.moe._shared.kernels

    mod = variant("b12x.moe._shared.kernels.w4a8_sm89", name)
    if name == "wide":
        mod._compile_fc1(
            0,
            True,
            768,
            2048,
            10,
            "clamped_relu2",
            None,
            False,
            True,
            "fp8",
            one_tile=True,
            num_experts=512,
            w12c=True,
            w13c_coalesced_epilogue=True,
            relu2_clamp_scale=16.0,
        )
        return b"Sm89PrefillFc1Kernel"
    if name == "second":
        mod._compile_fc2(
            0,
            True,
            768,
            2048,
            10,
            "fp8",
            "atomic_f32",
            prefill_v2=False,
            num_experts=512,
        )
        return b"Sm89PrefillFc2Kernel"
    raise ValueError(name)


def extract(path, symbol):
    candidates = []
    for obj in path.rglob("*.o"):
        raw = obj.read_bytes()
        start = raw.find(b"\x7fELF", 1)
        if start < 0 or symbol not in raw[start:]:
            continue
        b = raw[start:]
        off = struct.unpack_from("<Q", b, 32)[0]
        ent, num = struct.unpack_from("<HH", b, 54)
        assert ent == 56 and num > 0 and off + ent * num <= len(b)
        data = b[: off + ent * num]
        if symbol in data:
            candidates.append(data)
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected one matching cubin for {symbol!r}, got {len(candidates)}"
        )
    return candidates[0]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.cuda.set_device(0)
    name = sys.argv[1]
    symbol = compile_one(name)
    data = extract(Path(os.environ["B12X_COMPILE_CACHE_DIR"]), symbol)
    with open(name + ".cubin", "xb") as out:
        out.write(data)
