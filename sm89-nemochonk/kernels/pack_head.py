"""Pack one TP2 rank of row-major BF16 LM head weights for nv.cu."""

from pathlib import Path
import sys
import numpy as np

if not __debug__:
    raise RuntimeError("Packing requires validation")


def pack(w, base):
    if tuple(w.shape) != (131072, 3072) or w.dtype != np.dtype("<u2"):
        raise ValueError("Expected a 131072 x 3072 little-endian BF16 head")
    base.mkdir(mode=0o700)
    ix = np.arange(384).reshape(192, 2)
    idx = np.r_[ix[:128, 0], ix[:128, 1], ix[128:, 0], ix[128:, 1]]
    cnt = 0
    with open(base / "normal", "xb") as file, open(base / "exception", "xb") as fb:
        for i in range(0, len(w), 1024):
            x = w[i : i + 1024].reshape(-1, 384, 8)[:, idx].copy()
            e = (x >> 8) & 127
            high = (((e - 54) & 7) | ((x >> 12) & 8)).astype("B")
            meta = (
                (high[:, :, ::2] | (high[:, :, 1::2] << 4))
                .copy()
                .view("<u4")
                .reshape(-1, 384)
            )
            bad = np.any((e < 54) | (e > 61), axis=2) | (meta == 0)
            low = (x & 255).astype("B").view("<u8").reshape(-1, 384)
            decoded = (
                (x & 255)
                | (((high.astype("H") & 7) + 54) << 8)
                | ((high.astype("H") & 8) << 12)
            )
            assert np.array_equal(decoded[~bad], x[~bad])
            exc = x[bad].copy()
            exc.tofile(fb)
            low[bad] = np.arange(cnt, cnt + len(exc))
            meta[bad] = 0
            cnt += len(exc)
            out = np.empty((len(x), 1152), dtype="<u4")
            out[:, :768] = low.view("<u4")
            out[:, 768:] = meta
            out.tofile(file)
    print("BF12 exceptions", cnt, flush=True)
    lut = np.arange(256)
    f = np.where(
        (lut & 127) < 8,
        (lut & 7) * 2.0**-9,
        (1 + (lut & 7) / 8) * np.exp2(((lut & 127) >> 3) - 7),
    ) * np.where(lut < 128, 1, -1)
    q = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype="f")
    mid = (q[1:] + q[:-1]) / 2
    with open(base / "four", "xb") as file:
        num = den = 0.0
        for i in range(0, len(w), 1024):
            y = (w[i : i + 1024].astype("I") << 16).view("f").reshape(-1, 192, 16)
            raw = abs(y).max(axis=-1, keepdims=True) / 6 * 2048
            assert np.max(raw) <= 448
            si = np.searchsorted((f[:126] + f[1:127]) / 2, raw).astype("B")
            scale = f[si].astype("f") / 2048
            assert np.isfinite(scale).all()
            v = np.searchsorted(mid, abs(y) / np.maximum(scale, 1e-20)).astype("B") | (
                np.signbit(y).astype("B") << 3
            )
            recon = q[v & 7] * np.where(v & 8, -1.0, 1.0) * scale
            num += np.square(recon - y).sum()
            den += np.square(y).sum()
            out = np.empty((len(y), 1728), dtype="B")
            out[:, :1536] = (v[:, :, ::2] | (v[:, :, 1::2] << 4)).reshape(-1, 1536)
            out[:, 1536:] = si.reshape(-1, 192)
            out.tofile(file)
    print("E2M1 E4M3 block16 relative rms", np.sqrt(num / den), flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: pack_head.py rank.bf16 output_directory")
    pack(
        np.memmap(sys.argv[1], mode="r", dtype="<u2").reshape(131072, 3072),
        Path(sys.argv[2]),
    )
