"""NumPy reference for GGML Q4_0 / Q8_0 dequantization (written from the block layout, not copied).

python reference.py bench [n_blocks] [iters]  -> CPU throughput of this reference, one JSON line per format.
"""
import json
import sys
import time

import numpy as np

BLOCK_BYTES = {"q4_0": 18, "q8_0": 34}


def scales(raw: bytes, fmt: str) -> np.ndarray:
    b = np.frombuffer(raw, np.uint8).reshape(-1, BLOCK_BYTES[fmt])
    return b[:, :2].copy().view(np.float16).astype(np.float32)  # shape (n, 1)


def dequant(raw: bytes, fmt: str) -> np.ndarray:
    b = np.frombuffer(raw, np.uint8).reshape(-1, BLOCK_BYTES[fmt])
    d = scales(raw, fmt)
    if fmt == "q4_0":
        qs = b[:, 2:]
        q = np.concatenate([(qs & 0xF).astype(np.int8) - 8, (qs >> 4).astype(np.int8) - 8], axis=1)
    else:
        q = b[:, 2:].view(np.int8)
    return (q.astype(np.float32) * d).ravel()


if __name__ == "__main__" and sys.argv[1:2] == ["bench"]:
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 1 << 21
    iters = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    rng = np.random.default_rng(1)
    for fmt in ("q4_0", "q8_0"):
        raw = rng.integers(0, 256, n * BLOCK_BYTES[fmt], dtype=np.uint8)
        raw.reshape(n, -1)[:, :2] = np.array([0.01], np.float16).view(np.uint8)  # finite scales
        raw = raw.tobytes()
        dequant(raw, fmt)
        ms = []
        for _ in range(iters):
            t0 = time.perf_counter()
            dequant(raw, fmt)
            ms.append((time.perf_counter() - t0) * 1e3)
        ms.sort()
        med = ms[iters // 2]
        print(json.dumps({"impl": "numpy", "fmt": fmt, "n_weights": n * 32, "iters": iters, "median_ms": round(med, 3),
                          "gweights_per_s": round(n * 32 / med / 1e6, 2)}))
