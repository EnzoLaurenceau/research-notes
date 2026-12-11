"""GPU output must equal the NumPy reference bit for bit on blocks with a normal f16 scale.

Run: python test_dequant.py   (or pytest). Needs cargo and a Vulkan GPU.
"""
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from reference import dequant, scales

HERE = Path(__file__).parent


def test_reference_on_hand_block():
    # Q4_0: d = 0.5, qs[0] = 0x9F -> low nibble 15 -> (15-8)*0.5 = 3.5 at x[0], high nibble 9 -> 0.5 at x[16].
    raw = np.float16(0.5).tobytes() + bytes([0x9F] + [0x88] * 15)
    x = dequant(raw, "q4_0")
    assert x[0] == 3.5 and x[16] == 0.5 and x[1] == 0.0
    # Q8_0: d = 0.25, q = -128 and 127.
    raw = np.float16(0.25).tobytes() + bytes([0x80, 0x7F] + [0] * 30)
    x = dequant(raw, "q8_0")
    assert x[0] == -32.0 and x[1] == 31.75


def run_gpu_check(n_blocks=4096):
    with tempfile.TemporaryDirectory() as d:
        out = subprocess.run(["cargo", "run", "--release", "--quiet", "--", "check", d, str(n_blocks)],
                             cwd=HERE, check=True, capture_output=True, text=True).stdout
        info = json.loads(out.strip().splitlines()[-1])
        res = {}
        for fmt in ("q4_0", "q8_0"):
            raw = (Path(d) / f"{fmt}.blocks").read_bytes()
            gpu = np.fromfile(Path(d) / f"{fmt}.f32", np.float32)
            res[fmt] = (raw, gpu)
    return info, res


def test_gpu_matches_reference():
    info, res = run_gpu_check()
    for fmt, (raw, gpu) in res.items():
        ref = dequant(raw, fmt)
        d = np.abs(scales(raw, fmt).ravel())
        sub = np.repeat((d > 0) & (d < np.float32(2.0**-14)), 32)  # f16 subnormal scale
        assert gpu.shape == ref.shape
        assert np.array_equal(gpu[~sub], ref[~sub]), f"{fmt}: {(gpu[~sub] != ref[~sub]).sum()} mismatches on normal scales"
        exact = np.array_equal(gpu[sub], ref[sub])
        flushed = bool(np.all(gpu[sub] == 0))
        print(f"{info['gpu']} {fmt}: {(~sub).sum()} weights exact; {sub.sum()} weights with subnormal scale: "
              f"{'exact' if exact else 'flushed to zero' if flushed else 'other mismatch'}")


if __name__ == "__main__":
    test_reference_on_hand_block()
    test_gpu_matches_reference()
    print("ok")
