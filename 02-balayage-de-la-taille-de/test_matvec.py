"""Every workgroup size must give the same y = W x as a NumPy float64 reference.

Run: python test_matvec.py   (or pytest). Needs cargo and a Vulkan GPU.
The GPU sums in f32 in a different order for each workgroup size, so the check is a tolerance:
16 * eps(f32) * sum|W x|, far below the 2 * cols * eps worst case and still about 200 times the observed error.
"""
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
BLOCK = np.dtype([("d", "<f2"), ("q", "i1", 32)])  # GGML Q8_0 block, 34 bytes


def reference(w_bytes, x, rows, cols):
    b = np.frombuffer(w_bytes, BLOCK).reshape(rows, cols // 32)
    W = b["q"].astype(np.float64) * b["d"].astype(np.float64)[:, :, None]
    return W.reshape(rows, cols) @ x.astype(np.float64), np.abs(W.reshape(rows, cols)) @ np.abs(x.astype(np.float64))


def test_reference_on_hand_block():
    raw = np.float16(0.5).tobytes() + bytes([2, 0xFE] + [0] * 30)  # q = 2, -2
    x = np.zeros(32, np.float32)
    x[0], x[1] = 3.0, 1.0
    y, _ = reference(raw, x, 1, 32)
    assert y[0] == 0.5 * (2 * 3.0 - 2 * 1.0)


def run_check(rows=300, cols=4096):
    with tempfile.TemporaryDirectory() as d:
        out = subprocess.run(["cargo", "run", "--release", "--quiet", "--", "check", d, str(rows), str(cols)],
                             cwd=HERE, check=True, capture_output=True, text=True).stdout
        info = json.loads(out.strip().splitlines()[-1])
        w = (Path(d) / "w.q8_0").read_bytes()
        x = np.fromfile(Path(d) / "x.f32", np.float32)
        ys = {s: np.fromfile(Path(d) / f"y_{s}.f32", np.float32) for s in info["sizes"]}
    return info, w, x, ys


def test_every_workgroup_size_matches_reference():
    info, w, x, ys = run_check()
    rows, cols = info["rows"], info["cols"]
    ref, mag = reference(w, x, rows, cols)
    tol = 16 * np.finfo(np.float32).eps * mag  # far tighter than the 2*cols*eps worst case; see README
    assert len(ys) >= 4, info
    for s, y in ys.items():
        err = np.abs(y - ref)
        bad = int((err > tol).sum())
        print(f"wg={s}: max |err| = {err.max():.3e}, max err/tol = {(err / tol).max():.4f}, rows over tolerance = {bad}")
        assert bad == 0, f"workgroup size {s}: {bad} rows differ from the reference"


if __name__ == "__main__":
    test_reference_on_hand_block()
    test_every_workgroup_size_matches_reference()
    print("ok")
