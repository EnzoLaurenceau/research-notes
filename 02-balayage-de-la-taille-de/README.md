# 02 · Workgroup size sweep for a Q8_0 matrix-vector kernel

## Problem

Piece 01 dequantized Q8_0 weights with workgroups of 256 and never asked whether 256 was a good choice. Here the question is narrower and closer to inference: for a WGSL kernel that computes y = W x with W in Q8_0, how does the time change with the workgroup size, on one real GPU? Piece 01 also timed with the wall clock and got a wide spread, so this one uses GPU timestamp queries.

## Method

- `src/main.rs` (Rust, wgpu 29 on Vulkan) builds one shader per workgroup size: 32, 64, 128, 256, 512 and 1024 (sizes above the adapter's limit are skipped). One workgroup computes one row. Each thread adds 4 weights at a time with a stride of 4 × size, then a tree reduction in workgroup memory adds the partial sums. The Q8_0 block layout (f16 scale, then 32 × i8, 34 bytes) is taken from GGML's `ggml-common.h` (MIT); no code was copied.
- `sweep` uploads one deterministic matrix and runs 5 rounds. Each round visits the six sizes in a shuffled order and takes 10 samples per size. A sample is one compute pass of 20 dispatches, timed by a timestamp at the start and end of the pass, divided by 20. Wall time around submit and wait is recorded too.
- `test_matvec.py` runs every size on a 300 × 4096 matrix and compares y with a NumPy float64 reference. The GPU adds in f32 and in a different order per size, so equality is not expected. The tolerance is 16 × eps(f32) × Σ|W_ij x_j| per row.
- `trace_lag.py` reads the per-sample trace (`WG_TRACE=1`) and counts timing samples that belong to the wrong size (see Results).

## Results

Machine: AMD Radeon RX 6600 XT, Vulkan, driver reported by wgpu as "26.11.2 (AMD proprietary shader compiler)", Intel i5-12600K, Windows 11. Measured 2026-12-11 between 08:47 and 08:52 CET with rustc 1.100.1, Python 3.13.2, NumPy 2.5.4.

**Correctness** (`python test_matvec.py`, 2026-12-11): all six sizes are within tolerance on all 300 rows. The largest error is 3.1e-05, which is 0.5 % of the tolerance. Two mutations make the test fail with all 300 rows over tolerance: using `x[c + 2]` instead of `x[c + 3]` for the fourth weight, and stopping the reduction one step early.

**Sweep** (`./target/release/wg-sweep sweep <rows> 4096 5 10 20`, 2026-12-11). Columns = 4096. GPU time per dispatch, median of 50 samples, with [min, max]. GB/s = bytes of W, x and y divided by the median. Each shape was run twice; the table shows run 1, and run 2's median is within 3.5 % of it on every line.

| workgroup size | 1024 rows (4.5 MB) | GB/s | 4096 rows (17.8 MB) | GB/s | 16384 rows (71.3 MB) | GB/s |
|---|---|---|---|---|---|---|
| 32 | 0.0175 ms [0.0171, 0.0183] | 255.8 | 0.0516 [0.0497, 0.0570] | 346.3 | 0.3315 [0.3167, 0.4784] | 215.4 |
| 64 | **0.0155** [0.0154, 0.0168] | 288.0 | **0.0515** [0.0493, 0.0565] | 346.5 | **0.2981** [0.2961, 0.4573] | 239.4 |
| 128 | 0.0204 [0.0202, 0.0228] | 219.4 | 0.0726 [0.0712, 0.0748] | 246.1 | 0.3424 [0.3329, 0.4022] | 208.5 |
| 256 | 0.0426 [0.0425, 0.0454] | 105.1 | 0.1621 [0.1618, 0.1693] | 110.2 | 0.6885 [0.6728, 0.9059] | 103.7 |
| 512 | 0.0754 [0.0753, 0.0828] | 59.3 | 0.3008 [0.3000, 0.3032] | 59.4 | 1.2081 [1.2042, 1.5666] | 59.1 |
| 1024 | 0.2736 [0.2736, 0.2773] | 16.4 | 1.0902 [1.0873, 1.1042] | 16.4 | 4.3667 [4.3397, 4.7509] | 16.3 |

What the numbers say:

- 64 is the fastest size for all three shapes and 32 is close behind. 256, the size piece 01 used without checking, is 2.3 to 3.1 times slower than 64 here.
- From 256 upward the rate in GB/s does not depend on the matrix size: 16.4 GB/s for size 1024 at every shape. The time grows with the number of rows, not the bytes, so something per workgroup sets the cost, not memory. I did not profile it. A guess I have not tested: the tree reduction runs log2(size) steps, each behind a barrier, and with one row per workgroup there is little other work to hide them.
- 346 GB/s for the 17.8 MB matrix is above the 256 GB/s of GDDR6 bandwidth that AMD lists for this card. The card also has a 32 MB cache and the same matrix is read 20 times per sample, so it is probably served from that cache. The 71.3 MB matrix does not fit and reaches 239 GB/s. Both are deductions from the spec sheet, not measured cache hits.
- Wall time is 1 to 34 % above GPU time; the gap matters most for the shortest kernels (0.0207 against 0.0155 ms for size 64 on 1024 rows).

**A timing pitfall found on the way.** In a first version, the first sample after a size switch often reported the previous size's time, while the wall time was correct. With the per-sample trace and `trace_lag.py` on 1024 × 4096 (2026-12-11, 29 switches per run, two runs each):

| how the timestamps are read back (`WG_TS`) | switches reporting the previous size |
|---|---|
| `same`: resolve in the same command buffer as the pass | 25, 25 |
| `second`: resolve only in a new submit after the wait | 21, 24 |
| `both`: resolve in the same command buffer and again after the wait, read the second | 0, 0 |

A new query set per call (`WG_FRESH_QS=1`) gave the same pattern: 25/24, 23/23, 0/0. The code uses `both`. With it, the [min, max] ranges above are tight; in the first version, the max of size 32 on 1024 rows was 0.274 ms, which is size 1024's time. Medians barely move, because only 1 sample in 10 is wrong, but min and max are wrong and so is any single-shot timing. I do not know whether this comes from wgpu, the driver, or my use of the API.

## Reproduce

Needs Rust (cargo), Python 3 with NumPy, and a GPU with a Vulkan driver and timestamp queries.

```
cargo build --release
python test_matvec.py
./target/release/wg-sweep sweep 1024 4096 5 10 20
./target/release/wg-sweep sweep 4096 4096 5 10 20
./target/release/wg-sweep sweep 16384 4096 5 10 20
WG_TRACE=1 WG_TS=same ./target/release/wg-sweep sweep 1024 4096 5 10 20 2> trace.jsonl
python trace_lag.py trace.jsonl
```

## Limits

- One GPU, one driver, one column count (4096). A different card or a wider row changes where the best size sits.
- One kernel design. A kernel that gives several rows to one workgroup, or reduces with subgroup operations, would likely change the curve for the large sizes. That is the next thing to test, not a result.
- The card also drives the desktop. I did not check other GPU users during the runs.
- The same matrix is read 20 times per sample, so the two smaller shapes measure a warm cache, not a cold read from memory as in single-token inference.
- The timestamp pitfall is described as I observed it, with no root cause. `trace_lag.py` uses a simple rule (within 10 % of the previous size's median and more than 15 % from its own) and can miss a switch between two sizes with close times, such as 32 and 64.

Written with AI coding agents; experiments run and checked by Enzo Laurenceau.
