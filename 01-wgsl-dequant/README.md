# 01 · Q4_0 / Q8_0 dequantization in WGSL

## Problem

GGML stores weights in blocks of 32 with one f16 scale. A block is 18 bytes (Q4_0) or 34 bytes (Q8_0), so it does not fit WGSL's 4-byte storage types. I wanted the smallest WGSL kernel that unpacks both formats on any Vulkan GPU, a check that it is exactly right, and an honest throughput number on my own card.

## Method

- `src/main.rs` (Rust, wgpu 29 on Vulkan) holds one shader with two entry points. The buffer is read as `array<u32>` and single bytes are pulled out with shifts. The scale goes through `unpack2x16float`. Q4_0 runs one thread per packed byte, which writes 2 weights. Q8_0 runs one thread per weight. Dispatch is 2D because 2M blocks need more than 65,535 workgroups.
- `reference.py` dequantizes the same bytes with NumPy. It is written from the block layout in GGML's `ggml-common.h` (MIT), with no code copied, and it shares nothing with the shader.
- `test_dequant.py` generates 4,096 random blocks per format in Rust. Every 64th block gets an f16 **subnormal** scale. The test runs the kernel and requires the GPU output to equal the reference **bit for bit** for every normal scale. Exact equality is expected: an f16 scale times an integer in [-128, 127] fits in f32's 24-bit mantissa. The test also checks the reference against hand-computed values.

## Results

Machine: AMD Radeon RX 6600 XT (Vulkan, driver 32.0.21045.29003), Intel i5-12600K, Windows 11. Measured 2026-12-10 around 19:20 CET with rustc 1.100.1, Python 3.13.2 and NumPy 2.5.4.

**Correctness** (`python test_dequant.py`):

| format | weights compared (normal scale) | equal bit for bit | weights with f16 subnormal scale |
|---|---|---|---|
| Q4_0 | 128,960 | all | 2,112, all exact (not flushed to zero) |
| Q8_0 | 128,800 | all | 2,272, all exact |

Mutation check: changing the Q4_0 offset from `- 8` to `- 7` in the shader makes the test fail with 64,480 mismatches.

**Throughput**: 67,108,864 weights (2,097,152 blocks) per dispatch. Bytes = blocks read + f32 written. Each line below is one run of 30 timed iterations, median shown with [min, max].

`./target/release/wgsl-dequant bench 2097152 30 20`: 20 dispatches per submit, one wait (sustained rate).

| format | run | median ms / dispatch [min, max] | G weights/s (median) | GB/s (median) |
|---|---|---|---|---|
| Q4_0 | 1 | 4.545 [1.757, 9.669] | 14.77 | 67.4 |
| Q4_0 | 2 | 4.141 [1.809, 9.307] | 16.21 | 73.9 |
| Q4_0 | 3 | 4.504 [2.112, 10.668] | 14.90 | 68.0 |
| Q8_0 | 1 | 5.367 [1.865, 12.532] | 12.50 | 63.3 |
| Q8_0 | 2 | 6.142 [1.931, 10.754] | 10.93 | 55.3 |
| Q8_0 | 3 | 6.275 [1.869, 11.452] | 10.69 | 54.1 |

`./target/release/wgsl-dequant bench 2097152 30 1`: one dispatch per submit, waiting each time. The median is 11.0 to 17.7 ms and the max reaches 205 ms. Waiting on the GPU after every call is mostly noise on this machine.

The same bytes on the CPU with the NumPy reference (`python reference.py bench 2097152 10`, single thread, 2 runs): Q4_0 345.7 to 351.5 ms (0.19 G weights/s), Q8_0 216.4 to 269.5 ms (0.25 to 0.31 G weights/s).

What the numbers say: batching dispatches roughly triples the median rate on this card. The best single dispatch (1.76 ms for Q4_0, so about 166 GB/s of traffic) is 2.5 times faster than the median. The kernel is not the limit for most of that gap, and I have not found what is.

## Reproduce

Needs Rust (cargo), Python 3 with NumPy, and a GPU with a Vulkan driver.

```
cargo build --release
python test_dequant.py
./target/release/wgsl-dequant bench 2097152 30 20
python reference.py bench 2097152 10
```

## Limits

- Times are wall-clock around submit + wait, not GPU timestamp queries. They include driver and queue overhead.
- The card also drives the desktop. I did not check whether other processes were using the GPU during the runs, which may explain the wide spread between min and median.
- One GPU, one driver. The subnormal result (scales kept exact) is what this AMD Vulkan driver does. Other drivers may flush subnormals to zero, and the test would then fail on them (by design, since it reports which case happened).
- The kernel writes f32. A real inference engine fuses dequantization into the matmul and never writes the f32 weights, so this is a correctness building block and an upper-bound memory test, not an inference speed.
- The thread mapping (one byte per thread for Q4_0, one weight per thread for Q8_0, workgroups of 256) was not tuned.

Written with AI coding agents; experiments run and checked by Enzo Laurenceau.
