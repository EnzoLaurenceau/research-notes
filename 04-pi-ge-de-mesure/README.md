# 04 · Sorting seeds before pairing them makes the confidence interval lie

## Problem

When two variants of an agent run on the same seeds, the usual way to compare them is a paired difference: for each seed, score of B minus score of A, then a mean and an interval on those differences. Pairing removes the part of the score that comes from the seed itself (an easy or a hard level), so the interval gets narrower for a good reason.

In an earlier private analysis script, each arm's per-seed scores were sorted before being zipped together. Nothing crashed and the mean difference was unchanged, which is why the bug went unnoticed. But the interval came out several times narrower than the correct one, and a difference that was not real looked significant. This piece reproduces the trap on synthetic data and measures how often it produces a false positive.

## Method

`pairing_trap.py` (Python standard library only):

- Each seed has a difficulty drawn from N(0, `seed_sd`). Arm A scores difficulty + N(0, `noise_sd`); arm B scores difficulty + `delta` + N(0, `noise_sd`). Both arms see the same difficulties.
- Three intervals on B − A, all mean ± 1.96 × standard error:
  - `paired`: zip the two lists by seed (correct).
  - `sorted`: sort each list, then zip by rank (the trap).
  - `unpaired`: Welch-style interval that ignores the shared seeds.
- With `delta = 0`, any interval that excludes zero is a false positive. The script repeats the experiment 2000 times with 30 seeds each and reports the false-positive rate and the mean half-width for four settings of `seed_sd` and `noise_sd`.
- `test_pairing_trap.py` checks two things: on the three-seed example `a = [1, 2, 3]`, `b = [3, 1, 2]`, sorting turns differences `[2, −1, −1]` into `[0, 0, 0]` while the mean stays 0; and on 1000 simulated comparisons the paired interval excludes zero between 2 % and 9 % of the time, while the sorted one does so at least 30 % of the time.

## Results

Measured 2026-12-13 on an Intel i5-12600K, Windows 11, Python 3.13.2. The full run (2000 repetitions × 4 settings) took 1.9 s. No true difference in any row:

| seed_sd | noise_sd | method | P(interval excludes 0) | mean half-width |
|---|---|---|---|---|
| 1.0 | 0.1 | paired | 0.070 | 0.050 |
| 1.0 | 0.1 | sorted | 0.193 | 0.035 |
| 1.0 | 0.1 | unpaired | 0.000 | 0.503 |
| 1.0 | 0.5 | paired | 0.070 | 0.250 |
| 1.0 | 0.5 | sorted | 0.464 | 0.096 |
| 1.0 | 0.5 | unpaired | 0.000 | 0.561 |
| 1.0 | 1.0 | paired | 0.070 | 0.499 |
| 1.0 | 1.0 | sorted | 0.589 | 0.144 |
| 1.0 | 1.0 | unpaired | 0.006 | 0.710 |
| 0.1 | 1.0 | paired | 0.070 | 0.499 |
| 0.1 | 1.0 | sorted | 0.683 | 0.107 |
| 0.1 | 1.0 | unpaired | 0.058 | 0.506 |

What the numbers say:

- The sorted interval is always the narrowest of the three, and it is wrong. With equal seed and run noise it rejects a true null 59 % of the time, against 7 % for the correct paired interval.
- The trap gets worse as run-to-run noise grows relative to the seed effect. Sorting pairs the k-th smallest score of A with the k-th smallest of B. Two sorted samples from the same distribution look alike rank by rank, so their differences are small whatever the seeds were. The more noise there is, the more sorting hides it: 19 % false positives at `noise_sd = 0.1`, 68 % at `noise_sd = 1` with almost no seed effect.
- The paired rate is the same 0.070 in all four rows. That is expected here: the paired difference cancels the seed difficulty exactly, and the run noise is the same random draws rescaled, so the ratio of mean to half-width does not change between rows.
- Unpaired intervals are valid but wide when the seed effect dominates (0 % false positives, half-width 10 times the paired one at `noise_sd = 0.1`). That cost is what pairing is for, and it is what the sorted version pretends to buy for free.

A quick check for this bug in someone else's analysis: shuffle one arm's seeds and recompute. A correct paired interval usually gets wider, because the seed effect no longer cancels; a sorted one cannot change, since sorting throws the seed order away anyway.

## Reproduce

Needs Python 3 (pytest for the tests).

```
python -m pytest -q
python pairing_trap.py 2000 30
```

The simulation uses `random.Random(0)`, so the same command should print the same table.

## Limits

- The intervals use z = 1.96 rather than a t quantile. With 30 seeds that alone pushes the correct paired rate to about 7 % instead of 5 %; a t interval (2.045) would fix it. It does not change the comparison.
- Scores are Gaussian and additive. Real benchmark scores are often bounded or discrete (solved / not solved), which was not measured here.
- Only 30 seeds and four noise settings were tested.
- In the private case that motivated this piece the sorted interval was 9.3 times too narrow; that number comes from a different dataset and was not re-measured today.

Written with AI coding agents; experiments run and checked by Enzo Laurenceau.
