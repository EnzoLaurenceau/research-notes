# 03 · Deterministic sweep vs bandit on a grid: when each one wins

## Problem

An agent that clicks cells of a grid to solve a puzzle can explore in two cheap ways. It can sweep the cells in a fixed order, or it can run a bandit that learns which cells pay off. In an earlier private experiment on click-based puzzles, removing the learned credit hurt some games and changed nothing on others, where the fixed sweep did all the work. This piece builds a toy environment small enough to say exactly when each one wins, with paired seeds and confidence intervals.

## Method

`sweep_vs_bandit.py` (Python, NumPy only):

- The grid has 64 cells. Each level hides one good cell, drawn uniformly. Clicking it makes progress with probability `p_good`, and the level ends after `M` progress events. The agent has 2000 actions in total and the score is the number of levels completed.
- The agent does not see progress directly. It sees a reward that is 1 on progress and otherwise 1 with probability `noise`. With `noise = 0.7`, most clicks look rewarding, so the reward carries little information about where the good cell is.
- Three policies, all reset at each new level:
  - `sweep` clicks cells 0, 1, …, 63 in order, then starts again, and never learns anything.
  - `thompson` keeps a Beta(1, 1) posterior per cell, draws one sample per cell and clicks the largest.
  - `hybrid` sweeps each cell once, then switches to `thompson` and keeps the posteriors from the sweep.
- Pairing: for a given seed, every policy faces the same sequence of good cells. The reward draws are not shared, because they depend on which cells were clicked. The table gives the mean over seeds 0 to 199 and, for each difference with `sweep`, the mean paired difference ± 1.96 × sd / √200 (normal approximation).
- `test_sweep_vs_bandit.py` checks four things: sweep finishes a one-shot level in exactly good + 1 actions; hybrid equals sweep when one hit ends the level; with `M = 2` the sweep needs a full extra cycle; and Thompson more than doubles the sweep's levels at `p_good = 0.3, M = 5` on 10 seeds. Four mutations of the code each make at least one test fail (2026-12-12): `progress <= M` instead of `progress < M`, shifting the good-cell seed by one level, changing the sweep order to `(7 i) mod 64`, and freezing the posterior update.

## Results

Measured 2026-12-12 from 08:44 to 08:52 on an Intel i5-12600K, Windows 11, Python 3.13.2, NumPy 2.5.4. The run took 534 s. Levels completed in 2000 actions, mean over 200 seeds:

| M | p_good | noise | sweep | thompson | hybrid | thompson − sweep | hybrid − sweep |
|---|---|---|---|---|---|---|---|
| 1 | 1.0 | 0.0 | 61.3 | 57.3 | 61.3 | −4.0 ± 0.8 | +0.0 ± 0.0 |
| 2 | 1.0 | 0.0 | 20.2 | 41.0 | 28.6 | +20.8 ± 0.4 | +8.4 ± 0.1 |
| 5 | 1.0 | 0.0 | 6.4 | 30.5 | 25.5 | +24.2 ± 0.2 | +19.1 ± 0.1 |
| 1 | 1.0 | 0.7 | 61.3 | 29.4 | 61.3 | −31.9 ± 0.9 | +0.0 ± 0.0 |
| 2 | 1.0 | 0.7 | 20.2 | 19.1 | 18.5 | −1.1 ± 0.4 | −1.8 ± 0.3 |
| 5 | 1.0 | 0.7 | 6.4 | 12.8 | 11.6 | +6.4 ± 0.2 | +5.2 ± 0.1 |
| 1 | 0.3 | 0.0 | 11.2 | 10.4 | 10.7 | −0.8 ± 0.6 | −0.4 ± 0.6 |
| 2 | 0.3 | 0.0 | 4.7 | 6.8 | 6.8 | +2.1 ± 0.3 | +2.1 ± 0.3 |
| 5 | 0.3 | 0.0 | 1.5 | 4.1 | 4.1 | +2.6 ± 0.2 | +2.6 ± 0.2 |
| 1 | 0.3 | 0.7 | 11.2 | 6.2 | 6.4 | −5.0 ± 0.7 | −4.8 ± 0.6 |
| 2 | 0.3 | 0.7 | 4.7 | 3.6 | 3.6 | −1.1 ± 0.4 | −1.1 ± 0.3 |
| 5 | 0.3 | 0.7 | 1.5 | 1.7 | 1.9 | +0.2 ± 0.2 | +0.3 ± 0.2 |

What the numbers say:

- When one hit ends the level (`M = 1`), the sweep wins or ties. It never clicks a cell twice before trying all of them, while Thompson goes back to cells that already failed. With a clean signal the cost is small (−4.0 levels). With `noise = 0.7` it is large (−31.9): random rewards pull Thompson toward wrong cells, and the sweep ignores rewards entirely, so noise cannot hurt it.
- When the level needs several hits on the same cell (`M ≥ 2`) and the signal is clean, the bandit wins by a wide margin: +20.8 levels at `M = 2` and +24.2 at `M = 5` with `p_good = 1`. The sweep has to wait a full cycle of 64 clicks between two hits.
- Noise moves the crossover. At `p_good = 1` and `noise = 0.7`, the sweep is ahead at `M = 2` (−1.1) and the bandit only takes over at `M = 5` (+6.4). At `p_good = 0.3` with the same noise, the bandit's advantage at `M = 5` is +0.2 ± 0.2, which is barely distinguishable from zero.
- Sweeping once before switching to the bandit (`hybrid`) keeps the sweep's result when one hit is enough and `p_good = 1`. It does not protect against noise once it switches: at `p_good = 0.3, noise = 0.7, M = 1` it loses 4.8 levels, about as much as pure Thompson.

In short, the sweep wins when there is nothing to repeat or when the reward is mostly noise; the bandit wins when the task rewards going back to the same place and the reward says where that place is.

## Reproduce

Needs Python 3 and NumPy (pytest for the tests).

```
python -m pytest -q
python sweep_vs_bandit.py 200 2000
```

All randomness comes from NumPy generators seeded from the seed number, so the same command should print the same table; I did not rerun the 200-seed table to confirm it. `python sweep_vs_bandit.py 20 2000` takes about 25 s on the machine above (2026-12-12).

## Limits

- This is a toy environment: one good cell per level, noise that is the same on every cell, and no structure linking nearby cells. Real puzzles have objects, movement and ordered key presses, which neither policy models.
- The cyclic sweep learns nothing, so it is a weak baseline as soon as `M ≥ 2`. A sweep that stops on the first rewarded cell would beat it whenever the signal is clean; I did not measure that variant.
- Only one bandit was tested (Thompson with a Beta(1, 1) prior). UCB or a prior that discourages repeats was not measured.
- The intervals use a normal approximation on 200 paired differences. Differences are integer counts of levels, and with only 200 seeds the ± 0.0 rows mean the two policies gave identical counts on every seed, not that the true difference is exactly zero.
- Only `n = 64` and `T = 2000` were measured; the crossover points may move with other sizes and budgets.

Written with AI coding agents; experiments run and checked by Enzo Laurenceau.
