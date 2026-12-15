# 05 · An environment that draws from the unseeded global RNG, found by fingerprints

## Problem

An evaluation harness seeds the agent and seeds the environment, then runs two arms of an A/B comparison. If the environment secretly calls `np.random.shuffle` (or any other draw on NumPy's global stream) and nobody ever calls `np.random.seed`, the second arm inherits whatever state the first arm left behind. The two arms see different games even with identical seeds, and the difference gets blamed on the agents.

This happened in a private grid-game harness: one game out of 19 was not reproducible. Its level-transition fade shuffled cell indices with the global NumPy stream. An earlier report concluded that the agent wrappers were broken; they were not. This piece rebuilds the situation on a toy environment and shows two cheap ways to catch it.

## Method

`rng_fingerprint.py` (NumPy plus the standard library):

- `GridEnv` is a 16 × 16 grid with its own `np.random.default_rng(seed)` for all gameplay. Every 20 steps a level transition blanks 10 % of the cells in shuffled order. With `leaky=True` the shuffle uses `np.random.shuffle` (the bug); with `leaky=False` it uses the environment's own generator.
- The agent is a `random.Random(env_seed)` picking one of four actions, so only the environment can introduce hidden randomness.
- Probe 1, frame fingerprint: run the same seeded episode twice in one process, SHA-256 every observation, and report the first step where the hashes differ.
- Probe 2, global-state fingerprint: hash `np.random.get_state()` and `random.getstate()` before and after each `step()`. A change means the step consumed a global stream. It needs a single run and names the exact steps.
- Four cells, 200 environment seeds × 100 steps each: leaky and never seeded; leaky with `np.random.seed(7)` before each run; leaky with a different global seed for each run; clean and never seeded.
- `test_rng_fingerprint.py` checks that the unseeded leaky env diverges at step 20, that seeding the global stream or fixing the env removes the divergence, that the state probe returns exactly `[20, 40, 60]` on 60 leaky steps and `[]` on the clean env, and that the probe itself does not consume the global stream.

## Results

Measured 2026-12-15 on an Intel i5-12600K, Windows 11, Python 3.13.2, NumPy 2.5.4.

| cell | runs that diverged | first divergent step | steps that touched the global RNG |
|---|---|---|---|
| leaky, global never seeded | 200 / 200 | 20 | 20, 40, 60, 80, 100 |
| leaky, `np.random.seed(7)` before each run | 0 / 200 | none | 20, 40, 60, 80, 100 |
| leaky, global seed differs between runs | 200 / 200 | 20 | 20, 40, 60, 80, 100 |
| clean env, never seeded | 0 / 200 | none | none |

What the table says:

- Seeding the global stream makes the frames identical again, and changing that seed breaks them again. So the global seed is the switch that controls the divergence, not the act of seeding as such.
- The clean environment stays identical with nothing seeded globally. The divergence belongs to the environment, not to the process or the harness.
- The frame probe only sees the leak once it changes an observation (step 20 here). The state probe flags the leaking steps even when the global stream is seeded and the frames match, which is the case that hides the bug in a passing test.
- Cost on this toy env: 7.60 ms per 100-step episode without probing, 108.34 ms with state hashing on every step (measured 2026-12-15, 20 episodes each). Hashing Python's `random.getstate()` through `repr` is most of that; it is a debugging tool, not something to leave on.

A practical gate for an A/B harness: before trusting any comparison, run each arm against itself (same agent, same seed, twice). If an arm does not reproduce itself, an A vs B difference means nothing yet.

## Reproduce

Needs Python 3 and NumPy (pytest for the tests).

```
python -m pytest -q
python rng_fingerprint.py 200 100
```

The divergence counts and steps are deterministic for a given NumPy version; the timings are not.

## Limits

- The state probe only watches NumPy's legacy global stream and Python's `random` module. Draws from other libraries (`torch`, a C extension with its own generator, `os.urandom`) are invisible to it; the frame probe still catches them if they reach an observation.
- A leak that never changes an observation (for example a shuffle whose result is thrown away) is caught by the state probe only.
- One toy environment, one leak pattern. In the private case 2 of 25 shipped engines drew randomness and only one used the unseeded global stream; that count was not re-measured today.
- Timings come from 20 episodes on one machine, not measured under load.

Written with AI coding agents; experiments run and checked by Enzo Laurenceau.
