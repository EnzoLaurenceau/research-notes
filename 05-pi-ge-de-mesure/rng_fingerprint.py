"""Detect an environment that draws from an unseeded global RNG.

Two probes:
  1. Frame fingerprint: run the same seeded episode twice in one process and
     hash every observation; the first step where the hashes differ is where
     hidden randomness entered.
  2. Global-state fingerprint: hash numpy's and Python's global RNG state
     before and after each env.step(); a change means the env consumed the
     global stream. One run is enough, no second episode needed.
"""
import hashlib
import random
import sys
import time

import numpy as np


class GridEnv:
    """Toy grid game. All gameplay randomness comes from its own seeded rng.

    leaky=True reproduces the real bug: the level-transition fade shuffles
    cell indices with np.random.shuffle, i.e. the global, unseeded stream.
    """

    def __init__(self, seed, size=16, level_len=20, leaky=True):
        self.rng = np.random.default_rng(seed)
        self.size, self.level_len, self.leaky = size, level_len, leaky
        self.grid = self.rng.integers(0, 4, (size, size), dtype=np.int8)
        self.t = 0

    def step(self, action):
        self.t += 1
        r, c = self.rng.integers(0, self.size, 2)
        self.grid[r, c] = (self.grid[r, c] + action) % 4
        if self.t % self.level_len == 0:  # level transition fade
            idx = np.arange(self.grid.size)
            if self.leaky:
                np.random.shuffle(idx)  # the bug: global stream
            else:
                self.rng.shuffle(idx)  # fix: env's own stream
            # first frame of the fade blanks the first 10% of shuffled cells
            flat = self.grid.ravel()
            flat[idx[: self.grid.size // 10]] = 0
        return self.grid.copy()


def frame_hashes(env_seed, steps, **kw):
    env = GridEnv(env_seed, **kw)
    act = random.Random(env_seed)  # agent seeded too: only the env can leak
    return [hashlib.sha256(env.step(act.randrange(4)).tobytes()).hexdigest()
            for _ in range(steps)]


def first_divergence(env_seed, steps, global_seed=None, **kw):
    """Run twice back to back. global_seed: value passed to np.random.seed
    before each run (None = never seeded, as in the bugged harness)."""
    runs = []
    for _ in range(2):
        if global_seed is not None:
            np.random.seed(global_seed)
        runs.append(frame_hashes(env_seed, steps, **kw))
    for t, (a, b) in enumerate(zip(*runs), 1):
        if a != b:
            return t
    return None


def global_state_hash():
    s = np.random.get_state()
    h = hashlib.sha256(s[1].tobytes() + str(s[2:]).encode())
    h.update(repr(random.getstate()).encode())
    return h.hexdigest()


def steps_touching_global_rng(env_seed, steps, **kw):
    """Single run; list of steps that changed the global RNG state."""
    env = GridEnv(env_seed, **kw)
    act = random.Random(env_seed)
    hit = []
    for t in range(1, steps + 1):
        before = global_state_hash()
        env.step(act.randrange(4))
        if global_state_hash() != before:
            hit.append(t)
    return hit


def main(n_seeds=200, steps=100):
    rows = []
    cells = [("leaky, global never seeded", True, None, False),
             ("leaky, np.random.seed(K) per run", True, 7, False),
             ("leaky, seed varies per run", True, None, True),
             ("clean env, never seeded", False, None, False)]
    for name, leaky, gseed, vary in cells:
        div, first = 0, []
        for s in range(n_seeds):
            if vary:  # different global seed for each of the two runs
                h = []
                for k in (s, s + 10_000):
                    np.random.seed(k)
                    h.append(frame_hashes(s, steps, leaky=leaky))
                t = next((i for i, (a, b) in enumerate(zip(*h), 1) if a != b), None)
            else:
                t = first_divergence(s, steps, global_seed=gseed, leaky=leaky)
            if t:
                div += 1
                first.append(t)
        probe = steps_touching_global_rng(0, steps, leaky=leaky)
        rows.append((name, div, n_seeds, sorted(set(first)), probe))
    t0 = time.perf_counter()
    for s in range(20):
        frame_hashes(s, steps)
    plain = time.perf_counter() - t0
    t0 = time.perf_counter()
    for s in range(20):
        steps_touching_global_rng(s, steps)
    probed = time.perf_counter() - t0
    print(f"{n_seeds} env seeds x {steps} steps")
    for name, d, n, f, p in rows:
        print(f"{name:34s} diverged {d}/{n}  first step {f or '-'}  "
              f"global-RNG steps {p or '-'}")
    print(f"probe overhead: {plain*1e3/20:.2f} ms/episode plain, "
          f"{probed*1e3/20:.2f} ms/episode with state hashing")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:3]))
