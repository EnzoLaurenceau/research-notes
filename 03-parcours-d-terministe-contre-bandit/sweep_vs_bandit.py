"""Deterministic sweep vs Thompson-sampling bandit on a grid of cells.

One level = one hidden "good" cell among n. Each action picks a cell. Clicking the
good cell makes progress with probability p_good; the level ends after M progress
events. The agent only sees a reward r = progress OR Bernoulli(noise), so with
noise > 0 every cell sometimes looks rewarding. Policy memory resets each level.

Usage: python sweep_vs_bandit.py [seeds] [T]
"""
import sys
import time

import numpy as np

POLICIES = ("sweep", "thompson", "hybrid")


def run(policy, seed, T, M, p_good, noise, n=64):
    """Number of levels completed within T actions."""
    out = np.random.default_rng([seed, 0])   # environment outcomes
    pol = np.random.default_rng([seed, 1])   # policy randomness
    levels, t = 0, 0
    while t < T:
        # same good-cell sequence for every policy at a given seed (paired runs)
        good = int(np.random.default_rng([seed, 2, levels]).integers(n))
        a, b = np.ones(n), np.ones(n)        # Beta(1, 1) posterior per cell
        progress, i = 0, 0
        while t < T and progress < M:
            if policy == "sweep" or (policy == "hybrid" and i < n):
                c = i % n                    # fixed row-major order, cyclic
            else:
                c = int(np.argmax(pol.beta(a, b)))
            hit = c == good and out.random() < p_good
            r = hit or out.random() < noise
            a[c] += r
            b[c] += 1 - r
            progress += hit
            t += 1
            i += 1
        levels += progress >= M
    return levels


def ci95(x):
    """Mean and normal-approximation 95% half-width."""
    x = np.asarray(x, float)
    return x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def main(seeds=200, T=2000):
    print(f"seeds={seeds} T={T} n=64")
    print("| M | p_good | noise | sweep | thompson | hybrid | thompson - sweep | hybrid - sweep |")
    print("|---|---|---|---|---|---|---|---|")
    for p_good in (1.0, 0.3):
        for noise in (0.0, 0.7):
            for M in (1, 2, 5):
                res = {p: [run(p, s, T, M, p_good, noise) for s in range(seeds)] for p in POLICIES}
                sw = np.array(res["sweep"])
                cells = [f"{np.mean(res[p]):.1f}" for p in POLICIES]
                diffs = [ci95(np.array(res[p]) - sw) for p in ("thompson", "hybrid")]
                cells += [f"{m:+.1f} ± {h:.1f}" for m, h in diffs]
                print(f"| {M} | {p_good} | {noise} | " + " | ".join(cells) + " |", flush=True)


if __name__ == "__main__":
    t0 = time.perf_counter()
    main(*map(int, sys.argv[1:3]))
    print(f"elapsed {time.perf_counter() - t0:.0f} s")
