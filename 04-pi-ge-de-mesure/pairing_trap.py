"""Sorting per-seed scores before pairing them shrinks the confidence interval.

Two arms are run on the same seeds. The right paired difference zips the scores
by seed. The trap sorts each arm first, then zips by rank: the mean is unchanged,
but the spread of the differences collapses, so the interval becomes too narrow.
"""
import random
import statistics
import sys


def ci(diffs, z=1.96):
    """Mean and half-width of a normal-approximation interval on paired differences."""
    m = statistics.fmean(diffs)
    return m, z * statistics.stdev(diffs) / len(diffs) ** 0.5


def paired(a, b):
    return [y - x for x, y in zip(a, b)]


def sorted_paired(a, b):
    # The trap: rank i of arm a is paired with rank i of arm b, not with the same seed.
    return [y - x for x, y in zip(sorted(a), sorted(b))]


def unpaired(a, b, z=1.96):
    """Welch-style interval, ignoring that the seeds are shared."""
    m = statistics.fmean(b) - statistics.fmean(a)
    se = (statistics.variance(a) / len(a) + statistics.variance(b) / len(b)) ** 0.5
    return m, z * se


def run_arms(rng, n_seeds, delta, seed_sd, noise_sd):
    """Score = seed difficulty + arm effect + run noise. Both arms see the same seeds."""
    difficulty = [rng.gauss(0, seed_sd) for _ in range(n_seeds)]
    a = [d + rng.gauss(0, noise_sd) for d in difficulty]
    b = [d + delta + rng.gauss(0, noise_sd) for d in difficulty]
    return a, b


def false_positive_rate(reps, n_seeds, seed_sd, noise_sd, seed=0):
    """With no true difference, how often does each interval exclude zero?"""
    rng = random.Random(seed)
    hits = {"paired": 0, "sorted": 0, "unpaired": 0}
    widths = {k: [] for k in hits}
    for _ in range(reps):
        a, b = run_arms(rng, n_seeds, 0.0, seed_sd, noise_sd)
        for name, (m, h) in (("paired", ci(paired(a, b))),
                             ("sorted", ci(sorted_paired(a, b))),
                             ("unpaired", unpaired(a, b))):
            hits[name] += abs(m) > h
            widths[name].append(h)
    return {k: (hits[k] / reps, statistics.fmean(widths[k])) for k in hits}


if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    print("seed_sd | noise_sd | method | P(CI excludes 0) | mean half-width")
    for seed_sd, noise_sd in ((1.0, 0.1), (1.0, 0.5), (1.0, 1.0), (0.1, 1.0)):
        for name, (fpr, w) in false_positive_rate(reps, n, seed_sd, noise_sd).items():
            print(f"{seed_sd} | {noise_sd} | {name} | {fpr:.3f} | {w:.4f}")
