"""Checks that fail if the environment, the pairing or a policy breaks. Run: pytest -q"""
import numpy as np

from sweep_vs_bandit import run


def good_cell(seed, level, n=64):
    return int(np.random.default_rng([seed, 2, level]).integers(n))


def test_sweep_exact_on_deterministic_one_shot():
    # p_good=1, M=1: sweep needs exactly good+1 actions, so T=good+1 gives 1 level, T=good gives 0
    for seed in range(20):
        g = good_cell(seed, 0)
        assert run("sweep", seed, g + 1, 1, 1.0, 0.0) == 1
        assert run("sweep", seed, g, 1, 1.0, 0.0) == 0


def test_hybrid_equals_sweep_when_one_hit_ends_level():
    # the hybrid only leaves the sweep after n actions, which never happens with p_good=1, M=1
    for seed in range(20):
        assert run("hybrid", seed, 2000, 1, 1.0, 0.0) == run("sweep", seed, 2000, 1, 1.0, 0.0)


def test_bandit_wins_when_repeats_are_needed():
    # p_good=0.3, M=5: cyclic sweep revisits the good cell once per 64 actions
    sw = sum(run("sweep", s, 2000, 5, 0.3, 0.0) for s in range(10))
    th = sum(run("thompson", s, 2000, 5, 0.3, 0.0) for s in range(10))
    assert th > 2 * sw, (th, sw)


def test_level_counter_needs_M_hits():
    # sweep with p_good=1 needs M full cycles: M=2 cannot finish before 64 + good + 1 actions
    g = good_cell(0, 0)
    assert run("sweep", 0, 64 + g + 1, 2, 1.0, 0.0) == 1
    assert run("sweep", 0, 64 + g, 2, 1.0, 0.0) == 0
