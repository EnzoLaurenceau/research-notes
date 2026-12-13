from pairing_trap import ci, false_positive_rate, paired, sorted_paired


def test_sorting_erases_the_spread():
    a, b = [1.0, 2.0, 3.0], [3.0, 1.0, 2.0]
    assert paired(a, b) == [2.0, -1.0, -1.0]
    assert sorted_paired(a, b) == [0.0, 0.0, 0.0]
    # Same mean either way: the trap only shows up in the interval.
    assert ci(paired(a, b))[0] == ci(sorted_paired(a, b))[0] == 0.0


def test_paired_interval_keeps_its_level_and_sorted_one_does_not():
    r = false_positive_rate(reps=1000, n_seeds=30, seed_sd=1.0, noise_sd=0.5, seed=1)
    assert 0.02 <= r["paired"][0] <= 0.09
    assert r["sorted"][0] >= 0.30
    assert r["sorted"][1] < r["paired"][1] < r["unpaired"][1]
