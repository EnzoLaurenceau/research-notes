import numpy as np

from rng_fingerprint import first_divergence, steps_touching_global_rng


def test_unseeded_global_rng_diverges_at_first_transition():
    assert first_divergence(3, 60, global_seed=None, leaky=True) == 20


def test_seeding_the_global_stream_restores_identity():
    assert first_divergence(3, 60, global_seed=7, leaky=True) is None


def test_clean_env_is_identical_without_any_global_seed():
    assert first_divergence(3, 60, global_seed=None, leaky=False) is None


def test_state_probe_names_the_leaking_steps_in_one_run():
    assert steps_touching_global_rng(0, 60, leaky=True) == [20, 40, 60]
    assert steps_touching_global_rng(0, 60, leaky=False) == []


def test_probe_does_not_itself_consume_the_stream():
    np.random.seed(1)
    expected = np.random.random()
    np.random.seed(1)
    steps_touching_global_rng(0, 60, leaky=False)
    assert np.random.random() == expected
