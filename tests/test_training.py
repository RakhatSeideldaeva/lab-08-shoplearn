"""Training in memory: one run equals run_q_learning, and splitting the days changes nothing."""

import numpy as np
import pytest

from shoplearn.training import Settings, start, train


@pytest.mark.parametrize("settings, days", [
    (Settings(fee=0, seed=0), 1),
    (Settings(fee=200, seed=3), 250),
    (Settings(fee=50, seed=7, alpha=0.3, half_life=float("inf"), epsilon=0.0), 300),
    (Settings(fee=400, seed=11, alpha=1.0, half_life=5.0, epsilon=1.0), 205),
])
def test_one_run_equals_run_q_learning(settings, days, reference):
    ts = start(settings)
    train(ts, days)
    assert np.array_equal(ts.q, reference(settings, days))
    assert ts.days_trained == days


@pytest.mark.parametrize("splits", [(100, 100), (37, 163), (1, 199), (99, 1, 100), (150, 50)])
def test_split_in_memory_equals_one_run(splits):
    settings = Settings(fee=200, seed=5)
    one = start(settings)
    train(one, sum(splits))
    parts = start(settings)
    for days in splits:
        train(parts, days)
    assert np.array_equal(one.q, parts.q)
    assert np.array_equal(one.visits, parts.visits)


def test_zero_days_changes_nothing():
    ts = start(Settings(fee=0, seed=1))
    before = ts.q.copy()
    train(ts, 0)
    assert np.array_equal(ts.q, before) and ts.days_trained == 0


@pytest.mark.parametrize("kwargs", [
    {"fee": -1, "seed": 0}, {"fee": 0, "seed": -1}, {"fee": 1.5, "seed": 0},
    {"fee": 0, "seed": 0, "alpha": 0.0}, {"fee": 0, "seed": 0, "alpha": 1.5},
    {"fee": 0, "seed": 0, "alpha": float("nan")}, {"fee": 0, "seed": 0, "half_life": 0.0},
    {"fee": 0, "seed": 0, "half_life": float("nan")}, {"fee": 0, "seed": 0, "epsilon": -0.1},
    {"fee": 0, "seed": 0, "epsilon": 1.01},
])
def test_settings_out_of_range_are_rejected(kwargs):
    with pytest.raises(ValueError):
        Settings(**kwargs)
