"""Shared helpers: the reference table of ``run_q_learning``, which does not return its table."""

import numpy as np
import pytest

from lab08_core import run_q_learning
from shoplearn import GAMMA
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.training import Settings


def reference_q(settings: Settings, days: int) -> np.ndarray:
    """The table ``run_q_learning`` ends with, caught by wrapping ``q_update``.

    ``run_q_learning`` returns only the greedy policy; its ``q`` array is the one every call of
    ``update`` receives, so the wrapper keeps a reference to it.
    """
    caught: dict[str, np.ndarray] = {}

    def update(q, *args):
        caught["q"] = q
        q_update(q, *args)

    run_q_learning(settings.params, GAMMA, days, settings.seed, epsilon_greedy, update,
                   alpha=settings.alpha, alpha_half_life=settings.half_life,
                   epsilon=settings.epsilon)
    return caught["q"].copy()


@pytest.fixture
def reference():
    return reference_q
