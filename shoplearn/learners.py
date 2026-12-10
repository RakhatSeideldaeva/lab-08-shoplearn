"""My three Lab 07 functions, with the signatures the harness in ``lab08_core`` expects.

Copied unchanged from my Lab 07 notebook (``lab07_three_routes.ipynb``); only docstrings and
type hints were added.
"""

from __future__ import annotations

import numpy as np


def bellman_backup(p_next: np.ndarray, reward: np.ndarray, mask: np.ndarray, v: np.ndarray,
                   gamma: float) -> np.ndarray:
    """One value-iteration backup: ``q[s, a] = R[s, a] + gamma * sum_s2 P[a, s, s2] * v[s2]``.

    Args:
        p_next: Transition table of shape ``(actions, states, states)``.
        reward: Expected rewards of shape ``(states, actions)``.
        mask: ``True`` where the order fits on the shelf, shape ``(states, actions)``.
        v: Current state values, shape ``(states,)``.
        gamma: Discount factor.

    Returns:
        ``q`` of shape ``(states, actions)``, ``-inf`` for orders that do not fit.
    """
    # p_next is (a, s, s2): contract the NEXT-state axis with v, then put states first -> (s, a)
    expected_next = np.einsum("ast,t->sa", p_next, v)
    q = reward + gamma * expected_next
    return np.where(mask, q, -np.inf)  # orders that do not fit are never the max


def epsilon_greedy(q: np.ndarray, state: int, epsilon: float, mask: np.ndarray,
                   rng: np.random.Generator) -> int:
    """With probability ``epsilon`` a uniformly random legal order, otherwise the best legal one.

    Ties go to the smaller order, the same rule as ``lab08_core.greedy_policy``. Uses one
    ``rng.random()`` draw per call, plus one ``rng.choice`` draw when it explores.
    """
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal))
    return int(legal[np.argmax(q[state, legal])])


def q_update(q: np.ndarray, state: int, action: int, reward: float, next_state: int,
             alpha: float, gamma: float, mask: np.ndarray) -> None:
    """One Q-learning step on ``q[state, action]``, in place.

    The target always bootstraps from the next stock: the 100-day calendar cut is truncation,
    not termination, so the future is not worth zero.
    """
    best_next = q[next_state, mask[next_state]].max()  # max over legal orders of the next state
    target = reward + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])
