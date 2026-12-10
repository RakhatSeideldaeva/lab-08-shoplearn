"""The three Lab 07 functions against the supplied checks of ``lab08_core``."""

import numpy as np

from lab08_core import ShopParams, check_bellman_backup, check_q_learning, legal_mask
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update


def test_bellman_backup_passes_supplied_check():
    check_bellman_backup(bellman_backup)


def test_bellman_backup_passes_supplied_check_with_fee():
    check_bellman_backup(bellman_backup, ShopParams(order_fixed_cost=200))


def test_q_learning_functions_pass_supplied_check():
    check_q_learning(epsilon_greedy, q_update)


def test_greedy_ties_go_to_smaller_order():
    mask = legal_mask(ShopParams())
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    q[0, 3] = q[0, 7] = 5.0
    assert epsilon_greedy(q, 0, 0.0, mask, np.random.default_rng(0)) == 3
