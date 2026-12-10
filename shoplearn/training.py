"""Q-learning that can stop after any day and continue later.

``train`` is the loop of ``lab08_core.run_q_learning``, line for line, but its variables live in
a ``TrainingState`` instead of local variables, so they can be written to a checkpoint and the
loop can carry on from them. Nothing is replayed: continuing for ``N`` days runs exactly ``N``
steps of the shop.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lab08_core import ChooseFn, InventoryEnv, ShopParams, UpdateFn, legal_mask
from shoplearn import GAMMA
from shoplearn.learners import epsilon_greedy, q_update

DEFAULT_ALPHA = 0.5
DEFAULT_HALF_LIFE = 50.0
DEFAULT_EPSILON = 0.2


@dataclass(frozen=True)
class Settings:
    """What defines one training run. Fixed for the life of a checkpoint.

    Attributes:
        fee: Delivery fee, ``ShopParams.order_fixed_cost`` (integer >= 0).
        seed: Seed of the run (integer >= 0); seeds the demand stream and the exploration.
        alpha: Step size of a pair's first update, in (0, 1].
        half_life: Visits after which a pair's step size halves; ``inf`` keeps it constant.
        epsilon: Probability of a random legal order, in [0, 1].
    """

    fee: int
    seed: int
    alpha: float = DEFAULT_ALPHA
    half_life: float = DEFAULT_HALF_LIFE
    epsilon: float = DEFAULT_EPSILON

    def __post_init__(self) -> None:
        """Reject settings outside the ranges of the README."""
        for name in ("fee", "seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be an integer >= 0, got {value!r}")
        if not 0.0 < self.alpha <= 1.0:  # also false for nan
            raise ValueError(f"alpha must be in (0, 1], got {self.alpha!r}")
        if not self.half_life > 0.0:
            raise ValueError(f"half-life must be > 0 (inf allowed), got {self.half_life!r}")
        if not 0.0 <= self.epsilon <= 1.0:
            raise ValueError(f"epsilon must be in [0, 1], got {self.epsilon!r}")

    @property
    def params(self) -> ShopParams:
        """The shop of this run: the Lab 07 shop with this delivery fee."""
        return ShopParams(order_fixed_cost=self.fee)


@dataclass
class TrainingState:
    """Everything the next day of training depends on.

    Attributes:
        settings: The run's settings.
        q: Action values, shape (11, 11), ``-inf`` for orders that do not fit.
        visits: Updates done so far for each (stock, order) pair; sets the step size.
        env: The shop, including its demand generator, stock and day of the episode.
        agent_rng: The generator of the agent's exploration.
        days_trained: Days trained over all sessions.
    """

    settings: Settings
    q: np.ndarray
    visits: np.ndarray
    env: InventoryEnv
    agent_rng: np.random.Generator
    days_trained: int = 0

    @property
    def mask(self) -> np.ndarray:
        """Legal (stock, order) pairs of the shop."""
        return legal_mask(self.env.params)

    @property
    def stock(self) -> int:
        """The stock the agent sees next: always the shop's current stock."""
        stock = self.env.get_state()["stock"]
        assert stock is not None, "the shop has been reset in start()"
        return stock


def start(settings: Settings) -> TrainingState:
    """A fresh run, set up exactly as ``run_q_learning`` sets it up before its loop."""
    env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
    agent_rng = np.random.default_rng(agent_seed)
    env = InventoryEnv(settings.params)
    mask = legal_mask(env.params)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    visits = np.zeros(mask.shape)
    env.reset(seed=env_seed)
    return TrainingState(settings, q, visits, env, agent_rng)


def train(ts: TrainingState, days: int, choose_action: ChooseFn = epsilon_greedy,
          update: UpdateFn = q_update) -> None:
    """Continue training for ``days`` more days, changing ``ts`` in place.

    Same order of random draws and the same arithmetic as ``run_q_learning``, so any split of
    the days gives the same table, bit for bit, as one run.
    """
    if days < 0:
        raise ValueError("days must not be negative")
    s = ts.settings
    mask = ts.mask
    state = ts.stock
    for _ in range(days):
        action = int(choose_action(ts.q, state, s.epsilon, mask, ts.agent_rng))
        next_state, reward, terminated, truncated, _ = ts.env.step(action)
        step = s.alpha / (1.0 + ts.visits[state, action] / s.half_life)
        ts.visits[state, action] += 1
        update(ts.q, state, action, reward, next_state, step, GAMMA, mask)
        state = next_state
        if terminated or truncated:
            state, _ = ts.env.reset()  # seed=None keeps the demand stream going
        ts.days_trained += 1

