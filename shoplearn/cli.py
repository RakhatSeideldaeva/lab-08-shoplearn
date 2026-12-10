"""Command line of shoplearn: ``train``, ``evaluate`` and ``compare``.

Exit codes: 0 success, 1 a problem with a file or a resume that does not match, 2 a wrong
argument (argparse's convention), 130 interrupted. Every failure prints one short message on
standard error and no traceback, and ``--out`` is never written when anything fails.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys

import numpy as np

from lab08_core import (compare_strategies, describe_policy, greedy_policy, run_value_iteration,
                        score_policy)
from shoplearn import GAMMA

from shoplearn import checkpoint
from shoplearn.checkpoint import CheckpointError
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.training import (DEFAULT_ALPHA, DEFAULT_EPSILON, DEFAULT_HALF_LIFE, Settings,
                                start, train)


class UsageError(Exception):
    """A request that is well formed but cannot be carried out (exit code 1)."""


# --- argument types: each returns the value or raises ArgumentTypeError with the allowed range ---

def _integer(text: str, low: int) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be an integer >= {low}, got {text!r}") from None
    if value < low:
        raise argparse.ArgumentTypeError(f"must be an integer >= {low}, got {text!r}")
    return value


def non_negative_int(text: str) -> int:
    """Integer >= 0 (fee, seed)."""
    return _integer(text, 0)


def positive_int(text: str) -> int:
    """Integer >= 1 (days)."""
    return _integer(text, 1)


def n_seeds_type(text: str) -> int:
    """Integer >= 2 (a spread needs two runs)."""
    return _integer(text, 2)


def _number(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be a number, got {text!r}") from None
    if math.isnan(value):
        raise argparse.ArgumentTypeError("must be a number, got nan")
    return value


def alpha_type(text: str) -> float:
    """Number in (0, 1]."""
    value = _number(text)
    if not 0.0 < value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in (0, 1], got {text!r}")
    return value


def half_life_type(text: str) -> float:
    """Number > 0; ``inf`` allowed."""
    value = _number(text)
    if not value > 0.0:
        raise argparse.ArgumentTypeError(f"must be > 0 (or inf), got {text!r}")
    return value


def epsilon_type(text: str) -> float:
    """Number in [0, 1]."""
    value = _number(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in [0, 1], got {text!r}")
    return value


def build_parser() -> argparse.ArgumentParser:
    """The parser of the three subcommands."""
    parser = argparse.ArgumentParser(
        prog="python -m shoplearn",
        description="Q-learning for the Lab 07 shop that remembers what it learned (gamma = 0.95).")
    sub = parser.add_subparsers(dest="command", required=True, metavar="{train,evaluate,compare}")

    p = sub.add_parser("train", help="train, or resume training, and write a checkpoint")
    p.add_argument("--fee", type=non_negative_int, required=True,
                   help="delivery fee (order_fixed_cost), integer >= 0")
    p.add_argument("--days", type=positive_int, required=True,
                   help="days to train in this run, integer >= 1")
    p.add_argument("--seed", type=non_negative_int, required=True,
                   help="seed of the run, integer >= 0")
    p.add_argument("--out", required=True, metavar="FILE", help="checkpoint to write")
    p.add_argument("--resume", metavar="FILE", help="checkpoint to continue from")
    p.add_argument("--alpha", type=alpha_type,
                   help=f"first step size, in (0, 1] (default {DEFAULT_ALPHA})")
    p.add_argument("--half-life", type=half_life_type, dest="half_life",
                   help=f"step-size half-life in visits, > 0 or inf (default {DEFAULT_HALF_LIFE:g})")
    p.add_argument("--epsilon", type=epsilon_type,
                   help=f"exploration, in [0, 1] (default {DEFAULT_EPSILON})")
    p.set_defaults(handler=cmd_train)

    p = sub.add_parser("evaluate", help="score the greedy policy of a checkpoint (one JSON object)")
    p.add_argument("file", metavar="FILE", help="checkpoint to evaluate")
    p.set_defaults(handler=cmd_evaluate)

    p = sub.add_parser("compare", help="run the three routes of Lab 07 (one JSON object)")
    p.add_argument("--fee", type=non_negative_int, required=True,
                   help="delivery fee (order_fixed_cost), integer >= 0")
    p.add_argument("--days", type=positive_int, required=True,
                   help="days of experience for Q-learning, integer >= 1")
    p.add_argument("--n-seeds", type=n_seeds_type, required=True, dest="n_seeds",
                   help="seeds 0 .. K-1 for the two random routes, integer >= 2")
    p.set_defaults(handler=cmd_compare)
    return parser


def _settings_for_resume(args: argparse.Namespace, saved: Settings) -> None:
    """Raise UsageError if any setting given on the command line differs from the checkpoint."""
    given = {"fee": args.fee, "seed": args.seed, "alpha": args.alpha,
             "half-life": args.half_life, "epsilon": args.epsilon}
    stored = {"fee": saved.fee, "seed": saved.seed, "alpha": saved.alpha,
              "half-life": saved.half_life, "epsilon": saved.epsilon}
    wrong = [f"--{k} {given[k]:g} but the checkpoint has {stored[k]:g}"
             for k in given if given[k] is not None and given[k] != stored[k]]
    if wrong:
        raise UsageError("resume does not match the checkpoint: " + "; ".join(wrong))


def cmd_train(args: argparse.Namespace) -> int:
    """``train``: start or resume, train ``--days`` more days, write ``--out``."""
    if args.resume is not None:
        ts = checkpoint.load(args.resume)
        _settings_for_resume(args, ts.settings)
    else:
        ts = start(Settings(
            fee=args.fee, seed=args.seed,
            alpha=DEFAULT_ALPHA if args.alpha is None else args.alpha,
            half_life=DEFAULT_HALF_LIFE if args.half_life is None else args.half_life,
            epsilon=DEFAULT_EPSILON if args.epsilon is None else args.epsilon))
    train(ts, args.days)
    checkpoint.save(ts, args.out)
    unit = "day" if args.days == 1 else "days"
    print(f"trained {args.days} {unit} ({ts.days_trained} in total), wrote {args.out}")
    return 0


def q_sha256(q: np.ndarray) -> str:
    """Fingerprint of a Q table, as the README defines it."""
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def evaluation(ts) -> dict:
    """The ``evaluate`` report of a training state, as a JSON-ready dict."""
    params = ts.settings.params
    policy = greedy_policy(ts.q, ts.mask, "Q-learning")
    score = score_policy(params, policy, GAMMA)
    optimum = run_value_iteration(params, GAMMA, bellman_backup).score
    s = ts.settings
    return {
        "days_trained": ts.days_trained, "fee": s.fee, "seed": s.seed,
        "score": score, "optimum": optimum, "regret": optimum - score,
        "policy": [int(a) for a in policy.probs.argmax(axis=1)],
        "q_sha256": q_sha256(ts.q),
        "policy_description": describe_policy(policy),
        "alpha": s.alpha, "half_life": "inf" if math.isinf(s.half_life) else s.half_life,
        "epsilon": s.epsilon, "gamma": GAMMA,
    }


def cmd_evaluate(args: argparse.Namespace) -> int:
    """``evaluate``: print exactly one JSON object on standard output."""
    print(json.dumps(evaluation(checkpoint.load(args.file)), allow_nan=False))
    return 0


# Timing varies between runs; leaving it out keeps the output the same for the same command.
_UNTIMED = ("route", "runs", "score_mean", "score_sd", "score_min", "score_max", "regret_mean",
            "env_steps", "backups")


def cmd_compare(args: argparse.Namespace) -> int:
    """``compare``: the three routes on one shop, printed as one JSON object."""
    cmp = compare_strategies(
        Settings(fee=args.fee, seed=0).params, GAMMA, backup=bellman_backup,
        choose_action=epsilon_greedy, update=q_update, q_steps=args.days,
        seeds=tuple(range(args.n_seeds)))
    report = {"fee": args.fee, "days": args.days, "n_seeds": args.n_seeds,
              "optimum": cmp.optimum,
              "routes": [{k: row[k] for k in _UNTIMED} for row in cmp.rows()]}
    print(json.dumps(report, allow_nan=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the program; return the exit code. Expected failures end in one line on stderr."""
    args = build_parser().parse_args(argv)  # exits with code 2 and a short message on bad input
    try:
        return args.handler(args)
    except (CheckpointError, UsageError) as exc:
        print(f"shoplearn: error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("shoplearn: interrupted, nothing written", file=sys.stderr)
        return 130
