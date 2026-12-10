# shoplearn — a Q-learning shop manager that remembers

[![tests](https://github.com/RakhatSeideldaeva/lab-08-shoplearn/actions/workflows/tests.yml/badge.svg)](https://github.com/RakhatSeideldaeva/lab-08-shoplearn/actions/workflows/tests.yml)

Lab 08 of the Reinforcement Learning course (Narxoz University). My Lab 07 learner is now a
program: it learns an ordering policy for the one-product shop of `lab08_core.py`, saves what it
learned in a checkpoint file, and continues from that file in a later session. Training in
several sessions gives **exactly the same table** as training once, and the earlier days are
**not replayed**. The discount factor is γ = 0.95 everywhere.

## Quick start

You need **Python 3.12** and **git**. From a terminal:

```bash
git clone https://github.com/RakhatSeideldaeva/lab-08-shoplearn.git
cd lab-08-shoplearn
python3.12 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pytest                     # runs the tests (about 10 seconds)
```

Train for 20,000 days, stop, then continue for 80,000 more days in a second session:

```bash
python -m shoplearn train --fee 200 --days 20000 --seed 0 --out shop.ckpt
python -m shoplearn train --fee 200 --days 80000 --seed 0 --resume shop.ckpt --out shop.ckpt
python -m shoplearn evaluate shop.ckpt
```

The last command prints one JSON object. On my machine it printed:

```json
{"days_trained": 100000, "fee": 200, "seed": 0, "score": 6006.553309045133,
 "optimum": 6065.478214693592, "regret": 58.92490564845957,
 "policy": [5, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0],
 "q_sha256": "96f2927f07d41176045df6c41a6afe317f573a4ab8f54a9ca5bd74005a732c4d",
 "policy_description": "order up to 5 when stock <= 1",
 "alpha": 0.5, "half_life": 50.0, "epsilon": 0.2, "gamma": 0.95}
```

Training 100,000 days in one session (`--days 100000` without `--resume`) prints the same
`q_sha256`: the two tables are identical bit for bit.

Compare the three routes of Lab 07 (order-up-to sweep, value iteration, Q-learning):

```bash
python -m shoplearn compare --fee 200 --days 100000 --n-seeds 3
```

## Commands

### `train`

```
python -m shoplearn train --fee F --days N --seed S --out FILE [--resume FILE]
                          [--alpha A] [--half-life H] [--epsilon E]
```

| argument | meaning | allowed |
|---|---|---|
| `--fee` | delivery fee (`order_fixed_cost`) | integer ≥ 0 |
| `--days` | days to train in this run | integer ≥ 1 |
| `--seed` | seed of the run | integer ≥ 0 |
| `--out` | checkpoint to write (may be the same file as `--resume`) | a path |
| `--resume` | checkpoint to continue from | a checkpoint of this program |
| `--alpha` | first step size, default 0.5 | in (0, 1] |
| `--half-life` | step-size half-life in visits, default 50 | > 0, `inf` allowed |
| `--epsilon` | exploration, default 0.2 | in [0, 1] |

Without `--resume`, the table is the one `lab08_core.run_q_learning` builds with my three
functions for the same settings. With `--resume`, `--fee` and `--seed` must match the
checkpoint; `--alpha`, `--half-life` and `--epsilon` may be left out (the saved values apply) and
must match if given.

### `evaluate`

```
python -m shoplearn evaluate FILE
```

Prints one JSON object: `days_trained`, `fee`, `seed`, `score` (the `score_policy` of the greedy
policy of the table), `optimum` (value iteration with my `bellman_backup`), `regret`
(`optimum - score`), `policy` (the order for stock 0 … 10), `q_sha256` (the hash of the table as
little-endian float64, `-inf` for orders that do not fit), and also `policy_description` and the
saved settings.

### `compare`

```
python -m shoplearn compare --fee F --days N --n-seeds K
```

Runs `compare_strategies` (Q-learning for N days, seeds 0 … K−1, K ≥ 2) and prints one JSON
object with `fee`, `days`, `n_seeds`, `optimum` and one entry per route with the fields of
`Comparison.rows()`. The timing field is left out, so the same command always prints the same
output.

### When something is wrong

| problem | exit code | what happens |
|---|---|---|
| missing, out-of-range or unknown argument | 2 | usage line and one error line on stderr |
| checkpoint missing, truncated, edited, or of another format version | 1 | `shoplearn: error: …` on stderr |
| resume with settings that differ from the checkpoint | 1 | the message names each setting that differs |
| `--out` cannot be written | 1 | `shoplearn: error: cannot write checkpoint …` |
| Ctrl-C | 130 | `shoplearn: interrupted, nothing written` |

There is never a Python traceback, and `--out` is never written when something fails: the
checkpoint is written to a temporary file and moved into place only at the end.

## The checkpoint

A strict JSON file (about 3 kB) with a format name, a version number (1), a SHA-256 checksum of
the content, and the content: the settings, the days trained, the Q table, the visit count of
every (stock, order) pair, the shop's state (stock, day of the episode, demand generator) and the
state of the agent's exploration generator. `DESIGN.md` explains why each of these is saved.
Checkpoint files (`*.ckpt`) are ignored by git.

## Repository layout

```
lab08_core.py          the shop, the three routes and the checks (supplied, unchanged)
shoplearn/
  __main__.py          python -m shoplearn
  cli.py               the three commands, argument checks, error messages
  training.py          Settings, TrainingState, the training loop
  checkpoint.py        save / load, format version, checksum, consistency checks
  learners.py          my Lab 07 functions: bellman_backup, epsilon_greedy, q_update
tests/                 pytest: learners, training, checkpoint, command line
.github/workflows/     CI: the tests and a smoke test on every push
requirements.txt       pinned dependencies
DESIGN.md              design notes
```

## Tests and CI

`python -m pytest` runs 98 tests. They check that one run equals `run_q_learning`, that any
split into sessions (through real files) gives the same table bit for bit, that resuming runs
only the new days, and that every failure case above ends with a short message, no traceback
and no `--out` written. GitHub Actions runs them on every push (badge at the top), with Python
3.12 and the pinned versions, followed by a train / resume / evaluate smoke test.
