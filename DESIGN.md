# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Q table (11 × 11) | Saved, every float exactly (`repr` round-trips); `-inf` cells as `null` | It is what was learned. It cannot be recomputed without replaying every day. |
| Visit count of each (stock, order) pair | Saved | The step size of the next update is `alpha / (1 + visits / half_life)`. Without the counts the step sizes would restart at `alpha` and the table would differ from one run. |
| Shop state: stock on the shelf, day of the 100-day episode, demand generator (`InventoryEnv.get_state()`) | Saved | The next day's demand and the next episode reset depend on all three. |
| Agent's exploration generator (PCG64 state) | Saved | `epsilon_greedy` draws from it every day; a fresh generator would choose different actions. |
| The stock the agent sees next | Recomputed: it is the shop's stock | After every step, or after the reset at the end of an episode, the agent's state equals the shop's stock, so saving it twice could only let the two disagree. |
| `fee`, `seed`, `alpha`, `half_life`, `epsilon` | Saved | They define the run. A resume checks the command line against them, and `evaluate` reports them. |
| Days trained over all sessions | Saved | `evaluate` reports it. It is also checked against the sum of the visit counts and against the shop's day (`days % 100`), so a file whose parts do not fit together is refused. |
| Format name, version (1), SHA-256 of the content | Saved | They let `load` refuse another file, a newer format, or a damaged or edited file. |
| γ = 0.95 | Not saved: a constant of the program | The assignment fixes it everywhere. |
| Legality mask, shop parameters | Recomputed from `fee` | They follow from `ShopParams(order_fixed_cost=fee)`. |
| Greedy policy, score, optimum, regret, `q_sha256` | Recomputed by `evaluate` | They follow from Q and the fee. Value iteration takes about 0.1 s, so storing the results would only add copies that can go stale. |

**Why not save only fee, seed and days and replay?** Replaying would give the same table, because
the program is deterministic, but it would not be remembering. It would relearn everything in
every session. The cost grows with the total days. On my machine 1,000,000 days of training took
17.2 s, and resuming that checkpoint for 1 more day took 0.10 s. With replay, every later
session would pay the 17.2 s again before it did any new work. Replay is also fragile. It needs
exactly the same code and the same random streams as every earlier session. A newer numpy that
changes a generator, an edit to `learners.py`, or a change of a default setting would silently
give a different table, with nothing in the file to show it. A checkpoint holds the table itself,
so it stays valid whatever the code does later.

## 2. Tools and storage

- **Checkpoint format: JSON (standard library) with a version and a SHA-256 checksum.** I
  considered `numpy.savez` (`.npz`). It is compact and exact for arrays, but the generator states
  are nested dicts with 128-bit integers, which `.npz` can only keep through `pickle`. Loading a
  pickle runs code from the file, and the file can't be read by people. JSON keeps Python's big
  integers and round-trips floats exactly. A person can read it, and at about 3 kB its size does
  not matter. The checksum covers what JSON cannot see by itself, a file that is still valid
  JSON but was edited or partly overwritten.
- **Command line library: `argparse` (standard library).** I considered `click`/`typer`. They
  are nicer to write, but they add a dependency for three subcommands. `argparse` already gives
  subcommands, required options, a usage line and exit code 2 on bad input. A small type
  function for each argument checks the README's ranges and writes the message.
- **Test tool: `pytest`.** I considered `unittest` (standard library). pytest's
  `parametrize` lets one test cover all the splits of the days and all the damaged files, and
  `tmp_path` gives each test its own folder for checkpoints. The CLI tests run
  `python -m shoplearn` in a subprocess, the way the grader runs it, so exit codes, stderr and
  "no traceback" are really tested.
- **Dependency pinning: `requirements.txt` with exact `==` versions** (numpy 2.3.5, pytest
  9.0.2 and pytest's four dependencies), checked by a fresh install with Python 3.12. I
  considered `uv` with `uv.lock`. It locks better (hashes, platforms), but it needs one more
  tool on the grader's and the CI machine. The program needs only numpy, so a flat list that
  plain `pip` installs is enough. It also needs no `-e .`, because `python -m shoplearn` runs
  from the repository root.
- **CI: GitHub Actions** (`.github/workflows/tests.yml`), on every push to every branch and on
  pull requests. Ubuntu, Python 3.12, `pip install -r requirements.txt`, `pytest -v`, then a
  smoke test that trains 3,000 days once and 1,000 + 2,000 days in two sessions, and checks with
  `cmp` that the two `evaluate` outputs are identical. I considered GitLab CI, but the code is on
  GitHub, and Actions needs no extra account or setup.

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| Missing or unknown argument, no subcommand | argparse usage + one error line, exit 2 | `test_cli.py::test_wrong_arguments` |
| Argument out of range (`--fee -1`, `--days 0`, `--alpha 0`/`1.2`/`nan`, `--half-life 0`/`-inf`, `--epsilon 2`, `--n-seeds 1`, …) | Error that names the argument and the allowed range, exit 2, `--out` not created | `test_cli.py::test_wrong_arguments`, `test_training.py::test_settings_out_of_range_are_rejected` |
| Checkpoint does not exist | `shoplearn: error: checkpoint 'x' does not exist`, exit 1 | `test_cli.py::test_resume_from_missing_file`, `test_checkpoint.py::test_missing_file` |
| Checkpoint truncated, empty or not text | "is damaged (not complete JSON / not UTF-8 text)", exit 1 | `test_cli.py::test_resume_and_evaluate_refuse_damaged_files`, `test_checkpoint.py::test_truncated_file`, `::test_binary_garbage` |
| Checkpoint edited (still valid JSON) | "damaged (checksum does not match the content)", exit 1 | `test_checkpoint.py::test_edited_number_fails_checksum`, `test_cli.py::test_resume_and_evaluate_refuse_damaged_files` |
| Checkpoint of another format version, or not a checkpoint | "format version 7 is not supported …" / "not a shoplearn checkpoint", exit 1 | `test_checkpoint.py::test_unknown_version`, `::test_other_json_file` |
| Content that does not fit together even with a valid checksum (wrong shape, impossible visits, day ≠ days % 100, wrong generator) | "damaged (…)", exit 1 | `test_checkpoint.py::test_inconsistent_content_with_valid_checksum` |
| Resume with `--fee`, `--seed`, `--alpha`, `--half-life` or `--epsilon` different from the file | Names every setting that differs, exit 1, `--out` untouched | `test_cli.py::test_resume_with_other_settings_is_refused` |
| `--out` in a folder that does not exist / cannot be written | "cannot write checkpoint …", exit 1 | `test_cli.py::test_out_into_missing_folder`, `test_checkpoint.py::test_save_into_missing_folder` |
| Crash or Ctrl-C while writing | Written to a temporary file, then `os.replace`: the old `--out` stays complete; Ctrl-C prints one line, exit 130 | `test_checkpoint.py::test_save_leaves_no_temporary_files` (the Ctrl-C path is not tested) |

**One failure the program does not handle:** a checkpoint does not record which code made it. If
`learners.py` (or numpy's random streams) changes between two sessions, a resume is accepted and
the table quietly becomes a mix of two learners. It is no longer the table one run would give,
and nothing says so. To handle it, `save` would store a hash of `learners.py` and
`lab08_core.py` and the numpy version. `load` would then refuse a resume, or at least warn, when
they differ. This needs a format version 2, and version 1 files would still be readable for
`evaluate`.

## 4. AI-use declaration

I used Claude (Anthropic, Claude Opus 5.5) with a code workspace.

What the AI did:
• Read the assignment and lab08_core.py, and moved my three functions from my Lab 07 notebook into shoplearn/learners.py without changing their logic (only adding docstrings and type hints).
• Wrote the rest of the repository code: shoplearn/cli.py, training.py, checkpoint.py, init.py, main.py, all tests in tests/, the CI workflow, requirements.txt, pyproject.toml, and .gitignore.
• Wrote README.md and DESIGN.md, and created the Git commits step by step, merging the checkpoint branch into main.
• Ran the program from a fresh clone with Python 3.12 to produce all numbers reported in the documentation (scores, regret, q_sha256, 17.2 s and 0.10 s runtimes, ~3 kB file size, and 98 passing tests).

What I did:
• Provided my existing functions from Lab 07 as the core learning logic (lab08_core.py came from the instructor and was not changed).
• Reviewed all generated code and documentation. I am responsible for the final submission and can explain every line—especially how the training loop matches run_q_learning, why each part of the checkpoint is needed for a bit-for-bit resume, and how error handling keeps —out unwritten on failure.
