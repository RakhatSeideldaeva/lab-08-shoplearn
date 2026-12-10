"""The program as a stranger runs it: ``python -m shoplearn`` in a subprocess, from the repo root."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from shoplearn.training import Settings

ROOT = Path(__file__).resolve().parent.parent


def run(*args, cwd=ROOT):
    """Run the program; return (exit code, stdout, stderr)."""
    done = subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)], cwd=cwd,
                          capture_output=True, text=True, timeout=300, check=False)
    return done.returncode, done.stdout, done.stderr


def train(out, days, *extra, fee=200, seed=1):
    code, _, err = run("train", "--fee", fee, "--days", days, "--seed", seed, "--out", out, *extra)
    assert code == 0, err
    return out


def evaluate(path):
    code, out, err = run("evaluate", path)
    assert code == 0, err
    return json.loads(out)  # fails unless stdout is exactly one JSON value


def assert_clean_failure(code, out, err, *, expected_code=None):
    assert code != 0
    if expected_code is not None:
        assert code == expected_code
    assert "Traceback" not in err and "Traceback" not in out
    assert err.strip(), "a failure must say what is wrong on stderr"
    assert len(err.strip().splitlines()) <= 6, "the message must be short"


# --- the contract that works ---------------------------------------------------------------


def test_evaluate_reports_the_contract_keys(tmp_path, reference):
    report = evaluate(train(tmp_path / "a.ckpt", 500))
    assert report["days_trained"] == 500 and report["fee"] == 200 and report["seed"] == 1
    assert len(report["policy"]) == 11 and all(isinstance(a, int) for a in report["policy"])
    assert report["regret"] == pytest.approx(report["optimum"] - report["score"])
    assert report["regret"] >= -1e-6
    q = reference(Settings(fee=200, seed=1), 500)
    assert report["q_sha256"] == hashlib.sha256(
        np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def test_two_sessions_equal_one_session(tmp_path):
    one = evaluate(train(tmp_path / "one.ckpt", 450, "--epsilon", "0.1"))
    split = tmp_path / "split.ckpt"
    train(split, 170, "--epsilon", "0.1")
    train(split, 280, "--resume", split)  # same file in and out; saved epsilon applies
    two = evaluate(split)
    assert two["q_sha256"] == one["q_sha256"] and two["days_trained"] == 450
    assert two == one


def test_resume_accepts_matching_optional_settings(tmp_path):
    path = train(tmp_path / "a.ckpt", 50, "--alpha", "0.3", "--half-life", "inf")
    train(tmp_path / "b.ckpt", 50, "--resume", path, "--alpha", "0.3", "--half-life", "inf",
          "--epsilon", "0.2")
    assert evaluate(tmp_path / "b.ckpt")["days_trained"] == 100


def test_same_command_same_table(tmp_path):
    a = evaluate(train(tmp_path / "a.ckpt", 300, fee=50, seed=9))
    b = evaluate(train(tmp_path / "b.ckpt", 300, fee=50, seed=9))
    assert a["q_sha256"] == b["q_sha256"]
    assert (tmp_path / "a.ckpt").read_bytes() == (tmp_path / "b.ckpt").read_bytes()


def test_compare_prints_one_json_object():
    code, out, err = run("compare", "--fee", 200, "--days", 300, "--n-seeds", 2)
    assert code == 0, err
    report = json.loads(out)
    assert report["fee"] == 200 and report["days"] == 300 and report["n_seeds"] == 2
    routes = {r["route"]: r for r in report["routes"]}
    assert set(routes) == {"order-up-to sweep", "value iteration", "Q-learning"}
    assert routes["Q-learning"]["runs"] == 2 and routes["value iteration"]["regret_mean"] == 0.0
    for r in routes.values():
        assert {"runs", "regret_mean", "score_sd"} <= set(r)


# --- what must fail cleanly ----------------------------------------------------------------


@pytest.mark.parametrize("args", [
    [],
    ["fly"],
    ["train", "--days", "5", "--seed", "0", "--out", "x.ckpt"],                 # no --fee
    ["train", "--fee", "0", "--seed", "0", "--out", "x.ckpt"],                  # no --days
    ["train", "--fee", "0", "--days", "5", "--seed", "0"],                      # no --out
    ["train", "--fee", "-1", "--days", "5", "--seed", "0", "--out", "x.ckpt"],
    ["train", "--fee", "1.5", "--days", "5", "--seed", "0", "--out", "x.ckpt"],
    ["train", "--fee", "0", "--days", "0", "--seed", "0", "--out", "x.ckpt"],
    ["train", "--fee", "0", "--days", "5", "--seed", "-3", "--out", "x.ckpt"],
    ["train", "--fee", "0", "--days", "5", "--seed", "0", "--out", "x.ckpt", "--alpha", "0"],
    ["train", "--fee", "0", "--days", "5", "--seed", "0", "--out", "x.ckpt", "--alpha", "1.2"],
    ["train", "--fee", "0", "--days", "5", "--seed", "0", "--out", "x.ckpt", "--alpha", "nan"],
    ["train", "--fee", "0", "--days", "5", "--seed", "0", "--out", "x.ckpt", "--half-life", "0"],
    ["train", "--fee", "0", "--days", "5", "--seed", "0", "--out", "x.ckpt", "--half-life", "-inf"],
    ["train", "--fee", "0", "--days", "5", "--seed", "0", "--out", "x.ckpt", "--epsilon", "2"],
    ["train", "--fee", "0", "--days", "5", "--seed", "0", "--out", "x.ckpt", "--epsilon", "x"],
    ["evaluate"],
    ["compare", "--fee", "0", "--days", "10", "--n-seeds", "1"],
    ["compare", "--fee", "0", "--days", "0", "--n-seeds", "2"],
    ["compare", "--fee", "0", "--n-seeds", "2"],
])
def test_wrong_arguments(tmp_path, args):
    target = tmp_path / "x.ckpt"
    code, out, err = run(*[target if a == "x.ckpt" else a for a in args])
    assert_clean_failure(code, out, err, expected_code=2)
    assert not target.exists()


@pytest.fixture
def saved(tmp_path):
    return train(tmp_path / "saved.ckpt", 120)


def resume(tmp_path, source, *extra, fee=200, seed=1):
    out = tmp_path / "out.ckpt"
    out.write_text("previous content")
    code, stdout, err = run("train", "--fee", fee, "--days", 10, "--seed", seed, "--out", out,
                            "--resume", source, *extra)
    return code, stdout, err, out


@pytest.mark.parametrize("extra, kwargs, word", [
    ([], {"fee": 100}, "--fee"),
    ([], {"seed": 2}, "--seed"),
    (["--alpha", "0.4"], {}, "--alpha"),
    (["--half-life", "inf"], {}, "--half-life"),
    (["--epsilon", "0"], {}, "--epsilon"),
])
def test_resume_with_other_settings_is_refused(tmp_path, saved, extra, kwargs, word):
    code, out, err, target = resume(tmp_path, saved, *extra, **kwargs)
    assert_clean_failure(code, out, err, expected_code=1)
    assert word in err and "match" in err
    assert target.read_text() == "previous content", "--out must not be written"


def test_resume_from_missing_file(tmp_path):
    code, out, err, target = resume(tmp_path, tmp_path / "missing.ckpt")
    assert_clean_failure(code, out, err, expected_code=1)
    assert "does not exist" in err and target.read_text() == "previous content"


@pytest.mark.parametrize("damage", [
    lambda b: b[: len(b) // 2],                         # truncated
    lambda b: b[:-3],                                   # last bytes lost
    lambda b: b"",                                      # empty
    lambda b: b.replace(b'"days_trained": 120', b'"days_trained": 999'),  # edited
    lambda b: b.replace(b'"version": 1', b'"version": 7'),               # unknown version
    lambda b: bytes(range(256)),                        # not text
])
def test_resume_and_evaluate_refuse_damaged_files(tmp_path, saved, damage):
    saved.write_bytes(damage(saved.read_bytes()))
    code, out, err, target = resume(tmp_path, saved)
    assert_clean_failure(code, out, err, expected_code=1)
    assert target.read_text() == "previous content"
    code, out, err = run("evaluate", saved)
    assert_clean_failure(code, out, err, expected_code=1)
    assert out == ""


def test_out_into_missing_folder(tmp_path):
    code, out, err = run("train", "--fee", 0, "--days", 5, "--seed", 0,
                         "--out", tmp_path / "nope" / "x.ckpt")
    assert_clean_failure(code, out, err, expected_code=1)
