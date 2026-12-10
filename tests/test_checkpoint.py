"""The part that remembers: save, load, continue, and refuse damaged files."""

import json

import numpy as np
import pytest

from shoplearn import checkpoint
from shoplearn.checkpoint import CheckpointError
from shoplearn.learners import epsilon_greedy
from shoplearn.training import Settings, start, train

SETTINGS = Settings(fee=200, seed=4)


@pytest.fixture
def saved(tmp_path):
    """A checkpoint after 130 days (mid-episode) and its path."""
    ts = start(SETTINGS)
    train(ts, 130)
    path = tmp_path / "run.ckpt"
    checkpoint.save(ts, path)
    return ts, path


def test_round_trip_is_bit_for_bit(saved):
    ts, path = saved
    back = checkpoint.load(path)
    assert back.settings == ts.settings and back.days_trained == 130
    assert np.array_equal(back.q, ts.q)
    assert back.q.tobytes() == ts.q.tobytes()
    assert np.array_equal(back.visits, ts.visits)
    assert back.env.get_state() == ts.env.get_state()
    assert back.agent_rng.bit_generator.state == ts.agent_rng.bit_generator.state


@pytest.mark.parametrize("splits", [(130, 70), (100, 100), (1, 1, 198), (250, 1), (99, 101)])
def test_resume_through_files_equals_one_run(tmp_path, splits, reference):
    path = tmp_path / "run.ckpt"
    ts = start(SETTINGS)
    for days in splits:
        train(ts, days)
        checkpoint.save(ts, path)
        ts = checkpoint.load(path)
    assert ts.days_trained == sum(splits)
    assert np.array_equal(ts.q, reference(SETTINGS, sum(splits)))


def test_constant_step_size_survives_the_file(tmp_path, reference):
    settings = Settings(fee=0, seed=2, half_life=float("inf"), alpha=0.1)
    path = tmp_path / "inf.ckpt"
    ts = start(settings)
    train(ts, 60)
    checkpoint.save(ts, path)
    assert '"half_life": "inf"' in path.read_text()
    ts = checkpoint.load(path)
    train(ts, 90)
    assert np.array_equal(ts.q, reference(settings, 150))


def test_resume_does_not_replay(saved):
    """Continuing for 5 days must draw 5 actions, not 135."""
    _, path = saved
    calls = []

    def counting(*args):
        calls.append(1)
        return epsilon_greedy(*args)

    ts = checkpoint.load(path)
    train(ts, 5, choose_action=counting)
    assert len(calls) == 5 and ts.days_trained == 135


def test_file_is_strict_json(saved):
    _, path = saved
    json.loads(path.read_text(), parse_constant=lambda c: pytest.fail(f"non-standard {c}"))


def test_missing_file(tmp_path):
    with pytest.raises(CheckpointError, match="does not exist"):
        checkpoint.load(tmp_path / "nope.ckpt")


@pytest.mark.parametrize("keep", [0, 1, 10, 0.5, 0.99])
def test_truncated_file(saved, keep):
    _, path = saved
    data = path.read_bytes()
    path.write_bytes(data[: int(len(data) * keep) if isinstance(keep, float) else keep])
    with pytest.raises(CheckpointError):
        checkpoint.load(path)


def test_binary_garbage(tmp_path):
    path = tmp_path / "bad.ckpt"
    path.write_bytes(b"\xff\xfe\x00garbage")
    with pytest.raises(CheckpointError, match="damaged"):
        checkpoint.load(path)


def test_folder_instead_of_file(tmp_path):
    with pytest.raises(CheckpointError):
        checkpoint.load(tmp_path)


def edit(path, change):
    doc = json.loads(path.read_text())
    change(doc)
    path.write_text(json.dumps(doc))


def test_edited_number_fails_checksum(saved):
    _, path = saved
    edit(path, lambda d: d["data"]["q"][0].__setitem__(0, 123.0))
    with pytest.raises(CheckpointError, match="checksum"):
        checkpoint.load(path)


@pytest.mark.parametrize("version", [0, 2, "1", None])
def test_unknown_version(saved, version):
    _, path = saved
    edit(path, lambda d: d.__setitem__("version", version))
    with pytest.raises(CheckpointError, match="version"):
        checkpoint.load(path)


def test_other_json_file(tmp_path):
    path = tmp_path / "other.json"
    path.write_text('{"hello": "world"}')
    with pytest.raises(CheckpointError, match="not a shoplearn checkpoint"):
        checkpoint.load(path)


def resign(doc):
    doc["sha256"] = checkpoint._digest(doc["data"])


@pytest.mark.parametrize("change", [
    lambda d: d["settings"].__setitem__("fee", -5),
    lambda d: d["settings"].__setitem__("alpha", 2.0),
    lambda d: d.__setitem__("days_trained", 131),
    lambda d: d["q"].pop(),
    lambda d: d["q"][10].__setitem__(5, 1.0),
    lambda d: d["visits"][0].__setitem__(0, -1),
    lambda d: d["env"].__setitem__("day", 77),
    lambda d: d["env"].__setitem__("rng", "seven"),
    lambda d: d["agent_rng"].__setitem__("bit_generator", "MT19937"),
    lambda d: d.pop("agent_rng"),
])
def test_inconsistent_content_with_valid_checksum(saved, change):
    """Even a file whose checksum was recomputed must hold values that fit together."""
    _, path = saved

    def apply(doc):
        change(doc["data"])
        resign(doc)

    edit(path, apply)
    with pytest.raises(CheckpointError, match="damaged"):
        checkpoint.load(path)


def test_save_into_missing_folder(tmp_path):
    with pytest.raises(CheckpointError, match="cannot write"):
        checkpoint.save(start(SETTINGS), tmp_path / "no" / "such" / "dir" / "x.ckpt")


def test_save_leaves_no_temporary_files(saved):
    _, path = saved
    assert [p.name for p in path.parent.iterdir()] == [path.name]


def test_checkpoint_has_a_normal_file_mode(saved):
    _, path = saved
    assert path.stat().st_mode & 0o644 == 0o644
