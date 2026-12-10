"""Checkpoint files: a ``TrainingState`` written as JSON, read back bit for bit.

Layout (format version 1)::

    {"format": "shoplearn-checkpoint", "version": 1, "sha256": "<hex>", "data": {...}}

``sha256`` is the hash of ``data`` written canonically (sorted keys, no spaces), so a file that
was cut short, edited or corrupted is refused instead of silently training on wrong numbers.
Floats are written with Python's shortest round-trip ``repr``, so every bit of ``q`` comes back.
``-inf`` (orders that do not fit) is written as ``null`` and an endless half-life as ``"inf"``,
so the file is strict JSON that any JSON reader accepts.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from lab08_core import InventoryEnv, legal_mask
from shoplearn.training import Settings, TrainingState

FORMAT = "shoplearn-checkpoint"
VERSION = 1


class CheckpointError(Exception):
    """A checkpoint that cannot be read: missing, damaged, or of a version this code does not read."""


def _digest(data: dict[str, Any]) -> str:
    """SHA-256 of ``data`` in canonical JSON."""
    text = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def to_dict(ts: TrainingState) -> dict[str, Any]:
    """The whole file content for ``ts``."""
    s = ts.settings
    mask = ts.mask
    data = {
        "settings": {
            "fee": s.fee, "seed": s.seed, "alpha": s.alpha, "epsilon": s.epsilon,
            "half_life": "inf" if math.isinf(s.half_life) else s.half_life,
        },
        "days_trained": ts.days_trained,
        "q": [[float(ts.q[i, j]) if mask[i, j] else None for j in range(mask.shape[1])]
              for i in range(mask.shape[0])],
        "visits": [[int(n) for n in row] for row in ts.visits],
        "env": ts.env.get_state(),
        "agent_rng": ts.agent_rng.bit_generator.state,
    }
    return {"format": FORMAT, "version": VERSION, "sha256": _digest(data), "data": data}


def _umask() -> int:
    """The process umask (reading it means setting it, so it is set back at once)."""
    mask = os.umask(0)
    os.umask(mask)
    return mask


def save(ts: TrainingState, path: str | os.PathLike[str]) -> None:
    """Write ``ts`` to ``path`` atomically: the file is either the old one or the complete new one.

    Raises:
        CheckpointError: If the file cannot be written (no such folder, no permission, ...).
    """
    text = json.dumps(to_dict(ts), allow_nan=False) + "\n"
    target = Path(path)
    try:
        fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp",
                                   dir=target.parent if str(target.parent) else ".")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(tmp, 0o666 & ~_umask())  # mkstemp makes 0600; give a normal file's mode
            os.replace(tmp, target)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
    except OSError as exc:
        raise CheckpointError(f"cannot write checkpoint {str(path)!r}: {exc.strerror or exc}") from exc


def load(path: str | os.PathLike[str]) -> TrainingState:
    """Read a checkpoint written by ``save``.

    Raises:
        CheckpointError: With a short reason, if the file is missing, unreadable, not JSON, cut
            short, fails its checksum, has another format or version, or holds values that do not
            fit together.
    """
    name = str(path)
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        raise CheckpointError(f"checkpoint {name!r} does not exist") from None
    except IsADirectoryError:
        raise CheckpointError(f"checkpoint {name!r} is a folder, not a file") from None
    except UnicodeDecodeError:
        raise CheckpointError(f"checkpoint {name!r} is damaged (not UTF-8 text)") from None
    except OSError as exc:
        raise CheckpointError(f"cannot read checkpoint {name!r}: {exc.strerror or exc}") from None
    try:
        doc = json.loads(text)
    except json.JSONDecodeError:
        raise CheckpointError(f"checkpoint {name!r} is damaged (not complete JSON)") from None
    try:
        return from_dict(doc)
    except CheckpointError as exc:
        raise CheckpointError(f"checkpoint {name!r}: {exc}") from None


def from_dict(doc: Any) -> TrainingState:
    """Rebuild a ``TrainingState`` from the file content, checking everything on the way."""
    if not isinstance(doc, dict) or doc.get("format") != FORMAT:
        raise CheckpointError("not a shoplearn checkpoint")
    version = doc.get("version")
    if version != VERSION:
        raise CheckpointError(f"format version {version!r} is not supported (this program reads "
                              f"version {VERSION})")
    data = doc.get("data")
    if not isinstance(data, dict) or doc.get("sha256") != _safe_digest(data):
        raise CheckpointError("damaged (checksum does not match the content)")
    try:
        return _build(data)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise CheckpointError(f"damaged ({exc})") from None


def _safe_digest(data: dict[str, Any]) -> str | None:
    try:
        return _digest(data)
    except (TypeError, ValueError):
        return None


def _int(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{what} must be an integer")
    return value


def _float(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what} must be a number")
    return float(value)


def _build(data: dict[str, Any]) -> TrainingState:
    """The checks behind ``from_dict``; any problem raises KeyError, TypeError or ValueError."""
    raw = data["settings"]
    half_life = float("inf") if raw["half_life"] == "inf" else _float(raw["half_life"], "half_life")
    settings = Settings(fee=_int(raw["fee"], "fee"), seed=_int(raw["seed"], "seed"),
                        alpha=_float(raw["alpha"], "alpha"), half_life=half_life,
                        epsilon=_float(raw["epsilon"], "epsilon"))
    days = _int(data["days_trained"], "days_trained")
    if days < 0:
        raise ValueError("days_trained is negative")

    env = InventoryEnv(settings.params)
    mask = legal_mask(env.params)
    rows, visit_rows = data["q"], data["visits"]
    if (not isinstance(rows, list) or not isinstance(visit_rows, list)
            or len(rows) != mask.shape[0] or len(visit_rows) != mask.shape[0]
            or any(not isinstance(r, list) or len(r) != mask.shape[1] for r in rows + visit_rows)):
        raise ValueError(f"q and visits must be {mask.shape[0]} x {mask.shape[1]} tables")
    q = np.full(mask.shape, -np.inf)
    visits = np.zeros(mask.shape)
    for i in range(mask.shape[0]):
        for j in range(mask.shape[1]):
            n = _int(visit_rows[i][j], "visits")
            if n < 0 or (n and not mask[i, j]):
                raise ValueError(f"visits[{i}][{j}] = {n} is impossible")
            visits[i, j] = n
            if mask[i, j]:
                q[i, j] = _float(rows[i][j], f"q[{i}][{j}]")
                if not math.isfinite(q[i, j]):
                    raise ValueError(f"q[{i}][{j}] is not finite")
            elif rows[i][j] is not None:
                raise ValueError(f"q[{i}][{j}] is an order that does not fit and must be null")
    if visits.sum() != days:
        raise ValueError("visits do not add up to days_trained")

    env.set_state(data["env"])  # ValueError if it is not a saved shop
    shop = env.get_state()
    if shop["stock"] is None or shop["rng"] is None:
        raise ValueError("the shop was saved before it was started")
    if shop["day"] != days % env.params.horizon:
        raise ValueError("the shop's day does not match days_trained")

    rng_state = data["agent_rng"]
    agent_rng = np.random.default_rng(0)
    if not isinstance(rng_state, dict) or rng_state.get("bit_generator") != "PCG64":
        raise ValueError("agent_rng is not a PCG64 state")
    agent_rng.bit_generator.state = rng_state
    return TrainingState(settings, q, visits, env, agent_rng, days)
