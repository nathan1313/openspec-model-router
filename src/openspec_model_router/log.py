"""JSONL routing log writer + replay.

Atomic per-line appends (write to temp + rename) so the log file is never
partially written, even on crash. Replay supports since_ts, limit, and
decision_id (the B4 fix idempotency key).
"""
from __future__ import annotations

import json
import os
import stat
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_LOG_DIR = Path("~/.openspec-model-router/logs").expanduser()


class LogWriteError(OSError):
    """Raised when the log writer cannot persist a decision (disk full, perm denied)."""


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log_path_for(change_id: str, log_dir: Path | None = None) -> Path:
    base = (log_dir or DEFAULT_LOG_DIR).expanduser()
    return base / f"{change_id}.jsonl"


def _atomic_append(path: Path, line: str) -> None:
    """Append one line to the JSONL file atomically.

    Reads existing content (if any), appends the new line, writes to a
    temp file in the same directory, fsyncs, and renames into place.
    The rename guarantees readers never see a partial line; the read+merge
    guarantees we never overwrite existing entries (the bug that broke the
    test suite on 2026-09-26). On any OS error during write/rename, raises
    LogWriteError so callers can surface outcome:log_write_failed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    # Tighten parent dir perms (S1 fix) before writing.
    if path.parent.exists():
        pmode = stat.S_IMODE(os.stat(path.parent).st_mode)
        if pmode & 0o077:
            os.chmod(path.parent, 0o700)
    existing = path.read_text(encoding="utf-8") if path.exists() else ""
    try:
        fd, tmp_name = tempfile.mkstemp(prefix=".jsonl.", dir=str(path.parent))
    except OSError as e:
        raise LogWriteError(f"could not create temp file in {path.parent}: {e}") from e
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp:
            if existing and not existing.endswith("\n"):
                tmp.write("\n")
            tmp.write(existing)
            tmp.write(line)
            if not line.endswith("\n"):
                tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_name, path)
        if path.exists():
            cur = os.stat(path).st_mode & 0o777
            if cur & 0o077:
                os.chmod(path, 0o600)
    except Exception as e:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        if isinstance(e, LogWriteError):
            raise
        raise LogWriteError(f"could not persist log entry to {path}: {e}") from e


def make_decision_id() -> str:
    return str(uuid.uuid4())


def append_decision(entry: dict[str, Any], *, change_id: str, log_dir: Path | None = None) -> Path:
    """Append a single routing-decision entry to the change's JSONL log.

    Caller is responsible for setting decision_id (server-generated UUIDv4).
    Entry MUST be a JSON-serializable dict.
    """
    if "ts" not in entry:
        entry = {**entry, "ts": _utcnow_iso()}
    path = log_path_for(change_id, log_dir=log_dir)
    line = json.dumps(entry, ensure_ascii=False)
    _atomic_append(path, line)
    return path


def load_entries(change_id: str, log_dir: Path | None = None) -> list[dict[str, Any]]:
    path = log_path_for(change_id, log_dir=log_dir)
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def find_by_decision_id(change_id: str, decision_id: str, *, log_dir: Path | None = None) -> dict[str, Any] | None:
    for entry in load_entries(change_id, log_dir=log_dir):
        if entry.get("decision_id") == decision_id:
            return entry
    return None


def record_outcome(
    *,
    change_id: str,
    decision_id: str,
    outcome: str,
    log_dir: Path | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Append an outcome object to the matching log entry (in-place edit).

    Per B4 fix: keyed by decision_id, not (change_id, task_id). Unknown
    decision_id raises KeyError so the caller surfaces a clear error.
    """
    if outcome not in ("success", "failed", "success-after-retry"):
        raise ValueError(f"outcome must be success|failed|success-after-retry, got {outcome!r}")
    path = log_path_for(change_id, log_dir=log_dir)
    if not path.exists():
        raise KeyError(f"no log file for change_id {change_id!r}")
    entries = load_entries(change_id, log_dir=log_dir)
    target_idx: int | None = None
    target_entry: dict[str, Any] | None = None
    for i, entry in enumerate(entries):
        if entry.get("decision_id") == decision_id:
            target_idx = i
            target_entry = entry
            break
    if target_entry is None or target_idx is None:
        raise KeyError(f"unknown decision_id {decision_id!r}")
    outcome_obj = {"outcome": outcome, "ts": _utcnow_iso(), **extra}
    target_entry = {**target_entry, "outcome": outcome_obj}
    entries[target_idx] = target_entry
    # Rewrite the file atomically.
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False))
            f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)
    return target_entry


def replay(
    *,
    change_id: str,
    since_ts: str | None = None,
    limit: int = 100,
    decision_id: str | None = None,
    log_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Return matching entries newest-first.

    decision_id takes precedence over since_ts/limit; an exact match returns
    either one entry or []. Empty log file returns [] (not an error).
    """
    entries = load_entries(change_id, log_dir=log_dir)
    if decision_id is not None:
        for entry in entries:
            if entry.get("decision_id") == decision_id:
                return [entry]
        return []
    if since_ts is not None:
        entries = [e for e in entries if e.get("ts", "") >= since_ts]
    entries = list(reversed(entries))[: max(0, limit)]
    return entries
