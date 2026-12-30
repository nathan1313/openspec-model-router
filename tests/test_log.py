"""Tests for the JSONL routing log writer + replay (Group 4)."""
from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from openspec_model_router import log


@pytest.fixture
def log_dir(tmp_path):
    d = tmp_path / "logs"
    return d


def test_first_write_creates_parent_dir(log_dir):
    assert not log_dir.exists()
    log.append_decision(
        {"decision_id": "d1", "task_id": "t", "model": "m"},
        change_id="abc", log_dir=log_dir,
    )
    assert log_dir.exists()
    assert (log_dir / "abc.jsonl").exists()


def test_log_lines_are_valid_json_one_per_line(log_dir):
    log.append_decision(
        {"decision_id": "d1", "task_id": "t", "model": "m", "msg": "ok\nmore"},
        change_id="abc", log_dir=log_dir,
    )
    log.append_decision(
        {"decision_id": "d2", "task_id": "t2", "model": "m2"},
        change_id="abc", log_dir=log_dir,
    )
    raw = (log_dir / "abc.jsonl").read_text().splitlines()
    assert len(raw) == 2
    for line in raw:
        obj = json.loads(line)  # would raise if invalid
        assert isinstance(obj, dict)


def test_parent_dir_mode_0700(log_dir, monkeypatch):
    """S1 fix: log dir must be created with mode 0700."""
    monkeypatch.setattr(os, "umask", lambda: 0o022)  # simulate default umask
    log.append_decision(
        {"decision_id": "d1", "model": "m"},
        change_id="x", log_dir=log_dir,
    )
    mode = stat.S_IMODE(os.stat(log_dir).st_mode)
    assert mode == 0o700


def test_log_file_mode_0600(log_dir, monkeypatch):
    """S1 fix: log file must be created with mode 0600."""
    monkeypatch.setattr(os, "umask", lambda: 0o022)
    log.append_decision(
        {"decision_id": "d1", "model": "m"},
        change_id="x", log_dir=log_dir,
    )
    fmode = stat.S_IMODE(os.stat(log_dir / "x.jsonl").st_mode)
    assert fmode == 0o600


def test_replay_with_since_ts_filters_correctly(log_dir):
    log.append_decision({"decision_id": "d1", "ts": "2026-01-01T00:00:00Z", "model": "a"}, change_id="x", log_dir=log_dir)
    log.append_decision({"decision_id": "d2", "ts": "2026-02-01T00:00:00Z", "model": "b"}, change_id="x", log_dir=log_dir)
    log.append_decision({"decision_id": "d3", "ts": "2026-03-01T00:00:00Z", "model": "c"}, change_id="x", log_dir=log_dir)
    result = log.replay(change_id="x", since_ts="2026-02-15T00:00:00Z", log_dir=log_dir)
    assert [e["decision_id"] for e in result] == ["d3"]


def test_replay_no_log_file_returns_empty(log_dir):
    result = log.replay(change_id="never-existed", log_dir=log_dir)
    assert result == []


def test_replay_by_decision_id_returns_one(log_dir):
    log.append_decision({"decision_id": "d1", "model": "a"}, change_id="x", log_dir=log_dir)
    log.append_decision({"decision_id": "d2", "model": "b"}, change_id="x", log_dir=log_dir)
    result = log.replay(change_id="x", decision_id="d1", log_dir=log_dir)
    assert len(result) == 1
    assert result[0]["decision_id"] == "d1"


def test_replay_by_unknown_decision_id_returns_empty(log_dir):
    log.append_decision({"decision_id": "d1", "model": "a"}, change_id="x", log_dir=log_dir)
    result = log.replay(change_id="x", decision_id="nope", log_dir=log_dir)
    assert result == []


def test_replay_no_decision_id_does_not_duplicate(log_dir):
    """B4 fix: replay returns the stored entry but does NOT re-append."""
    log.append_decision({"decision_id": "d1", "model": "a"}, change_id="x", log_dir=log_dir)
    pre_lines = (log_dir / "x.jsonl").read_text().splitlines()
    log.replay(change_id="x", decision_id="d1", log_dir=log_dir)
    post_lines = (log_dir / "x.jsonl").read_text().splitlines()
    assert pre_lines == post_lines


def test_record_outcome_keyed_by_decision_id(log_dir):
    log.append_decision({"decision_id": "d1", "task_id": "t1", "model": "a"}, change_id="x", log_dir=log_dir)
    log.append_decision({"decision_id": "d2", "task_id": "t1", "model": "b"}, change_id="x", log_dir=log_dir)
    log.record_outcome(change_id="x", decision_id="d1", outcome="success", log_dir=log_dir)
    entries = log.load_entries("x", log_dir=log_dir)
    d1 = [e for e in entries if e["decision_id"] == "d1"][0]
    d2 = [e for e in entries if e["decision_id"] == "d2"][0]
    assert d1["outcome"]["outcome"] == "success"
    assert "outcome" not in d2  # unchanged


def test_record_outcome_unknown_decision_id_raises(log_dir):
    log.append_decision({"decision_id": "d1", "model": "a"}, change_id="x", log_dir=log_dir)
    with pytest.raises(KeyError, match="unknown decision_id"):
        log.record_outcome(change_id="x", decision_id="nope", outcome="success", log_dir=log_dir)


def test_make_decision_id_is_uuid4():
    import uuid
    d = log.make_decision_id()
    parsed = uuid.UUID(d)
    assert parsed.version == 4
