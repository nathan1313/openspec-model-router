"""Tests for scripts/install_hooks.py."""
from __future__ import annotations
import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import install_hooks  # noqa: E402


def test_install_hook_idempotent_when_already_linked(tmp_path, monkeypatch):
    """If hook is already a symlink to our script, report OK and don't change."""
    # Set up fake repo with hook + script
    fake_repo = tmp_path / "repo"
    fake_src = fake_repo / "scripts" / "pre_commit_hook.py"
    fake_hook = fake_repo / ".git" / "hooks" / "pre-commit"
    (fake_repo / ".git" / "hooks").mkdir(parents=True)
    fake_src.parent.mkdir(parents=True, exist_ok=True)
    fake_src.write_text("# dummy")

    monkeypatch.setattr(install_hooks, "REPO_ROOT", fake_repo)
    monkeypatch.setattr(install_hooks, "HOOK_SOURCE", fake_src)
    monkeypatch.setattr(install_hooks, "HOOK_TARGET", fake_hook)
    # Pre-create the symlink
    fake_hook.symlink_to(fake_src)

    rc = install_hooks.main()
    assert rc == 0
    assert fake_hook.is_symlink()


def test_install_hook_existing_regular_file_refuses(tmp_path, monkeypatch, capsys):
    """If there's an existing regular file hook, refuse to clobber."""
    fake_repo = tmp_path / "repo"
    fake_src = fake_repo / "scripts" / "pre_commit_hook.py"
    fake_hook = fake_repo / ".git" / "hooks" / "pre-commit"
    (fake_repo / ".git" / "hooks").mkdir(parents=True)
    fake_src.parent.mkdir(parents=True, exist_ok=True)
    fake_src.write_text("# dummy")
    fake_hook.write_text("# existing hook")

    monkeypatch.setattr(install_hooks, "REPO_ROOT", fake_repo)
    monkeypatch.setattr(install_hooks, "HOOK_SOURCE", fake_src)
    monkeypatch.setattr(install_hooks, "HOOK_TARGET", fake_hook)

    rc = install_hooks.main()
    assert rc == 1
    assert "exists as a regular file" in capsys.readouterr().out


def test_install_hook_existing_wrong_symlink_refuses(tmp_path, monkeypatch, capsys):
    """If symlink points elsewhere, refuse to clobber."""
    fake_repo = tmp_path / "repo"
    fake_src = fake_repo / "scripts" / "pre_commit_hook.py"
    fake_hook = fake_repo / ".git" / "hooks" / "pre-commit"
    (fake_repo / ".git" / "hooks").mkdir(parents=True)
    fake_src.parent.mkdir(parents=True, exist_ok=True)
    fake_src.write_text("# dummy")

    # Create a symlink pointing at a different file
    other = tmp_path / "other-script"
    other.write_text("# unrelated")
    fake_hook.symlink_to(other)

    monkeypatch.setattr(install_hooks, "REPO_ROOT", fake_repo)
    monkeypatch.setattr(install_hooks, "HOOK_SOURCE", fake_src)
    monkeypatch.setattr(install_hooks, "HOOK_TARGET", fake_hook)

    rc = install_hooks.main()
    assert rc == 1
    assert "points at" in capsys.readouterr().out


def test_install_hook_missing_script_returns_error(tmp_path, monkeypatch, capsys):
    """If our hook script doesn't exist, fail."""
    fake_repo = tmp_path / "repo"
    fake_src = fake_repo / "scripts" / "nonexistent.py"
    fake_hook = fake_repo / ".git" / "hooks" / "pre-commit"
    (fake_repo / ".git" / "hooks").mkdir(parents=True)

    monkeypatch.setattr(install_hooks, "REPO_ROOT", fake_repo)
    monkeypatch.setattr(install_hooks, "HOOK_SOURCE", fake_src)
    monkeypatch.setattr(install_hooks, "HOOK_TARGET", fake_hook)

    rc = install_hooks.main()
    assert rc == 1


def test_install_hook_creates_symlink_when_missing(tmp_path, monkeypatch):
    """When no hook exists, install creates the symlink."""
    fake_repo = tmp_path / "repo"
    fake_src = fake_repo / "scripts" / "pre_commit_hook.py"
    fake_hook = fake_repo / ".git" / "hooks" / "pre-commit"
    (fake_repo / ".git" / "hooks").mkdir(parents=True)
    fake_src.parent.mkdir(parents=True, exist_ok=True)
    fake_src.write_text("# dummy")

    monkeypatch.setattr(install_hooks, "REPO_ROOT", fake_repo)
    monkeypatch.setattr(install_hooks, "HOOK_SOURCE", fake_src)
    monkeypatch.setattr(install_hooks, "HOOK_TARGET", fake_hook)
    # HOOK_TARGET doesn't exist yet

    rc = install_hooks.main()
    assert rc == 0
    assert fake_hook.is_symlink()
    assert fake_hook.resolve() == fake_src.resolve()
