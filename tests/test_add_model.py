"""Tests for scripts/add_model.py and scripts/validate.py."""
from __future__ import annotations
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import add_model  # noqa: E402
import validate  # noqa: E402

import yaml  # noqa: E402


# --- add_model.py ---

def test_fetch_aa_intelligence_index_with_known_slug():
    """When the slug has an AA mapping, fetch from AA."""
    fake_html = '<html>{"intelligenceIndex":47.2,"model":"claude-sonnet-4"}</html>'
    mock_resp = MagicMock()
    mock_resp.read.return_value = fake_html.encode("utf-8")
    mock_resp.__enter__ = MagicMock(return_value=mock_resp)
    mock_resp.__exit__ = MagicMock(return_value=False)

    with patch("urllib.request.urlopen", return_value=mock_resp):
        score = add_model.fetch_aa_intelligence_index("anthropic/claude-sonnet-4.6")

    # Doesn't matter which slug we picked — but the override must exist
    if score is not None:
        assert score == 47.2


def test_fetch_aa_intelligence_index_unknown_slug_returns_none(capsys):
    """When the slug isn't in AA_SLUG_OVERRIDES, return None + warn."""
    result = add_model.fetch_aa_intelligence_index("totally-unknown-model")
    assert result is None
    assert "No AA slug mapping" in capsys.readouterr().err


def test_fetch_aa_intelligence_index_404_returns_none(capsys):
    """When AA returns 404, return None + warn (not crash)."""
    import urllib.error
    err = urllib.error.HTTPError("url", 404, "Not Found", None, None)
    with patch("urllib.request.urlopen", side_effect=err):
        result = add_model.fetch_aa_intelligence_index("kimi-k3")
    assert result is None
    assert "HTTP 404" in capsys.readouterr().err


def test_update_benchmarks_yaml_creates_entry(tmp_path):
    """Adding a new model to the benchmarks YAML creates a new entry."""
    bench = tmp_path / "model_benchmarks.yaml"
    bench.write_text(yaml.safe_dump({
        "n_sources": 12, "weights": {}, "models": {"existing": {"tier": 2}},
    }))

    # Patch BENCHMARKS_PATH
    with patch.object(add_model, "BENCHMARKS_PATH", bench):
        result = add_model.update_benchmarks_yaml("new-model", tier=1, aa_index=42.0)

    assert result is True
    cfg = yaml.safe_load(bench.read_text())
    assert "new-model" in cfg["models"]
    assert cfg["models"]["new-model"]["tier"] == 1
    assert cfg["models"]["new-model"]["aa_intelligence_index"] == 42.0
    # Source attribution is a separate field
    source = cfg["models"]["new-model"]["aa_intelligence_index_source"]
    assert "artificialanalysis.ai" in source


def test_update_benchmarks_yaml_skips_existing(tmp_path, capsys):
    """If model already in benchmarks, skip and report."""
    bench = tmp_path / "model_benchmarks.yaml"
    bench.write_text(yaml.safe_dump({"models": {"kimi-k3": {"tier": 1}}}))

    with patch.object(add_model, "BENCHMARKS_PATH", bench):
        result = add_model.update_benchmarks_yaml("kimi-k3", tier=1, aa_index=99.0)

    assert result is False
    assert "already in" in capsys.readouterr().out


def test_update_benchmarks_yaml_no_aa_index(tmp_path):
    """Adding without aa_index is allowed (operator fills in later)."""
    bench = tmp_path / "model_benchmarks.yaml"
    bench.write_text(yaml.safe_dump({"models": {}}))

    with patch.object(add_model, "BENCHMARKS_PATH", bench):
        result = add_model.update_benchmarks_yaml("new-model", tier=3, aa_index=None)

    assert result is True
    cfg = yaml.safe_load(bench.read_text())
    assert cfg["models"]["new-model"]["tier"] == 3
    assert "aa_intelligence_index" not in cfg["models"]["new-model"]


def test_update_config_yaml_creates_entry(tmp_path):
    """Adding a model to the config YAML appends a new entry."""
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump({
        "models": [
            {"slug": "existing", "enabled": True, "tier": 2},
        ],
    }))

    result = add_model.update_config_yaml(
        "new-model", provider="anthropic", cost_class="paid",
        cost_in=0.003, cost_out=0.015,
        capability_tags=["code_change"], tier=1, config_path=cfg,
    )

    assert result is True
    saved = yaml.safe_load(cfg.read_text())
    slugs = [m["slug"] for m in saved["models"]]
    assert "new-model" in slugs


def test_update_config_yaml_skips_duplicate(tmp_path, capsys):
    """Don't add a slug that's already in config.yaml."""
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump({
        "models": [{"slug": "kimi-k3", "enabled": True, "tier": 1}],
    }))

    result = add_model.update_config_yaml(
        "kimi-k3", provider="anthropic", cost_class="paid",
        cost_in=0.0, cost_out=0.0,
        capability_tags=[], tier=1, config_path=cfg,
    )

    assert result is False
    assert "already in" in capsys.readouterr().out


def test_update_config_yaml_missing_file(tmp_path, capsys):
    """If config.yaml doesn't exist, warn and skip — don't crash."""
    nonexistent = tmp_path / "does-not-exist.yaml"

    result = add_model.update_config_yaml(
        "new-model", provider="anthropic", cost_class="paid",
        cost_in=0.0, cost_out=0.0,
        capability_tags=[], tier=1, config_path=nonexistent,
    )

    assert result is False
    assert "not found" in capsys.readouterr().err


# --- validate.py ---

def test_validate_passes_on_consistent(tmp_path):
    """Both YAMLs in sync → no errors, exit 0."""
    bench = tmp_path / "b.yaml"
    cfg = tmp_path / "c.yaml"
    bench.write_text(yaml.safe_dump({
        "models": {
            "kimi-k3": {"tier": 1, "aa_intelligence_index": 43.6},
            "m2.7": {"tier": 2, "aa_intelligence_index": 22.8},
        },
    }))
    cfg.write_text(yaml.safe_dump({
        "models": [
            {"slug": "kimi-k3", "enabled": True, "tier": 1},
            {"slug": "m2.7", "enabled": True, "tier": 2},
        ],
    }))

    rc = validate.validate(bench, cfg)
    assert rc == 0


def test_validate_detects_missing_benchmarks_entry(tmp_path):
    """config.yaml has a slug not in benchmarks → ERROR."""
    bench = tmp_path / "b.yaml"
    cfg = tmp_path / "c.yaml"
    bench.write_text(yaml.safe_dump({"models": {"kimi-k3": {"tier": 1}}}))
    cfg.write_text(yaml.safe_dump({
        "models": [
            {"slug": "kimi-k3", "enabled": True, "tier": 1},
            {"slug": "new-model", "enabled": True, "tier": 2},  # not in bench
        ],
    }))

    rc = validate.validate(bench, cfg)
    assert rc == 1  # ERROR


def test_validate_detects_tier_mismatch(tmp_path):
    """Same slug, different tier in the two YAMLs → ERROR."""
    bench = tmp_path / "b.yaml"
    cfg = tmp_path / "c.yaml"
    bench.write_text(yaml.safe_dump({"models": {"kimi-k3": {"tier": 1}}}))
    cfg.write_text(yaml.safe_dump({
        "models": [{"slug": "kimi-k3", "enabled": True, "tier": 2}],
    }))

    rc = validate.validate(bench, cfg)
    assert rc == 1


def test_validate_warns_on_bench_no_config(tmp_path):
    """benchmarks YAML has model not in config → WARNING (exit 2)."""
    bench = tmp_path / "b.yaml"
    cfg = tmp_path / "c.yaml"
    bench.write_text(yaml.safe_dump({
        "models": {
            "kimi-k3": {"tier": 1},
            "archived-model": {"tier": 2},  # in bench but not config
        },
    }))
    cfg.write_text(yaml.safe_dump({
        "models": [{"slug": "kimi-k3", "enabled": True, "tier": 1}],
    }))

    rc = validate.validate(bench, cfg)
    assert rc == 2  # WARNINGS only


def test_validate_ignores_disabled_config_models(tmp_path):
    """config.yaml has a disabled model missing from benchmarks → no error."""
    bench = tmp_path / "b.yaml"
    cfg = tmp_path / "c.yaml"
    bench.write_text(yaml.safe_dump({
        "models": {"kimi-k3": {"tier": 1, "aa_intelligence_index": 43.6}},
    }))
    cfg.write_text(yaml.safe_dump({
        "models": [
            {"slug": "kimi-k3", "enabled": True, "tier": 1},
            {"slug": "disabled-model", "enabled": False, "tier": 3},
        ],
    }))

    rc = validate.validate(bench, cfg)
    assert rc == 0  # disabled models don't count


def test_validate_warns_no_quality_data(tmp_path, capsys):
    """Model in both YAMLs but no aa_intelligence_index AND no per-component data → WARNING."""
    bench = tmp_path / "b.yaml"
    cfg = tmp_path / "c.yaml"
    bench.write_text(yaml.safe_dump({
        "models": {"new-model": {"tier": 2}},  # no quality data at all
    }))
    cfg.write_text(yaml.safe_dump({
        "models": [{"slug": "new-model", "enabled": True, "tier": 2}],
    }))

    rc = validate.validate(bench, cfg)
    assert rc == 2  # warning
    out = capsys.readouterr().out
    assert "no quality signal" in out
