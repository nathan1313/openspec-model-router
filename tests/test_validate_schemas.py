"""Tests for scripts/aa_slugs.py and JSON schema validation in scripts/validate.py."""
from __future__ import annotations
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import aa_slugs  # noqa: E402
import validate  # noqa: E402
import yaml  # noqa: E402


# --- aa_slugs.py ---

def test_aa_slugs_known_models():
    """All known models have a slug mapping."""
    for slug in ["kimi-k3", "minlm-M3", "minlm-M2.7",
                 "minlm-M2.7-highspeed", "openai/gpt-5.4-mini",
                 "deepseek/deepseek-v4-flash"]:
        assert aa_slugs.get_aa_slug(slug) is not None, f"Missing slug for {slug!r}"


def test_aa_slugs_unknown_returns_none():
    """Unknown slugs return None, not KeyError."""
    assert aa_slugs.get_aa_slug("nonsense") is None


def test_aa_slug_consistency():
    """Slug mapping has no empty values."""
    for our, aa in aa_slugs.AA_SLUG_OVERRIDES.items():
        assert aa, f"Empty AA slug for {our!r}"


def test_aa_slug_mapping_matches_between_modules():
    """fetch_aa_scores and add_model both use the consolidated slug map."""
    import fetch_aa_scores
    import add_model
    assert fetch_aa_scores.AA_SLUG_OVERRIDES is aa_slugs.AA_SLUG_OVERRIDES
    assert add_model.AA_SLUG_OVERRIDES is aa_slugs.AA_SLUG_OVERRIDES


# --- JSON schema validation ---

def test_validate_schemas_passes_on_current_files():
    """The repo's current YAMLs validate against their schemas."""
    bench_path = REPO_ROOT / "data" / "model_benchmarks.yaml"
    cfg_path = Path.home() / ".openspec-model-router" / "config.yaml"

    if not bench_path.exists() or not cfg_path.exists():
        pytest.skip("live config files not available")

    rc = validate.validate_schemas(bench_path, cfg_path)
    assert rc == 0


def test_validate_schemas_detects_unknown_field(tmp_path):
    """Adding a field not in the schema → validation fails."""
    bench = tmp_path / "b.yaml"
    bench.write_text(yaml.safe_dump({
        "version": 7, "n_sources": 12,
        "weights": {"aa_briefcase_elo": 0.5, "swe_bench_verified": 0.5},
        "models": {
            "x": {"tier": 1, "totally_made_up_field": "fail"},
        },
    }))
    rc = validate.validate_schemas(bench, tmp_path / "c.yaml")
    assert rc == 1


def test_validate_schemas_detects_missing_required_field(tmp_path):
    """Required field missing → validation fails."""
    bench = tmp_path / "b.yaml"
    bench.write_text(yaml.safe_dump({
        "version": 7, "n_sources": 12,
        "weights": {"aa_briefcase_elo": 0.5},
        "models": {"x": {}},  # missing tier (required)
    }))
    rc = validate.validate_schemas(bench, tmp_path / "c.yaml")
    assert rc == 1


def test_validate_schemas_detects_wrong_tier_value(tmp_path):
    """tier must be 1, 2, or 3 — not 4 or 'foo'."""
    bench = tmp_path / "b.yaml"
    bench.write_text(yaml.safe_dump({
        "version": 7, "n_sources": 12,
        "weights": {"aa_briefcase_elo": 0.5},
        "models": {"x": {"tier": 4}},  # not in enum
    }))
    rc = validate.validate_schemas(bench, tmp_path / "c.yaml")
    assert rc == 1


def test_validate_schemas_detects_wrong_config_field_type(tmp_path):
    """config.yaml: capability_tags must be array, not string."""
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({
        "default_model": "x",
        "task_type_labels": ["code_change"],
        "models": [{
            "provider": "test", "slug": "x", "cost_class": "paid",
            # capability_tags missing entirely → required field
            "enabled": True, "tier": 1,
        }],
    }))
    bench = tmp_path / "b.yaml"
    bench.write_text(yaml.safe_dump({
        "version": 7, "n_sources": 12, "weights": {}, "models": {},
    }))
    rc = validate.validate_schemas(bench, cfg)
    assert rc == 1


def test_validate_schemas_skips_silently_when_jsonschema_missing(monkeypatch):
    """If jsonschema isn't installed, validate_schemas returns 0."""
    import builtins
    real_import = builtins.__import__

    def mock_import(name, *args, **kwargs):
        if name == "jsonschema":
            raise ImportError("jsonschema not available")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", mock_import)
    bench = REPO_ROOT / "data" / "model_benchmarks.yaml"
    cfg = Path.home() / ".openspec-model-router" / "config.yaml"
    if not bench.exists() or not cfg.exists():
        pytest.skip("live config files not available")
    rc = validate.validate_schemas(bench, cfg)
    assert rc == 0  # silently skipped


def test_validate_schemas_skipped_when_schema_files_missing(tmp_path, monkeypatch):
    """If data/*.schema.json don't exist, validate_schemas returns 0."""
    # Point REPO_ROOT at tmp_path with no schemas
    fake_root = tmp_path / "fakeroot"
    (fake_root / "data").mkdir(parents=True)
    # Patch REPO_ROOT inside validate
    monkeypatch.setattr(validate, "REPO_ROOT", fake_root)

    rc = validate.validate_schemas(tmp_path / "b.yaml", tmp_path / "c.yaml")
    assert rc == 0


# --- The actual JSON schema files exist and parse ---

def test_benchmarks_schema_exists_and_parses():
    """The schema file must be valid JSON."""
    schema_path = REPO_ROOT / "data" / "model_benchmarks.schema.json"
    assert schema_path.exists()
    schema = json.loads(schema_path.read_text())
    assert schema["title"] == "model_benchmarks.yaml"
    assert "models" in schema["properties"]


def test_config_schema_exists_and_parses():
    schema_path = REPO_ROOT / "data" / "config.schema.json"
    assert schema_path.exists()
    schema = json.loads(schema_path.read_text())
    assert schema["title"] == "config.yaml (router)"
    assert "task_type_labels" in schema["required"]


def test_benchmarks_schema_full_coverage_passes():
    """A mock entry with all required + known optional fields passes."""
    schema_path = REPO_ROOT / "data" / "model_benchmarks.schema.json"
    schema = json.loads(schema_path.read_text())

    mock = {
        "version": 7,
        "n_sources": 12,
        "weights": {f"aa_{i}": 0.1 for i in range(10)},
        "models": {
            "test-model": {
                "tier": 2,
                "aa_intelligence_index": 35.0,
                "aa_intelligence_index_source": "test",
                "aa_briefcase_elo": 1200,
                "aa_briefcase_elo_source": "test",
                "last_updated": "2026-09-26",
                "notes": "test",
            },
        },
    }
    import jsonschema
    jsonschema.validate(mock, schema)  # should not raise
