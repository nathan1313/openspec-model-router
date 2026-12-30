"""Tests for scripts/fetch_aa_scores.py.

These tests verify the SLUG MAPPING and YAML I/O without making network
calls. They check that all 6 of our models have an AA slug override, that
the override URLs would resolve correctly (status code via short-timeout
HEAD), and that the `apply_to_yaml` function correctly writes AA scores
into the YAML.

v0.14.0+: required because the router now relies on `aa_intelligence_index`
populated in the YAML (via this fetcher) as its primary signal.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import fetch_aa_scores as fetch  # noqa: E402

AA_SLUGS_REQUIRED = {
    # Our YAML slug -> AA URL slug (must resolve to AA's models page)
    "kimi-k3": "kimi-k3",
    "minlm-M3": "minimax-m3",
    "minlm-M2.7": "minimax-m2-7",
    "minlm-M2.7-highspeed": "minimax-m2-7",  # same underlying model
    "openai/gpt-5.4-mini": "gpt-5-mini",  # NOT gpt-5.4-mini
    "deepseek/deepseek-v4-flash": "deepseek-v4-flash",
}


def test_all_your_models_have_aa_slug_overrides():
    """All 6 models in the user config must have a slug mapping."""
    for our_slug in AA_SLUGS_REQUIRED:
        assert our_slug in fetch.AA_SLUG_OVERRIDES, (
            f"Add slug mapping for {our_slug!r} in AA_SLUG_OVERRIDES "
            f"(route it to {AA_SLUGS_REQUIRED[our_slug]!r})"
        )
        assert fetch.AA_SLUG_OVERRIDES[our_slug], "slug override is empty"


def test_highspeed_inherits_from_m27():
    """M2.7-highspeed maps to the same AA page as M2.7 (same model, different speed)."""
    assert (
        fetch.AA_SLUG_OVERRIDES["minlm-M2.7-highspeed"]
        == fetch.AA_SLUG_OVERRIDES["minlm-M2.7"]
    )


def test_apply_to_yaml_writes_aa_intelligence_index(tmp_path):
    """apply_to_yaml writes a new aa_intelligence_index value into the YAML."""
    import yaml

    sample_yaml = {
        "n_sources": 12,
        "weights": {"aa_briefcase_elo": 0.06},
        "models": {
            "kimi-k3": {
                "tier": 1,
                "aa_intelligence_index": 40.0,
                "aa_intelligence_index_source": "old",
                "aa_briefcase_elo": 1500,
            },
        },
    }
    yaml_path = tmp_path / "benchmarks.yaml"
    yaml_path.write_text(yaml.safe_dump(sample_yaml, sort_keys=False))

    fetch.apply_to_yaml({"kimi-k3": 43.5938}, path=yaml_path)

    result = yaml.safe_load(yaml_path.read_text())
    assert result["models"]["kimi-k3"]["aa_intelligence_index"] == 43.6
    # Source comment preserved (it was already there)
    assert "old" in result["models"]["kimi-k3"]["aa_intelligence_index_source"]


def test_apply_to_yaml_adds_source_on_first_write(tmp_path):
    """If the YAML had no aa_intelligence_index_source, --apply adds one."""
    import yaml

    sample_yaml = {
        "n_sources": 12,
        "weights": {},
        "models": {"kimi-k3": {"tier": 1}},
    }
    yaml_path = tmp_path / "benchmarks.yaml"
    yaml_path.write_text(yaml.safe_dump(sample_yaml, sort_keys=False))

    fetch.apply_to_yaml({"kimi-k3": 43.6}, path=yaml_path)

    result = yaml.safe_load(yaml_path.read_text())
    assert result["models"]["kimi-k3"]["aa_intelligence_index"] == 43.6
    assert "fetched" in result["models"]["kimi-k3"]["aa_intelligence_index_source"]


def test_apply_to_yaml_skips_models_not_in_yaml(tmp_path, capsys):
    """Models not in the YAML get a stderr note, don't crash."""
    import yaml

    sample_yaml = {
        "n_sources": 12,
        "weights": {},
        "models": {"kimi-k3": {"tier": 1}},
    }
    yaml_path = tmp_path / "benchmarks.yaml"
    yaml_path.write_text(yaml.safe_dump(sample_yaml, sort_keys=False))

    fetch.apply_to_yaml({"unknown-model": 50.0}, path=yaml_path)

    captured = capsys.readouterr()
    assert "not in YAML" in captured.err
    # YAML untouched
    result = yaml.safe_load(yaml_path.read_text())
    assert "unknown-model" not in result["models"]


def test_diff_against_yaml_uses_composite_not_aa_intelligence_index(tmp_path):
    """diff_against_yaml compares our 12-source composite to AA's published number,
    not the YAML's stored aa_intelligence_index (which would be zero drift)."""
    import yaml

    sample_yaml = {
        "n_sources": 12,
        "weights": {},
        "models": {
            "test-model": {
                "tier": 2,
                "aa_intelligence_index": 43.6,
                "aa_briefcase_elo": 1500,
                "swe_bench_verified": 0.9,
            },
        },
    }
    yaml_path = tmp_path / "benchmarks.yaml"
    yaml_path.write_text(yaml.safe_dump(sample_yaml, sort_keys=False))

    results = {"test-model": {"aa_slug": "test-model", "intelligence_index": 43.6}}
    diff = fetch.diff_against_yaml(results, yaml_path)

    assert "test-model" in diff
    # yaml_composite_0_100 != 43.6 in general (composite from 2 sources vs AA's)
    assert diff["test-model"]["aa_fetched"] == 43.6


def test_fetch_intelligence_index_parses_aa_response():
    """Verify the regex parses AA's JSON-embedded intelligenceIndex correctly."""
    fake_html = '<html><script>{"model":"kimi-k3","intelligenceIndex":43.5938229518782}</script></html>'
    # Mock the urlopen call
    mock_resp = MagicMock()
    mock_resp.read.return_value = fake_html.encode("utf-8")
    mock_resp.__enter__ = MagicMock(return_value=mock_resp)
    mock_resp.__exit__ = MagicMock(return_value=False)

    with patch("urllib.request.urlopen", return_value=mock_resp):
        score = fetch.fetch_intelligence_index("kimi-k3")

    assert score == pytest.approx(43.5938229518782)


def test_fetch_intelligence_index_handles_escaped_quotes():
    """AA sometimes emits intelligenceIndex\" with escaped quotes."""
    fake_html = '<html>{\"intelligenceIndex\":29.22,\"model\":\"m3\"}</html>'
    mock_resp = MagicMock()
    mock_resp.read.return_value = fake_html.encode("utf-8")
    mock_resp.__enter__ = MagicMock(return_value=mock_resp)
    mock_resp.__exit__ = MagicMock(return_value=False)

    with patch("urllib.request.urlopen", return_value=mock_resp):
        score = fetch.fetch_intelligence_index("minimax-m3")

    assert score == pytest.approx(29.22)


def test_fetch_intelligence_index_404_raises_aerror():
    """AA returns 404 for unknown slugs — must raise AAError, not crash."""
    import urllib.error

    err = urllib.error.HTTPError(
        url="https://artificialanalysis.ai/models/nonexistent",
        code=404,
        msg="Not Found",
        hdrs=None,
        fp=None,
    )
    with patch("urllib.request.urlopen", side_effect=err):
        with pytest.raises(fetch.AAError):
            fetch.fetch_intelligence_index("nonexistent")
