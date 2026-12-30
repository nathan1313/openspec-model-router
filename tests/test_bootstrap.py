"""Tests for bootstrap-axes module (v0.5.0 — add-leaderboard-bootstrap)."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from openspec_model_router.bootstrap import (
    BootstrapConfigError,
    BootstrapError,
    BootstrapNetworkError,
    BootstrapSuggestion,
    _axes_from_description,
    _find_or_model,
    _HF_BENCHMARK_TO_AXIS,
    _infer_long_context,
    _normalize_openrouter_slug,
    _parse_hf_scores,
    _pick_latest_hf_json,
    bootstrap_axes_for_slug,
    fetch_hf_leaderboard_index,
    fetch_hf_leaderboard_scores,
    fetch_openrouter_models,
)
from openspec_model_router.config import CANONICAL_AXES


# -----------------------------------------------------------------------------
# Slug normalization
# -----------------------------------------------------------------------------

def test_normalize_openrouter_slug_with_variant():
    canonical, variant = _normalize_openrouter_slug("anthropic/claude-sonnet-4.5:batch")
    assert canonical == "anthropic/claude-sonnet-4.5"
    assert variant == "batch"


def test_normalize_openrouter_slug_no_variant():
    canonical, variant = _normalize_openrouter_slug("meta-llama/Llama-3-70B")
    assert canonical == "meta-llama/Llama-3-70B"
    assert variant is None


def test_find_or_model_exact_full_slug():
    models = [{"id": "anthropic/claude-sonnet-4.5"}, {"id": "other/x"}]
    assert _find_or_model("anthropic/claude-sonnet-4.5", models)["id"] == "anthropic/claude-sonnet-4.5"


def test_find_or_model_last_segment_fallback():
    models = [{"id": "claude-sonnet-4.5"}]
    assert _find_or_model("anthropic/claude-sonnet-4.5", models)["id"] == "claude-sonnet-4.5"


# -----------------------------------------------------------------------------
# Description parser
# -----------------------------------------------------------------------------

def test_axes_from_description_multiple_benchmarks():
    desc = "Top-ranked on MMLU, SWE-bench, and GPQA Diamond."
    axes = _axes_from_description(desc)
    assert axes.get("factual_knowledge") == 0.7
    assert axes.get("code_generation") == 0.7
    assert axes.get("reasoning") == 0.7


def test_axes_from_description_no_benchmarks_returns_empty():
    assert _axes_from_description("a general-purpose chat model") == {}


def test_axes_from_description_unknown_benchmark_ignored():
    # Future-proofing: a benchmark we don't know about must not crash.
    axes = _axes_from_description("Top scores on AQ-bench-2027.")
    assert axes == {}


# -----------------------------------------------------------------------------
# HF score mapper
# -----------------------------------------------------------------------------

def test_hf_benchmark_map_coverage():
    # HF Open LLM Leaderboard v2 covers reasoning + factual + math + IF.
    # `code_generation` / `tool_use` / `long_context` come from OpenRouter instead.
    axes_seen = set(_HF_BENCHMARK_TO_AXIS.values())
    assert "reasoning" in axes_seen
    assert "factual_knowledge" in axes_seen
    assert "math" in axes_seen
    assert "instruction_following" in axes_seen


def test_parse_hf_scores_basic():
    payload = {
        "results": {
            "leaderboard_bbh": {"acc_norm,none": 0.82},
            "leaderboard_arc_challenge": {"acc_norm,none": 0.61},
            "metadata": {"alias": "x"},   # not a benchmark
        },
    }
    out = _parse_hf_scores(payload)
    assert out == {"bbh": 0.82, "arc_challenge": 0.61}


def test_parse_hf_scores_non_dict_payload_returns_none():
    assert _parse_hf_scores([1, 2, 3]) is None
    assert _parse_hf_scores("not a dict") is None
    assert _parse_hf_scores({"results": "wrong"}) is None


# -----------------------------------------------------------------------------
# Context-length inference
# -----------------------------------------------------------------------------

def test_infer_long_context_high_threshold():
    assert _infer_long_context(200_000) == 0.9
    assert _infer_long_context(100_000) == 0.9
    assert _infer_long_context(2_000_000) == 0.9


def test_infer_long_context_mid_threshold():
    assert _infer_long_context(50_000) == 0.7
    assert _infer_long_context(32_000) == 0.7


def test_infer_long_context_below_returns_default():
    assert _infer_long_context(8192) == 0.5
    assert _infer_long_context(0) == 0.5
    assert _infer_long_context(None) is None


# -----------------------------------------------------------------------------
# Pick latest HF file
# -----------------------------------------------------------------------------

def test_pick_latest_hf_json_sorts_by_iso_string():
    files = [
        "org/model/results_2024-06-17T12:00:00.000000.json",
        "org/model/results_2025-02-13T18:27:04.338360.json",
        "org/model/results_2024-10-24T00:00:00.000000.json",
    ]
    latest = _pick_latest_hf_json(files, "org/model")
    assert latest.endswith("2025-02-13T18:27:04.338360.json")


# -----------------------------------------------------------------------------
# Composite (OR preferred, HF fallback)
# -----------------------------------------------------------------------------

def test_composite_openrouter_preferred_skips_hf():
    or_models = [
        {"id": "anthropic/claude-sonnet-4.5", "description": "Top SWE-bench and MMLU."},
    ]
    s = bootstrap_axes_for_slug(
        "anthropic/claude-sonnet-4.5",
        or_models=or_models,
        hf_index=[],
    )
    assert s.matched_source == "openrouter"
    assert s.capability_axes["code_generation"] == 0.7
    assert s.capability_axes["factual_knowledge"] == 0.7


def test_composite_or_hit_records_context_length():
    or_models = [
        {"id": "anthropic/claude-sonnet-4.5", "description": "Model.", "context_length": 200000},
    ]
    s = bootstrap_axes_for_slug(
        "anthropic/claude-sonnet-4.5", or_models=or_models, hf_index=[],
    )
    assert s.capability_axes["long_context"] == 0.9


def test_composite_hf_fallback_when_or_misses():
    s = bootstrap_axes_for_slug(
        "meta-llama/Meta-Llama-3-70B",
        or_models=[],
        hf_index=["meta-llama/Meta-Llama-3-70B"],
        hf_scores_cache={"meta-llama/Meta-Llama-3-70B": {"bbh": 0.82, "mmlu": 0.78}},
    )
    assert s.matched_source == "huggingface"
    assert s.capability_axes["reasoning"] == 0.82
    assert s.capability_axes["factual_knowledge"] == 0.78


def test_composite_no_source_yields_default_axes():
    s = bootstrap_axes_for_slug("totally/unknown-model", or_models=[], hf_index=[])
    assert s.matched_source == "none"
    assert s.capability_axes == {a: 0.5 for a in CANONICAL_AXES}
    assert "no public signal for slug" in s.notes


def test_composite_empty_slug_raises():
    with pytest.raises(BootstrapConfigError):
        bootstrap_axes_for_slug("")


# -----------------------------------------------------------------------------
# Network failure (mocked urlopen)
# -----------------------------------------------------------------------------

def _mock_urlopen(payload):
    """Build a MagicMock that mimics `urlopen(...).read()` returning JSON bytes."""
    cm = MagicMock()
    cm.__enter__.return_value.read.return_value = json.dumps(payload).encode()
    cm.__enter__.return_value.__exit__ = MagicMock(return_value=False)
    return cm


def test_fetch_openrouter_models_returns_data_list(monkeypatch):
    payload = {"data": [{"id": "x/y", "description": "MMLU leader.", "context_length": 200000}]}
    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout: _mock_urlopen(payload))
    models = fetch_openrouter_models(timeout_s=5)
    assert models == payload["data"]


def test_fetch_openrouter_models_404_raises(monkeypatch):
    from urllib.error import HTTPError
    def boom(req, timeout):
        raise HTTPError(req.full_url, 502, "Bad Gateway", {}, None)
    monkeypatch.setattr("urllib.request.urlopen", boom)
    with pytest.raises(BootstrapNetworkError):
        fetch_openrouter_models(timeout_s=5)


def test_fetch_hf_scores_404_returns_none(monkeypatch):
    from urllib.error import HTTPError
    # Index returns the slug present, but the resolve URL 404s.
    index_payload = {
        "siblings": [
            {"rfilename": "org/model/results_2025-02-13T18-27-04.338360.json"},
        ],
    }
    resolve_calls = {"n": 0}
    def urlopen(req, timeout):
        if "datasets/open-llm-leaderboard/results" in req.full_url and "/resolve/" not in req.full_url:
            return _mock_urlopen(index_payload)
        # /resolve/... -> 404
        resolve_calls["n"] += 1
        raise HTTPError(req.full_url, 404, "Not Found", {}, None)
    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    out = fetch_hf_leaderboard_scores("org/model", timeout_s=5)
    assert out is None


def test_fetch_hf_scores_returns_parsed_dict(monkeypatch):
    index_payload = {
        "siblings": [
            {"rfilename": "org/model/results_2025-02-13T18-27-04.338360.json"},
        ],
    }
    results_payload = {
        "results": {
            "leaderboard_bbh": {"acc_norm,none": 0.7},
            "leaderboard_gpqa": {"acc_norm,none": 0.4},
        },
    }
    def urlopen(req, timeout):
        if "/resolve/" in req.full_url:
            return _mock_urlopen(results_payload)
        return _mock_urlopen(index_payload)
    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    out = fetch_hf_leaderboard_scores("org/model", timeout_s=5)
    assert out == {"bbh": 0.7, "gpqa": 0.4}


# -----------------------------------------------------------------------------
# YAML block output
# -----------------------------------------------------------------------------

def test_suggestion_yaml_block_includes_axis_lines():
    s = BootstrapSuggestion(
        slug="org/model",
        matched_source="huggingface",
        matched_model_id="org/model",
        capability_axes={"code_generation": 0.71, "reasoning": 0.82},
        missing_axes=["math"],
    )
    block = s.to_yaml_block()
    assert "org/model" in block
    assert "code_generation: 0.71" in block
    assert "reasoning: 0.82" in block
