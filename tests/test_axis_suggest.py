"""Tests for the v0.9.0 axis_suggest module."""
from __future__ import annotations

from pathlib import Path

import pytest

from openspec_model_router import axis_suggest
from openspec_model_router.config import Config, ModelDef


def _catalog():
    return Config(
        models=(
            ModelDef(
                "minimax-oauth", "minlm-M3", "subscription", 0.0, 0.0,
                ("code_change",), True, tier=2,
                capability_axes=(
                    ("code_generation", 0.7), ("reasoning", 0.6),
                ),
            ),
            ModelDef(
                "kimi-coding", "kimi-k3", "subscription", 0.0, 0.0,
                ("code_change", "test"), True, tier=2,
                capability_axes=(
                    ("test_writing", 0.6), ("factual_knowledge", 0.5),
                ),
            ),
            ModelDef(
                "openrouter", "gpt-5.4-mini", "paid", 0.00015, 0.0006,
                ("code_change",), True, tier=2,
                # No capability_axes (opted out)
                capability_axes=(),
            ),
        ),
        default_model="minlm-M3",
        task_type_labels=("code_change", "test"),
        difficulty_levels=("easy", "medium", "hard"),
        subscription_margin_threshold=0.15,
        jev_model="jev-latest",
        source_path=Path("/tmp/cfg"),
    )


def _entry(slug, task_type, outcome="success"):
    return {
        "decision_id": f"{slug}-{task_type}-{outcome}-{hash((slug, task_type, outcome)) % 1000}",
        "model": slug,
        "jev_task_type": task_type,
        "outcome": {"outcome": outcome},
    }


def test_high_success_rate_bumps_axes_up():
    """n>=30 with success_rate>=0.85 -> +0.05 bump per axis."""
    entries = [_entry("minlm-M3", "code_change", "success") for _ in range(45)]
    cat = _catalog()
    suggestions = axis_suggest.suggest_axis_updates(catalog=cat, entries=entries)
    assert len(suggestions) == 1
    s = suggestions[0]
    assert s.slug == "minlm-M3"
    assert s.task_type == "code_change"
    assert s.n == 45
    assert s.success_rate == 1.0
    assert s.delta == 0.05
    assert s.suggested_axes == {"code_generation": 0.75, "reasoning": 0.65}


def test_low_success_rate_bumps_axes_down():
    """n>=30 with success_rate<=0.5 -> -0.10 bump per axis."""
    entries = (
        [_entry("kimi-k3", "test", "success") for _ in range(11)]
        + [_entry("kimi-k3", "test", "failed") for _ in range(22)]
    )
    cat = _catalog()
    suggestions = axis_suggest.suggest_axis_updates(catalog=cat, entries=entries)
    assert len(suggestions) == 1
    s = suggestions[0]
    assert s.slug == "kimi-k3"
    assert s.task_type == "test"
    assert s.delta == -0.10
    assert s.suggested_axes == {"test_writing": 0.50, "factual_knowledge": 0.40}


def test_middle_success_rate_no_suggestion():
    """0.5 < success_rate < 0.85 -> no entry (uncertain signal)."""
    entries = (
        [_entry("minlm-M3", "code_change", "success") for _ in range(20)]
        + [_entry("minlm-M3", "code_change", "failed") for _ in range(10)]
    )
    # 30 total, 67% rate
    cat = _catalog()
    suggestions = axis_suggest.suggest_axis_updates(catalog=cat, entries=entries)
    assert suggestions == []


def test_below_min_sample_no_suggestion():
    """n < MIN_EMPIRICAL_SAMPLE_AXES -> no entry."""
    entries = [_entry("minlm-M3", "code_change", "success") for _ in range(5)]
    cat = _catalog()
    suggestions = axis_suggest.suggest_axis_updates(catalog=cat, entries=entries)
    assert suggestions == []


def test_axes_clamped_to_unit_interval():
    """Bump-up at 1.0 doesn't exceed 1.0."""
    cat = Config(
        models=(
            ModelDef(
                "minimax-oauth", "minlm-M3", "subscription", 0.0, 0.0,
                ("code_change",), True, tier=2,
                capability_axes=(("code_generation", 1.0), ("reasoning", 0.99)),
            ),
        ),
        default_model="minlm-M3",
        task_type_labels=("code_change",),
        difficulty_levels=("easy", "medium", "hard"),
        subscription_margin_threshold=0.15,
        jev_model="jev-latest",
        source_path=Path("/tmp/cfg"),
    )
    entries = [_entry("minlm-M3", "code_change", "success") for _ in range(40)]
    suggestions = axis_suggest.suggest_axis_updates(catalog=cat, entries=entries)
    assert suggestions[0].suggested_axes["code_generation"] == 1.0
    assert suggestions[0].suggested_axes["reasoning"] == 1.0


def test_axes_clamped_to_zero():
    """Bump-down at 0.0 doesn't go below 0.0."""
    cat = Config(
        models=(
            ModelDef(
                "kimi-coding", "kimi-k3", "subscription", 0.0, 0.0,
                ("test",), True, tier=2,
                capability_axes=(("test_writing", 0.05), ("factual_knowledge", 0.02)),
            ),
        ),
        default_model="kimi-k3",
        task_type_labels=("test",),
        difficulty_levels=("easy", "medium", "hard"),
        subscription_margin_threshold=0.15,
        jev_model="jev-latest",
        source_path=Path("/tmp/cfg"),
    )
    entries = (
        [_entry("kimi-k3", "test", "success") for _ in range(5)]
        + [_entry("kimi-k3", "test", "failed") for _ in range(30)]
    )
    suggestions = axis_suggest.suggest_axis_updates(catalog=cat, entries=entries)
    assert suggestions[0].suggested_axes["test_writing"] == 0.0
    assert suggestions[0].suggested_axes["factual_knowledge"] == 0.0


def test_yaml_render_roundtrip():
    """YAML output is parseable and contains the suggestion data."""
    entries = [_entry("minlm-M3", "code_change", "success") for _ in range(45)]
    cat = _catalog()
    suggestions = axis_suggest.suggest_axis_updates(catalog=cat, entries=entries)
    text = axis_suggest.render_suggestions_yaml(suggestions)
    assert "minlm-M3" in text
    assert "code_change" in text
    assert "code_generation: 0.75" in text
    assert "delta: +0.05" in text
    assert "operator review required" in text


def test_json_render_is_valid():
    """JSON output is valid JSON with the suggestion dict."""
    import json
    entries = [_entry("minlm-M3", "code_change", "success") for _ in range(45)]
    cat = _catalog()
    suggestions = axis_suggest.suggest_axis_updates(catalog=cat, entries=entries)
    text = axis_suggest.render_suggestions_json(suggestions)
    payload = json.loads(text)
    assert "suggestions" in payload
    assert len(payload["suggestions"]) == 1
    s = payload["suggestions"][0]
    assert s["slug"] == "minlm-M3"
    assert s["delta"] == 0.05
    assert s["suggested_axes"]["code_generation"] == 0.75


def test_unknown_slug_skipped():
    """Entry for slug not in catalog is dropped (no suggestion)."""
    entries = [_entry("ghost-model", "code_change", "success") for _ in range(45)]
    cat = _catalog()
    suggestions = axis_suggest.suggest_axis_updates(catalog=cat, entries=entries)
    assert suggestions == []


def test_filter_by_slug():
    """only_slug restricts suggestions to one model."""
    cat = _catalog()
    entries = (
        [_entry("minlm-M3", "code_change", "success") for _ in range(45)]
        + [_entry("kimi-k3", "test", "failed") for _ in range(35)]
    )
    suggestions_only_alpha = axis_suggest.suggest_axis_updates(
        catalog=cat, entries=entries, only_slug="minlm-M3",
    )
    assert len(suggestions_only_alpha) == 1
    assert suggestions_only_alpha[0].slug == "minlm-M3"
    suggestions_only_beta = axis_suggest.suggest_axis_updates(
        catalog=cat, entries=entries, only_slug="kimi-k3",
    )
    assert len(suggestions_only_beta) == 1
    assert suggestions_only_beta[0].slug == "kimi-k3"
