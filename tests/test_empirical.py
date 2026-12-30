"""Tests for empirical feedback loop (v0.4.0 — add-empirical-feedback,
v0.6.0 — add-empirical-decay)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from openspec_model_router import audit, empirical, router
from openspec_model_router.config import Config, ModelDef
from openspec_model_router.empirical import (
    EmpiricalCell,
    EmpiricalState,
    _parse_iso,
    decay_weight,
    load_empirical_state,
    wilson_lower_bound,
)


def _catalog() -> Config:
    return Config(
        models=(
            ModelDef("o", "alpha", "paid", 0.01, 0.01, ("code_change",), True, tier=2),
            ModelDef("o", "beta", "paid", 0.005, 0.005, ("code_change",), True, tier=2),
        ),
        default_model="alpha",
        task_type_labels=("code_change", "test", "doc"),
        difficulty_levels=("easy", "medium", "hard"),
        subscription_margin_threshold=0.15,
        jev_model="jev-latest",
        source_path=Path("/tmp/cfg"),
        min_empirical_sample=10,  # smaller for tests
        min_acceptable_quality=0.6,
    )


def _write_entries(log_dir, change_id, entries):
    p = log_dir / f"{change_id}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")


def _entry(slug, tier, task_type, outcome, decision_id="d"):
    return {
        "change_id": "cx",
        "task_id": "t",
        "decision_id": decision_id,
        "model": slug,
        "provider": "o",
        "cost_class": "paid",
        "estimated_cost_usd": 0.0,
        "jev_difficulty": "0.1",
        "jev_task_type": task_type,
        "jev_confidence": 1.0,
        "jev_margin": 0.5,
        "alternatives": [],
        "policy_version": "1",
        "ts": "2026-09-26T05:00:00Z",
        "jev_required_tier": tier,
        "outcome": {"outcome": outcome, "ts": "2026-09-26T05:01:00Z"},
    }


# --- Wilson lower bound math ---


def test_wilson_lower_bound_extremes():
    assert wilson_lower_bound(0, 0) == 0.0
    assert wilson_lower_bound(100, 0) > 0.9   # very high
    assert wilson_lower_bound(0, 100) < 0.05  # very low


def test_wilson_lower_bound_formula_known_values():
    # 30 successes / 30 failures (n=60): Wilson lower at z=1.65 ≈ 0.42
    val = wilson_lower_bound(30, 30)
    assert 0.35 < val < 0.50


def test_wilson_lower_bound_one_sided_95():
    # 28 successes / 2 failures (n=30): high
    val = wilson_lower_bound(28, 2)
    assert val > 0.75
    # 5 successes / 25 failures (n=30): low
    val = wilson_lower_bound(5, 25)
    assert val < 0.20


# --- load_empirical_state ---


def test_load_groups_by_slug_tier_task_type(tmp_path):
    log_dir = tmp_path / "logs"
    entries = [
        _entry("alpha", 2, "code_change", "success"),
        _entry("alpha", 2, "code_change", "success"),
        _entry("alpha", 2, "test", "success"),
        _entry("beta", 2, "code_change", "failed"),
    ]
    _write_entries(log_dir, "cx", entries)

    state = load_empirical_state(change_id="cx", log_dir=log_dir)
    assert len(state.cells) == 3
    by_key = {(c.slug, c.required_tier, c.task_type): c for c in state.cells}
    assert by_key[("alpha", 2, "code_change")].successes == 2
    assert by_key[("alpha", 2, "test")].successes == 1
    assert by_key[("beta", 2, "code_change")].failures == 1


def test_load_counts_partials_as_half_weighted(tmp_path):
    log_dir = tmp_path / "logs"
    entries = [_entry("alpha", 2, "code_change", "success-after-retry") for _ in range(4)]
    _write_entries(log_dir, "cx", entries)

    state = load_empirical_state(change_id="cx", log_dir=log_dir)
    cell = state.cells[0]
    assert cell.successes == 0
    assert cell.partials == 4
    assert cell.weighted_successes == 2.0


def test_load_skips_entries_without_required_tier(tmp_path):
    log_dir = tmp_path / "logs"
    e = _entry("alpha", 2, "code_change", "success")
    del e["jev_required_tier"]  # simulate pre-v0.2.0
    _write_entries(log_dir, "cx", [e, _entry("alpha", 2, "code_change", "success")])
    state = load_empirical_state(change_id="cx", log_dir=log_dir)
    assert state.skipped_no_required_tier == 1
    assert len(state.cells) == 1


def test_load_skips_entries_without_outcome(tmp_path):
    log_dir = tmp_path / "logs"
    e = _entry("alpha", 2, "code_change", "success")
    del e["outcome"]  # simulate entry without outcome
    _write_entries(log_dir, "cx", [e, _entry("alpha", 2, "code_change", "success")])
    state = load_empirical_state(change_id="cx", log_dir=log_dir)
    assert state.skipped_no_outcome == 1
    assert state.cells[0].successes == 1


def test_load_handles_missing_log_dir():
    state = load_empirical_state(change_id="missing")
    assert state.cells == ()


def test_load_count_one_full_bundle(tmp_path):
    """N=10: 3 success / 2 partial / 5 failure for alpha. weighted=4.0 -> Wilson lower near 0.20."""
    log_dir = tmp_path / "logs"
    entries = (
        [_entry("alpha", 2, "code_change", "success")] * 3
        + [_entry("alpha", 2, "code_change", "success-after-retry")] * 2
        + [_entry("alpha", 2, "code_change", "failed")] * 5
    )
    _write_entries(log_dir, "cx", entries)
    state = load_empirical_state(change_id="cx", log_dir=log_dir)
    assert state.cells[0].n == 10
    cell = state.cells[0]
    # wilson_lower uses round(weighted_success)=4 vs round(n-weighted)=6
    assert 0.15 < cell.wilson_lower < 0.40


# --- EmpiricalState.penalty_for ---


def _state(cells, **kwargs):
    return EmpiricalState(cells=tuple(cells), **kwargs)


def test_penalty_for_insufficient_data():
    cell = EmpiricalCell(slug="alpha", required_tier=2, task_type="code_change",
                          successes=5, partials=0, failures=5,
                          weighted_successes=5.0, weighted_attempts=10, n=10,
                          weighted_count=10.0)
    state = _state([cell])
    p, n, w = state.penalty_for("alpha", 2, "code_change", min_sample=30, min_quality=0.6)
    assert p == 0  # n=10 < 30
    assert n == 10
    assert w > 0


def test_penalty_for_below_wilson_floor():
    cell = EmpiricalCell(slug="alpha", required_tier=2, task_type="code_change",
                          successes=15, partials=0, failures=15,
                          weighted_successes=15.0, weighted_attempts=30, n=30,
                          weighted_count=30.0)
    state = _state([cell])
    p, n, w = state.penalty_for("alpha", 2, "code_change", min_sample=30, min_quality=0.6)
    assert p == 1
    assert n == 30
    assert w < 0.6


def test_penalty_for_above_wilson_floor_no_penalty():
    cell = EmpiricalCell(slug="alpha", required_tier=2, task_type="code_change",
                          successes=28, partials=0, failures=2,
                          weighted_successes=28.0, weighted_attempts=30, n=30,
                          weighted_count=30.0)
    state = _state([cell])
    p, n, w = state.penalty_for("alpha", 2, "code_change", min_sample=30, min_quality=0.6)
    assert p == 0
    assert n == 30
    assert w > 0.6


def test_penalty_for_no_cell_match_zero():
    state = _state([])
    p, n, w = state.penalty_for("alpha", 2, "code_change", min_sample=30, min_quality=0.6)
    assert p == 0
    assert n == 0
    assert w == 0.0


def test_penalty_for_wrong_tier_no_penalty():
    cell = EmpiricalCell(slug="alpha", required_tier=1, task_type="code_change",
                          successes=28, partials=0, failures=2,
                          weighted_successes=28.0, weighted_attempts=30, n=30,
                          weighted_count=30.0)
    state = _state([cell])
    p, _, _ = state.penalty_for("alpha", 2, "code_change", min_sample=30, min_quality=0.6)
    assert p == 0  # cell is for tier=1, query is for tier=2


# --- rank_models integration ---


def test_rank_models_empirical_state_applies_penalty():
    from openspec_model_router.policy import rank_models
    cell = EmpiricalCell(slug="alpha", required_tier=2, task_type="code_change",
                          successes=15, partials=0, failures=15,
                          weighted_successes=15.0, weighted_attempts=30, n=30,
                          weighted_count=30.0)
    state = _state([cell])
    result = rank_models(
        jev_difficulty=0.0, jev_task_type="code_change",
        jev_confidence=1.0, jev_margin=0.5,
        catalog=_catalog(),
        required_tier=2, empirical_state=state,
    )
    # alpha has empirical_penalty=1; beta has no data -> penalty=0
    alpha = next(r for r in [result.top, *result.alternatives] if r.model.slug == "alpha")
    beta = next(r for r in [result.top, *result.alternatives] if r.model.slug == "beta")
    assert alpha.empirical_penalty == 1
    assert alpha.empirical_sample_size == 30
    assert alpha.empirical_wilson_lower < 0.6
    assert beta.empirical_penalty == 0
    assert beta.empirical_sample_size == 0


def test_rank_models_no_empirical_state_unchanged():
    from openspec_model_router.policy import rank_models
    result = rank_models(
        jev_difficulty=0.0, jev_task_type="code_change",
        jev_confidence=1.0, jev_margin=0.5,
        catalog=_catalog(), required_tier=2,
        # No empirical_state kwarg -> defaults to None
    )
    for r in [result.top, *result.alternatives]:
        assert r.empirical_penalty == 0
        assert r.empirical_sample_size == 0


def test_rank_models_empirical_penalty_stacks_with_axes():
    from openspec_model_router.policy import rank_models
    cell = EmpiricalCell(slug="alpha", required_tier=2, task_type="code_change",
                          successes=10, partials=0, failures=20,
                          weighted_successes=10.0, weighted_attempts=30, n=30,
                          weighted_count=30.0)
    state = _state([cell])
    # alpha has axes that DON'T match code_generation AND bad empirical history
    # beta has no axes declared (opts out of axes) but no bad history
    alpha = ModelDef("o", "alpha", "paid", 0.01, 0.01, ("code_change",), True, tier=2,
                     capability_axes=(("long_context", 0.9), ("factual_knowledge", 0.9)))
    beta = ModelDef("o", "beta", "paid", 0.005, 0.005, ("code_change",), True, tier=2,
                    capability_axes=())
    cat = Config(
        models=(alpha, beta), default_model="alpha",
        task_type_labels=("code_change",), difficulty_levels=("easy", "medium", "hard"),
        subscription_margin_threshold=0.15, jev_model="jev-latest", source_path=Path("/tmp/cfg"),
        min_empirical_sample=10, min_acceptable_quality=0.6,
        axis_match_threshold=0.45,
    )
    result = rank_models(
        jev_difficulty=0.0, jev_task_type="code_change",
        jev_confidence=1.0, jev_margin=0.5,
        catalog=cat, required_tier=2, empirical_state=state,
        axes_weight={"code_generation": 1.0},
    )
    a = next(r for r in [result.top, *result.alternatives] if r.model.slug == "alpha")
    # alpha declared axes for long_context + factual_knowledge but task wants
    # code_generation -> axes_match_score defaults code_generation to 0.5
    # but other 2 are 0.9 each. With normalize: code=0.0 weight (axes get
    # 0 for declared), so score goes through 0.9*0 + 0.9*0 over total weight.
    # Simpler: just verify beta wins (since beta has no axes penalty and
    # no empirical penalty vs alpha's empirical_penalty=1).
    assert result.top.model.slug == "beta"
    assert a.empirical_penalty == 1
    assert a.rank_after_penalty >= 1  # got at least the empirical penalty


# --- config validation ---


def test_min_empirical_sample_default_30(tmp_path):
    import yaml
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "default_model": "a",
        "models": [{"provider": "o", "slug": "a", "capability_tags": ["x"]}],
    }))
    cfg = Config.__class__  # not used; use load_config instead
    from openspec_model_router.config import load_config
    cfg = load_config(cfg_path)
    assert cfg.min_empirical_sample == 30
    assert cfg.min_acceptable_quality == 0.6


def test_min_empirical_sample_invalid_rejected(tmp_path):
    import yaml
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "min_empirical_sample": 0,
        "default_model": "a",
        "models": [{"provider": "o", "slug": "a", "capability_tags": ["x"]}],
    }))
    from openspec_model_router.config import load_config, ConfigError
    with pytest.raises(ConfigError, match="min_empirical_sample"):
        load_config(cfg_path)


def test_min_acceptable_quality_invalid_rejected(tmp_path):
    import yaml
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "min_acceptable_quality": 1.5,
        "default_model": "a",
        "models": [{"provider": "o", "slug": "a", "capability_tags": ["x"]}],
    }))
    from openspec_model_router.config import load_config, ConfigError
    with pytest.raises(ConfigError, match="min_acceptable_quality"):
        load_config(cfg_path)


# --- audit tool surfaces empirical ---


def test_audit_breakdown_includes_empirical_fields(tmp_path):
    log_dir = tmp_path / "logs"
    entries = (
        [_entry("alpha", 2, "code_change", "success")] * 28
        + [_entry("alpha", 2, "code_change", "failed")] * 2
    )
    main_entry = entries[0]
    _write_entries(log_dir, "cx", entries)

    result = audit.explain(change_id="cx", decision_id=main_entry["decision_id"],
                           catalog=_catalog(), log_dir=log_dir)
    for b in result.breakdown:
        assert hasattr(b, "empirical_penalty")
        assert hasattr(b, "empirical_sample_size")
        assert hasattr(b, "empirical_wilson_lower")


def test_audit_notes_mention_legacy_skipped(tmp_path):
    log_dir = tmp_path / "logs"
    legacy = _entry("alpha", 2, "code_change", "success", decision_id="legacy")
    del legacy["jev_required_tier"]
    real = _entry("alpha", 2, "code_change", "success", decision_id="real")
    _write_entries(log_dir, "cx", [legacy, real])

    result = audit.explain(change_id="cx", decision_id="real",
                           catalog=_catalog(), log_dir=log_dir)
    assert any("legacy" in n.lower() for n in result.notes), result.notes


# --- v0.6.0 — add-empirical-decay ---


def test_decay_weight_none_returns_one():
    assert decay_weight(45.0, None) == 1.0


def test_decay_weight_fresh_is_one():
    assert decay_weight(0.0, 30.0) == 1.0


def test_decay_weight_one_half_life_is_half():
    assert decay_weight(30.0, 30.0) == 0.5


def test_decay_weight_two_half_lives_is_quarter():
    assert abs(decay_weight(60.0, 30.0) - 0.25) < 1e-9


def test_decay_weight_zero_half_life_returns_one():
    # Defensive — operator typo. Treat <=0 as disabled.
    assert decay_weight(100.0, 0) == 1.0


def test_parse_iso_z_suffix():
    from datetime import datetime, timezone
    dt = _parse_iso("2026-09-26T12:00:00Z")
    assert dt is not None
    assert dt.tzinfo == timezone.utc


def test_parse_iso_offset_suffix():
    from datetime import timezone, timedelta
    dt = _parse_iso("2026-09-26T12:00:00+02:00")
    assert dt is not None
    assert dt.utcoffset() == timedelta(hours=2)


def test_parse_iso_garbage_returns_none():
    assert _parse_iso("not a timestamp") is None
    assert _parse_iso("") is None


def test_load_state_with_half_life_drops_old_weight(tmp_path):
    """30 outcomes all 60 days old + 30-day half-life -> weighted_count ~= 7.5 (30 * 0.25)."""
    from datetime import datetime, timezone, timedelta
    log_dir = tmp_path / "logs"
    ref = datetime(2026, 9, 26, 12, 0, 0, tzinfo=timezone.utc)
    old_ts = (ref - timedelta(days=60)).strftime("%Y-%m-%dT%H:%M:%SZ")
    fresh_ts = (ref - timedelta(days=0)).strftime("%Y-%m-%dT%H:%M:%SZ")
    entries = []
    for i in range(30):
        e = _entry("alpha", 2, "code_change", "success", decision_id=f"old-{i}")
        e["ts"] = old_ts
        entries.append(e)
    for i in range(30):
        e = _entry("alpha", 2, "code_change", "success", decision_id=f"fresh-{i}")
        e["ts"] = fresh_ts
        entries.append(e)
    _write_entries(log_dir, "cx", entries)
    state = load_empirical_state(
        change_id="cx", log_dir=log_dir,
        decay_half_life_days=30.0,
        reference_time=ref,
    )
    cell = state.cells[0]
    # 30 fresh @ 1.0 + 30 old @ 0.25 = 30 + 7.5 = 37.5
    assert abs(cell.weighted_count - 37.5) < 0.5, cell.weighted_count
    # Raw sample is 60 (all entries count), max_age ~ 60 days
    assert cell.n == 60
    assert cell.max_age_days > 59.0


def test_load_state_insufficient_weighted_count(tmp_path):
    """100 raw entries all 90 days old with 30-day half-life -> weighted_count = 100 * 0.125 = 12.5 < 30."""
    from datetime import datetime, timezone, timedelta
    log_dir = tmp_path / "logs"
    ref = datetime(2026, 9, 26, 12, 0, 0, tzinfo=timezone.utc)
    old_ts = (ref - timedelta(days=90)).strftime("%Y-%m-%dT%H:%M:%SZ")
    entries = []
    for i in range(100):
        e = _entry("alpha", 2, "code_change", "failed", decision_id=f"old-{i}")
        e["ts"] = old_ts
        entries.append(e)
    _write_entries(log_dir, "cx", entries)
    state = load_empirical_state(
        change_id="cx", log_dir=log_dir,
        decay_half_life_days=30.0,
        reference_time=ref,
    )
    cell = state.cells[0]
    # 100 entries x 0.125 = 12.5
    assert abs(cell.weighted_count - 12.5) < 0.5, cell.weighted_count
    p, _, _ = state.penalty_for(
        "alpha", 2, "code_change", min_sample=30, min_quality=0.6,
    )
    # weighted_count < min_sample => NO penalty (insufficient data)
    assert p == 0


def test_load_state_v040_backwards_compat(tmp_path):
    """half_life_days=None -> all weights are 1.0, behavior identical to v0.4.0."""
    log_dir = tmp_path / "logs"
    entries = (
        [_entry("alpha", 2, "code_change", "success")] * 28
        + [_entry("alpha", 2, "code_change", "failed")] * 2
    )
    _write_entries(log_dir, "cx", entries)
    no_decay = load_empirical_state(
        change_id="cx", log_dir=log_dir, decay_half_life_days=None,
    )
    legacy = load_empirical_state(change_id="cx", log_dir=log_dir)
    # Same totals regardless of decay setting.
    assert no_decay.cells[0].weighted_count == legacy.cells[0].weighted_count
    assert no_decay.cells[0].weighted_successes == legacy.cells[0].weighted_successes
    assert no_decay.cells[0].wilson_lower == legacy.cells[0].wilson_lower


def test_audit_breakdown_includes_v060_fields(tmp_path):
    log_dir = tmp_path / "logs"
    entries = (
        [_entry("alpha", 2, "code_change", "success")] * 28
        + [_entry("alpha", 2, "code_change", "failed")] * 2
    )
    main_entry = entries[0]
    _write_entries(log_dir, "cx", entries)
    result = audit.explain(change_id="cx", decision_id=main_entry["decision_id"],
                           catalog=_catalog(), log_dir=log_dir)
    for b in result.breakdown:
        assert hasattr(b, "empirical_weighted_count")
        assert hasattr(b, "empirical_max_age_days")
        assert isinstance(b.empirical_weighted_count, float)
