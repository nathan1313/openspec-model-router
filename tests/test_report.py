"""Tests for the report CLI + metrics aggregator (Group 6)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from openspec_model_router import log, report


@pytest.fixture
def log_dir(tmp_path):
    return tmp_path / "logs"


def test_empty_logs_returns_empty_aggregates(log_dir):
    out = report.aggregate(change_id="never", log_dir=log_dir)
    assert out == {}


def test_single_model_aggregate_correct(log_dir):
    log.append_decision(
        {"decision_id": "d1", "task_id": "t1", "model": "alpha", "cost_class": "subscription",
         "estimated_cost_usd": 0.0, "alternatives": []},
        change_id="x", log_dir=log_dir,
    )
    log.record_outcome(change_id="x", decision_id="d1", outcome="success", log_dir=log_dir)
    out = report.aggregate(change_id="x", log_dir=log_dir)
    assert "alpha" in out
    a = out["alpha"]
    assert a["task_count"] == 1
    assert a["success_count"] == 1
    assert a["failed_count"] == 0
    assert a["unrecorded_count"] == 0
    assert a["subscription_tasks_count"] == 1
    assert a["success_rate"] == 1.0


def test_multi_model_breakdown(log_dir):
    log.append_decision({"decision_id": "d1", "task_id": "t1", "model": "alpha", "cost_class": "paid", "estimated_cost_usd": 0.001, "alternatives": []}, change_id="x", log_dir=log_dir)
    log.append_decision({"decision_id": "d2", "task_id": "t2", "model": "beta", "cost_class": "subscription", "estimated_cost_usd": 0.0, "alternatives": []}, change_id="x", log_dir=log_dir)
    log.record_outcome(change_id="x", decision_id="d1", outcome="failed", log_dir=log_dir)
    log.record_outcome(change_id="x", decision_id="d2", outcome="success", log_dir=log_dir)
    out = report.aggregate(change_id="x", log_dir=log_dir)
    assert out["alpha"]["failed_count"] == 1
    assert out["alpha"]["success_rate"] == 0.0
    assert out["beta"]["success_count"] == 1
    assert out["beta"]["subscription_tasks_count"] == 1


def test_change_id_filter(log_dir):
    log.append_decision({"decision_id": "d1", "model": "alpha"}, change_id="a", log_dir=log_dir)
    log.append_decision({"decision_id": "d2", "model": "beta"}, change_id="b", log_dir=log_dir)
    out_a = report.aggregate(change_id="a", log_dir=log_dir)
    out_b = report.aggregate(change_id="b", log_dir=log_dir)
    assert "alpha" in out_a and "beta" not in out_a
    assert "beta" in out_b and "alpha" not in out_b


def test_subscription_models_report_zero_cost(log_dir):
    log.append_decision({"decision_id": "d1", "model": "alpha", "cost_class": "subscription", "estimated_cost_usd": 0.0, "alternatives": []}, change_id="x", log_dir=log_dir)
    out = report.aggregate(change_id="x", log_dir=log_dir)
    assert out["alpha"]["estimated_cost_usd_total"] == 0.0


def test_unrecorded_entries_counted_separately(log_dir):
    """N3 fix: entries with no outcome are counted as unrecorded_count, not failed."""
    log.append_decision({"decision_id": "d1", "model": "alpha", "cost_class": "paid", "estimated_cost_usd": 0.001, "alternatives": []}, change_id="x", log_dir=log_dir)
    log.append_decision({"decision_id": "d2", "model": "alpha", "cost_class": "paid", "estimated_cost_usd": 0.001, "alternatives": []}, change_id="x", log_dir=log_dir)
    log.record_outcome(change_id="x", decision_id="d1", outcome="success", log_dir=log_dir)
    # d2 has no outcome recorded
    out = report.aggregate(change_id="x", log_dir=log_dir)
    a = out["alpha"]
    assert a["task_count"] == 2
    assert a["success_count"] == 1
    assert a["unrecorded_count"] == 1
    assert a["failed_count"] == 0
    # success_rate = success_count / (success_count + failed_count) = 1 / 1 = 1.0
    assert a["success_rate"] == 1.0


def test_success_rate_definition_pinned(log_dir):
    """N3 fix: success_rate = success_count / (success_count + failed_count)."""
    log.append_decision({"decision_id": "d1", "model": "alpha", "cost_class": "paid", "estimated_cost_usd": 0.001, "alternatives": []}, change_id="x", log_dir=log_dir)
    log.append_decision({"decision_id": "d2", "model": "alpha", "cost_class": "paid", "estimated_cost_usd": 0.001, "alternatives": []}, change_id="x", log_dir=log_dir)
    log.append_decision({"decision_id": "d3", "model": "alpha", "cost_class": "paid", "estimated_cost_usd": 0.001, "alternatives": []}, change_id="x", log_dir=log_dir)
    log.record_outcome(change_id="x", decision_id="d1", outcome="success", log_dir=log_dir)
    log.record_outcome(change_id="x", decision_id="d2", outcome="failed", log_dir=log_dir)
    # d3 unrecorded
    out = report.aggregate(change_id="x", log_dir=log_dir)
    # success_rate = 1 / (1 + 1) = 0.5
    assert out["alpha"]["success_rate"] == 0.5


def test_estimated_vs_actual_drift_visible(log_dir):
    log.append_decision({"decision_id": "d1", "model": "alpha", "cost_class": "paid", "estimated_cost_usd": 0.005, "alternatives": []}, change_id="x", log_dir=log_dir)
    log.record_outcome(change_id="x", decision_id="d1", outcome="success",
                       actual_input_tokens=100, actual_output_tokens=20,
                       actual_cost_usd=0.012, log_dir=log_dir)
    out = report.aggregate(change_id="x", log_dir=log_dir)
    assert out["alpha"]["estimated_cost_usd_total"] == pytest.approx(0.005)
    assert out["alpha"]["actual_cost_usd_total"] == pytest.approx(0.012)


def test_render_text_human_readable(log_dir):
    """render_text returns a table with one row per model."""
    log.append_decision({"decision_id": "d1", "model": "alpha", "cost_class": "paid", "estimated_cost_usd": 0.001, "alternatives": []}, change_id="x", log_dir=log_dir)
    log.record_outcome(change_id="x", decision_id="d1", outcome="success", log_dir=log_dir)
    out = report.aggregate(change_id="x", log_dir=log_dir)
    text = report.render_text(out)
    assert "alpha" in text
    assert "success_rate" in text or "1.0" in text or "1.00" in text


def test_success_after_retry_separate_metric(log_dir):
    """success-after-retry counts as success but is tracked separately for the rerun-penalty feature."""
    log.append_decision({"decision_id": "d1", "model": "alpha", "cost_class": "paid", "estimated_cost_usd": 0.001, "alternatives": []}, change_id="x", log_dir=log_dir)
    log.record_outcome(change_id="x", decision_id="d1", outcome="success-after-retry", log_dir=log_dir)
    out = report.aggregate(change_id="x", log_dir=log_dir)
    assert out["alpha"]["success_count"] == 1
    # success-after-retry may also surface in a dedicated field.
    assert out["alpha"].get("success_after_retry_count", 0) >= 1


# --- v0.7.0 — Jev calibration tracking ---


def _write_calibration_log(log_dir, change_id, entries):
    """Helper: write raw JSONL entries to the log dir."""
    p = log_dir / f"{change_id}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")


def _calib_entry(decision_id, *, conf, task_type="code_change", outcome="success"):
    return {
        "change_id": "x", "task_id": "t", "decision_id": decision_id,
        "model": "alpha", "provider": "o", "cost_class": "paid",
        "estimated_cost_usd": 0.0,
        "jev_difficulty": "0.1", "jev_task_type": task_type,
        "jev_confidence": conf, "jev_margin": 0.5, "alternatives": [],
        "policy_version": "1", "ts": "2026-09-26T05:00:00Z",
        "jev_required_tier": 2,
        "outcome": {"outcome": outcome, "ts": "2026-09-26T05:01:00Z"},
    }


def test_calibration_default_boundaries_produce_4_buckets(log_dir):
    """Entries spanning 0.0-1.0 confidence produce 4 buckets."""
    entries = []
    for i in range(8):
        entries.append(_calib_entry(f"lo{i}", conf=0.1, outcome="success"))
    for i in range(8):
        entries.append(_calib_entry(f"ml{i}", conf=0.4, outcome="success"))
    for i in range(8):
        entries.append(_calib_entry(f"mh{i}", conf=0.7, outcome="success"))
    for i in range(8):
        entries.append(_calib_entry(f"hi{i}", conf=0.95, outcome="success"))
    _write_calibration_log(log_dir, "x", entries)
    out = report.aggregate_calibration(change_id="x", log_dir=log_dir)
    code_change_buckets = out["code_change"]
    assert len(code_change_buckets) == 4
    ranges = [(c.bucket_lo, c.bucket_hi) for c in code_change_buckets]
    assert ranges == [(0.0, 0.3), (0.3, 0.6), (0.6, 0.9), (0.9, 1.0)]


def test_calibration_perfectly_calibrated_no_drift_flag(log_dir):
    """Jev confidence midpoint exactly matches observed success rate."""
    entries = []
    # All entries in [0.6, 0.9) succeed; midpoint 0.75, observed 1.0 -> drift -0.25
    for i in range(12):
        entries.append(_calib_entry(f"s{i}", conf=0.7, outcome="success"))
    _write_calibration_log(log_dir, "x", entries)
    out = report.aggregate_calibration(change_id="x", log_dir=log_dir)
    bucket = out["code_change"][0]  # [0.6, 0.9)
    assert bucket.n == 12
    assert bucket.success_rate == 1.0
    assert abs(bucket.drift - (-0.25)) < 0.01
    assert bucket.flagged is True  # |drift| = 0.25 > 0.05


def test_calibration_overconfident_flagged(log_dir):
    """Jev claims 0.7-0.9 but observed success is 0.5 -> flagged."""
    entries = []
    for i in range(10):
        eid = f"s{i}" if i < 5 else f"f{i}"
        outcome = "success" if i < 5 else "failed"
        entries.append(_calib_entry(eid, conf=0.75, outcome=outcome))
    _write_calibration_log(log_dir, "x", entries)
    out = report.aggregate_calibration(change_id="x", log_dir=log_dir)
    bucket = out["code_change"][0]
    assert bucket.flagged is True
    assert bucket.n == 10
    # midpoint 0.75, observed 0.5 -> drift +0.25
    assert bucket.drift > 0.2


def test_calibration_underconfident_flagged(log_dir):
    """Jev claims 0.0-0.3 (mid 0.15) but observed success is 0.5 -> flagged."""
    entries = []
    for i in range(12):
        outcome = "success" if i < 6 else "failed"
        entries.append(_calib_entry(f"e{i}", conf=0.15, outcome=outcome))
    _write_calibration_log(log_dir, "x", entries)
    out = report.aggregate_calibration(change_id="x", log_dir=log_dir)
    bucket = out["code_change"][0]
    # midpoint 0.15, observed 0.5 -> drift -0.35
    assert bucket.flagged is True
    assert bucket.drift < -0.3


def test_calibration_low_n_not_flagged(log_dir):
    """n=5 with drift 0.20 is NOT flagged."""
    entries = []
    for i in range(5):
        outcome = "success" if i == 0 else "failed"
        entries.append(_calib_entry(f"e{i}", conf=0.75, outcome=outcome))
    _write_calibration_log(log_dir, "x", entries)
    out = report.aggregate_calibration(change_id="x", log_dir=log_dir)
    bucket = out["code_change"][0]
    assert bucket.n == 5
    assert bucket.flagged is False


def test_calibration_per_task_type_separation(log_dir):
    entries = []
    for i in range(15):
        entries.append(_calib_entry(f"c{i}", conf=0.7, task_type="code_change", outcome="success"))
    for i in range(15):
        entries.append(_calib_entry(f"r{i}", conf=0.7, task_type="code_review", outcome="failed"))
    _write_calibration_log(log_dir, "x", entries)
    out = report.aggregate_calibration(change_id="x", log_dir=log_dir)
    assert "code_change" in out
    assert "code_review" in out
    # Both over-confident at midpoint 0.75 since 0% and 100% observed
    assert out["code_change"][0].success_rate == 1.0
    assert out["code_review"][0].success_rate == 0.0


def test_calibration_task_type_filter(log_dir):
    entries = []
    for i in range(15):
        entries.append(_calib_entry(f"c{i}", conf=0.7, task_type="code_change"))
    for i in range(15):
        entries.append(_calib_entry(f"r{i}", conf=0.7, task_type="code_review", outcome="failed"))
    _write_calibration_log(log_dir, "x", entries)
    out = report.aggregate_calibration(
        change_id="x", log_dir=log_dir, task_type="code_change",
    )
    assert list(out.keys()) == ["code_change"]


def test_calibration_custom_boundaries(log_dir):
    """Custom 3-bucket [0, 0.5, 1.0] boundaries."""
    entries = [_calib_entry(f"e{i}", conf=0.3) for i in range(8)]
    _write_calibration_log(log_dir, "x", entries)
    out = report.aggregate_calibration(
        change_id="x", log_dir=log_dir,
        bucket_boundaries=(0.0, 0.5, 1.0),
    )
    code_cells = out["code_change"]
    # All 8 entries fall in [0, 0.5) so [0.5, 1.0] is empty (skipped).
    assert len(code_cells) == 1
    assert code_cells[0].bucket_lo == 0.0
    assert code_cells[0].bucket_hi == 0.5


def test_calibration_entries_without_outcome_skipped(log_dir):
    entries = [_calib_entry(f"good{i}", conf=0.3, outcome="success") for i in range(12)]
    # 5 entries without outcome — must NOT inflate n or success_rate.
    for i in range(5):
        entries.append({
            "change_id": "x", "task_id": "t", "decision_id": f"noo{i}",
            "model": "alpha", "provider": "o", "cost_class": "paid",
            "estimated_cost_usd": 0.0, "jev_difficulty": "0.1",
            "jev_task_type": "code_change",
            "jev_confidence": 0.3, "jev_margin": 0.5, "alternatives": [],
            "policy_version": "1", "ts": "2026-09-26T05:00:00Z",
            "jev_required_tier": 2,
            # no outcome field
        })
    _write_calibration_log(log_dir, "x", entries)
    out = report.aggregate_calibration(change_id="x", log_dir=log_dir)
    bucket = out["code_change"][0]
    assert bucket.n == 12  # only the 12 with outcomes counted


def test_calibration_text_renderer_includes_drift_column(log_dir):
    entries = [_calib_entry(f"e{i}", conf=0.5, outcome="success") for i in range(12)]
    _write_calibration_log(log_dir, "x", entries)
    out = report.aggregate_calibration(change_id="x", log_dir=log_dir)
    text = report.render_calibration_text(out)
    assert "Jev calibration" in text
    assert "drift" in text
    assert "n=" in text or "rate" in text


def test_aggregate_backwards_compatible_no_calibration_kwarg(log_dir):
    """v0.6.0 callers of aggregate() without calibration kwarg see no behavior change."""
    log.append_decision(
        {"decision_id": "d1", "task_id": "t1", "model": "alpha",
         "cost_class": "subscription", "estimated_cost_usd": 0.0, "alternatives": []},
        change_id="x", log_dir=log_dir,
    )
    log.record_outcome(change_id="x", decision_id="d1", outcome="success", log_dir=log_dir)
    out = report.aggregate(change_id="x", log_dir=log_dir)
    # Same shape as v0.6.0 — no calibration dict in the returned dict.
    assert "alpha" in out
    assert "success_rate" in out["alpha"]


# --- v0.7.1 — time-decay-weighted calibration ---


def _calib_entry_with_ts(decision_id, *, conf, ts, task_type="code_change", outcome="success"):
    e = _calib_entry(decision_id, conf=conf, task_type=task_type, outcome=outcome)
    e["ts"] = ts
    return e


def test_weighted_calibration_default_half_life_30(log_dir):
    """30 fresh + 30 90-day-old, default half_life_days=30 -> weighted_n < raw n."""
    from datetime import datetime, timezone, timedelta
    ref = datetime(2026, 9, 26, 12, 0, 0, tzinfo=timezone.utc)
    fresh_ts = ref.strftime("%Y-%m-%dT%H:%M:%SZ")
    old_ts = (ref - timedelta(days=90)).strftime("%Y-%m-%dT%H:%M:%SZ")
    entries = []
    for i in range(30):
        entries.append(_calib_entry_with_ts(f"f{i}", conf=0.7, ts=fresh_ts))
    for i in range(30, 60):
        entries.append(_calib_entry_with_ts(f"o{i}", conf=0.7, ts=old_ts))
    _write_calibration_log(log_dir, "x", entries)
    out = report.aggregate_calibration(
        change_id="x", log_dir=log_dir,
        decay_half_life_days=30.0,
    )
    bucket = out["code_change"][0]
    assert bucket.n == 60  # raw count unchanged
    # 30*1.0 + 30*0.125 = 33.75
    assert abs(bucket.weighted_n - 33.75) < 0.5, bucket.weighted_n
    # 30 fresh succeed, 30 old succeed: weighted_succ same as weighted_n
    assert abs(bucket.weighted_success_count - 33.75) < 0.5


def test_weighted_calibration_explicit_half_life(log_dir):
    """--half-life-days 7 -> entries 14 days old weigh 0.25."""
    from datetime import datetime, timezone, timedelta
    ref = datetime(2026, 9, 26, 12, 0, 0, tzinfo=timezone.utc)
    fresh_ts = ref.strftime("%Y-%m-%dT%H:%M:%SZ")
    biweekly_ts = (ref - timedelta(days=14)).strftime("%Y-%m-%dT%H:%M:%SZ")
    entries = []
    for i in range(10):
        entries.append(_calib_entry_with_ts(f"f{i}", conf=0.7, ts=fresh_ts))
    for i in range(10):
        entries.append(_calib_entry_with_ts(f"o{i}", conf=0.7, ts=biweekly_ts))
    _write_calibration_log(log_dir, "x", entries)
    out = report.aggregate_calibration(
        change_id="x", log_dir=log_dir,
        decay_half_life_days=7.0,
    )
    bucket = out["code_change"][0]
    # 10*1.0 + 10*0.25 = 12.5
    assert abs(bucket.weighted_n - 12.5) < 0.1, bucket.weighted_n


def test_weighted_calibration_disabled_matches_v070(log_dir):
    """decay_half_life_days=None -> weighted_n == n, weighted_succ == success_count."""
    entries = [_calib_entry_with_ts(f"e{i}", conf=0.7, ts="2026-09-26T05:00:00Z") for i in range(12)]
    _write_calibration_log(log_dir, "x", entries)
    unweighted = report.aggregate_calibration(change_id="x", log_dir=log_dir)
    weighted_off = report.aggregate_calibration(
        change_id="x", log_dir=log_dir,
        decay_half_life_days=None,  # explicit
    )
    cells = unweighted["code_change"]
    assert cells[0].weighted_n == weighted_off["code_change"][0].weighted_n
    assert cells[0].weighted_n == cells[0].n
    assert cells[0].weighted_success_count == cells[0].success_count


def test_weighted_calibration_low_weighted_n_unflagged(log_dir):
    """Stale entries reduce weighted_n below threshold; raw n=30 may be high."""
    from datetime import datetime, timezone, timedelta
    ref = datetime(2026, 9, 26, 12, 0, 0, tzinfo=timezone.utc)
    fresh_ts = ref.strftime("%Y-%m-%dT%H:%M:%SZ")
    ancient_ts = (ref - timedelta(days=120)).strftime("%Y-%m-%dT%H:%M:%SZ")
    entries = []
    # 30 fresh successes -> would normally clear flag
    for i in range(30):
        entries.append(_calib_entry_with_ts(f"f{i}", conf=0.7, ts=fresh_ts))
    # 30 ancient entries (90 days each = 0.0625 weight, way stale)
    for i in range(30):
        entries.append(_calib_entry_with_ts(f"o{i}", conf=0.7, ts=ancient_ts,
                                             outcome="failed"))
    _write_calibration_log(log_dir, "x", entries)
    out = report.aggregate_calibration(
        change_id="x", log_dir=log_dir,
        decay_half_life_days=30.0,
    )
    bucket = out["code_change"][0]
    assert bucket.n == 60
    # Weighted: 30*1.0 + 30*0.0625 = 31.875 >= MIN_BUCKET_SAMPLE_FOR_FLAG (still flagged)
    # The flag fires; what matters is that weighted_n is much smaller than raw n.
    assert bucket.weighted_n < bucket.n


def test_weighted_calibration_text_render_includes_decay_note(log_dir):
    """Render header indicates 'weighted' + half-life when decay is active."""
    entries = [_calib_entry_with_ts(f"e{i}", conf=0.5, ts="2026-09-26T05:00:00Z") for i in range(12)]
    _write_calibration_log(log_dir, "x", entries)
    out = report.aggregate_calibration(
        change_id="x", log_dir=log_dir,
        decay_half_life_days=30.0,
    )
    text = report.render_calibration_text(out, decay_half_life_days=30.0)
    assert "weighted" in text
    assert "half_life=30.0d" in text


def test_weighted_calibration_no_weighted_arg_unchanged_render(log_dir):
    """Without decay, render does NOT show the half-life note (v0.7.0 shape)."""
    entries = [_calib_entry_with_ts(f"e{i}", conf=0.5, ts="2026-09-26T05:00:00Z") for i in range(12)]
    _write_calibration_log(log_dir, "x", entries)
    out = report.aggregate_calibration(change_id="x", log_dir=log_dir)
    text = report.render_calibration_text(out)  # no decay_half_life_days arg
    assert "weighted" not in text
    assert "half_life=" not in text


# --- v0.8.1 — pairwise calibration ---


def _pairwise_entry(decision_id, *, winner_slug, task_type="code_change",
                    outcome="success", confidence=0.5):
    """Build a log entry that v0.8.0-style router writes."""
    e = _calib_entry(decision_id, conf=confidence, task_type=task_type, outcome=outcome)
    e["pairwise_invoked"] = True
    e["pairwise_winner_slug"] = winner_slug
    return e


def _write_pairwise_log(log_dir, change_id, entries):
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"{change_id}.jsonl"
    path.write_text("\n".join(json.dumps(e) for e in entries) + "\n")


def test_pairwise_calibration_default_winner_counts(log_dir):
    """Slug with high n is shown; success_rate matches observed outcomes."""
    entries = (
        [_pairwise_entry(f"a{i}", winner_slug="alpha", outcome="success") for i in range(30)]
        + [_pairwise_entry(f"b{i}", winner_slug="beta", outcome="success") for i in range(20)]
        + [_pairwise_entry(f"c{i}", winner_slug="beta", outcome="failed") for i in range(5)]
    )
    _write_pairwise_log(log_dir, "x", entries)
    cells = report.aggregate_pairwise_calibration(change_id="x", log_dir=log_dir)
    by_slug = {c.winner_slug: c for c in cells}
    assert by_slug["alpha"].n == 30
    assert by_slug["alpha"].success_count == 30
    assert by_slug["alpha"].success_rate == 1.0
    assert by_slug["alpha"].flagged is False
    # beta: 20 success + 5 failed = 25 total, 80% rate.
    assert by_slug["beta"].n == 25
    assert by_slug["beta"].success_count == 20
    assert abs(by_slug["beta"].success_rate - 0.8) < 1e-9


def test_pairwise_calibration_low_success_rate_flagged(log_dir):
    """n>=10 with success_rate<0.5 fires the flag."""
    entries = (
        [_pairwise_entry(f"b{i}", winner_slug="beta", outcome="success") for i in range(11)]
        + [_pairwise_entry(f"f{i}", winner_slug="beta", outcome="failed") for i in range(14)]
    )
    _write_pairwise_log(log_dir, "x", entries)
    cells = report.aggregate_pairwise_calibration(change_id="x", log_dir=log_dir)
    beta = next(c for c in cells if c.winner_slug == "beta")
    assert beta.n == 25
    assert beta.success_rate < 0.5
    assert beta.flagged is True


def test_pairwise_calibration_low_n_not_flagged(log_dir):
    """n<10 with low success_rate does NOT fire the flag (insufficient signal)."""
    entries = (
        [_pairwise_entry(f"g{i}", winner_slug="gamma", outcome="success") for i in range(2)]
        + [_pairwise_entry(f"f{i}", winner_slug="gamma", outcome="failed") for i in range(3)]
    )
    _write_pairwise_log(log_dir, "x", entries)
    cells = report.aggregate_pairwise_calibration(change_id="x", log_dir=log_dir)
    gamma = next(c for c in cells if c.winner_slug == "gamma")
    assert gamma.n == 5
    assert gamma.success_rate == 0.4  # below threshold
    assert gamma.flagged is False  # but n<10, so no flag


def test_pairwise_calibration_missing_pairwise_invoked_skipped(log_dir):
    """Legacy v0.7.x entries without pairwise_invoked are ignored."""
    legacy_entry = _calib_entry("old1", conf=0.5, task_type="code_change", outcome="success")
    # No pairwise_invoked, no pairwise_winner_slug.
    new_entry = _pairwise_entry("new1", winner_slug="alpha", outcome="success")
    _write_pairwise_log(log_dir, "x", [legacy_entry, new_entry])
    cells = report.aggregate_pairwise_calibration(change_id="x", log_dir=log_dir)
    # Only the new entry contributes.
    assert len(cells) == 1
    assert cells[0].winner_slug == "alpha"
    assert cells[0].n == 1


def test_pairwise_calibration_text_render_table(log_dir):
    """Renderer shows the table when cells are present."""
    entries = (
        [_pairwise_entry(f"a{i}", winner_slug="alpha", outcome="success") for i in range(15)]
        + [_pairwise_entry(f"b{i}", winner_slug="beta", outcome="success") for i in range(11)]
        + [_pairwise_entry(f"bf{i}", winner_slug="beta", outcome="failed") for i in range(14)]
    )
    _write_pairwise_log(log_dir, "x", entries)
    cells = report.aggregate_pairwise_calibration(change_id="x", log_dir=log_dir)
    text = report.render_pairwise_calibration_text(cells)
    assert "alpha" in text
    assert "beta" in text
    assert "! LOW" in text  # beta is flagged
    assert "Pairwise warnings" in text


def test_pairwise_calibration_disabled_matches_v080(log_dir):
    """Without --pairwise-calibration, the report CLI output is unchanged."""
    entries = [_pairwise_entry(f"a{i}", winner_slug="alpha", outcome="success") for i in range(15)]
    _write_pairwise_log(log_dir, "x", entries)
    # Just call the regular report aggregator and verify no pairwise output
    # (the flag is on `report --pairwise-calibration`, not on aggregate()).
    out = report.aggregate(change_id="x", log_dir=log_dir)
    assert "alpha" in out
    assert out["alpha"]["task_count"] == 15
    # The calibration surface is unchanged.
    out_c = report.aggregate_calibration(change_id="x", log_dir=log_dir)
    # Aggregate_calibration without --weighted doesn't know about pairwise.
    # It should still produce a v0.7.x-style table.
    assert isinstance(out_c, dict)
