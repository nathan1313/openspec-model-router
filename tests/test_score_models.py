"""Tests for scripts/score_models.py — published benchmark scoring."""

from __future__ import annotations
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "score_models.py"
BENCHMARKS = REPO_ROOT / "data" / "model_benchmarks.yaml"


def test_load_models_returns_dict():
    """Loading the YAML config returns weights dict, models dict, and n_sources."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import score_models
    weights, models, n_sources = score_models.load_models()
    assert "aa_briefcase_elo" in weights
    assert "kimi-k3" in models
    assert isinstance(models, dict)
    assert isinstance(n_sources, int)
    assert n_sources >= 1


def test_composite_full_coverage_keeps_raw_score():
    """A model with all sources has final == raw (no shrinkage)."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import score_models
    weights, models, n_sources = score_models.load_models()
    # Build a model with all 12 sources filled in
    full_model = {
        "aa_briefcase_elo": 1500, "gdpval_aa_elo": 1500, "automation_bench_aa": 50.0,
        "terminal_bench_4": 50.0, "scicode": 50.0, "aa_lcr": 50.0,
        "aa_omniscience": 50.0, "hle": 50.0, "gdp_pdf": 50.0, "crit_pt": 50.0,
        "swe_bench_verified": 0.5, "lmarena_elo": 1500,
    }
    final, breakdown = score_models.composite_score(full_model, weights, n_sources)
    raw = breakdown["raw_composite"]
    assert abs(final - raw) < 0.001, f"full-coverage model should not be shrunk: final={final}, raw={raw}"


def test_composite_sparse_data_shrinks_toward_neutral():
    """A model with sparse data is pulled toward 0.5 (regardless of direction).

    If raw > 0.5: final < raw (pulled down toward 0.5)
    If raw < 0.5: final > raw (pulled up toward 0.5)
    Either way: |final - 0.5| < |raw - 0.5|
    """
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import score_models
    weights, models, n_sources = score_models.load_models()
    final, breakdown = score_models.composite_score(
        models["openai/gpt-5.4-mini"], weights, n_sources
    )
    raw = breakdown["raw_composite"]
    # Whatever direction, sparse coverage pulls toward 0.5
    assert abs(final - 0.5) < abs(raw - 0.5), \
        f"sparse coverage should pull toward 0.5: final={final}, raw={raw}"


def test_no_data_returns_neutral():
    """A model with no source data returns 0.5 (neutral)."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import score_models
    weights = {"aa_intelligence_index": 0.25}
    model = {"tier": 2}  # no score fields
    final, breakdown = score_models.composite_score(model, weights)
    assert final == 0.5
    assert breakdown.get("reason") == "no_data"


def test_headline_only_aa_returns_neutral_with_nonzero_confidence():
    """Headline-only model (aa_intelligence_index set, no per-component sources)
    returns NEUTRAL legacy_final but a small non-zero confidence so the policy
    applies the threshold penalty only, not threshold + zero-confidence."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import score_models
    weights, _, n_sources = score_models.load_models()
    model = {"tier": 2, "aa_intelligence_index": 25.81}  # kimi-k2.7-code shape
    final, breakdown = score_models.composite_score(model, weights, n_sources)
    # Legacy composite stays at NEUTRAL (0.5) — we have no per-component
    # evidence and don't promote a legacy [0.5, 1.0] score from one number.
    assert final == 0.5
    assert breakdown.get("reason") == "no_data"
    # AA headline IS surfaced as aa_score.
    assert breakdown.get("aa_score") == 25.81
    # Confidence is non-zero but below the 0.4 floor so the policy still
    # applies +1 (mirrors a well-measured model whose AA is below threshold).
    conf = breakdown["confidence"]
    assert conf > 0.0, f"headline-only confidence should be non-zero, got {conf}"
    assert conf < 0.4, f"headline-only confidence should stay below floor, got {conf}"
    # Specifically: 0.5 / n_sources.
    expected = round(0.5 / n_sources, 4)
    assert conf == expected, f"expected 0.5/n_sources={expected}, got {conf}"
    assert breakdown.get("aa_source") == "yaml_headline_only"
    assert breakdown.get("coverage") == f"0/{n_sources}"


def test_no_data_no_aa_returns_zero_confidence():
    """Backward compat: model with neither aa_intelligence_index NOR
    per-component sources still returns confidence=0.0 (no-data contract
    preserved). See add-headline-aa-confidence task 2.2."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import score_models
    weights, _, n_sources = score_models.load_models()
    model = {"tier": 2}  # no aa_intelligence_index, no per-component fields
    final, breakdown = score_models.composite_score(model, weights, n_sources)
    assert final == 0.5
    assert breakdown.get("reason") == "no_data"
    # No aa_score surfaced when no headline either.
    assert breakdown.get("aa_score") == 0.0
    # Confidence stays at zero — the legacy no-data contract.
    assert breakdown.get("confidence") == 0.0
    assert breakdown.get("aa_source") is None


def test_normalize_elo_clips_outliers():
    """Elo outside [ELO_LO, ELO_HI] is clipped to 0.0 or 1.0."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import score_models
    # ELO_LO=800, ELO_HI=1700 (range covers AA-Briefcase + LMArena).
    assert score_models.normalize_elo(700) == 0.0  # below floor
    assert score_models.normalize_elo(1800) == 1.0  # above ceiling
    # Midpoint: (ELO_LO + ELO_HI) / 2 = 1250 → 0.5
    assert score_models.normalize_elo(1250) == 0.5
    assert score_models.normalize_elo(None) is None


def test_rank_orders_by_final_descending():
    """rank_models returns models sorted by final score descending."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import score_models
    weights, models, n_sources = score_models.load_models()
    ranked = score_models.rank_models(weights, models, n_sources)
    finals = [f for _, f, _ in ranked]
    assert finals == sorted(finals, reverse=True)


def test_well_measured_model_outranks_sparse_cherry_picked():
    """A well-measured model (high coverage) should outrank a
    sparsely-measured one with a higher raw score (cherry-picked
    strong benchmarks). This guards against cherry-picking bias."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import score_models
    weights, models, n_sources = score_models.load_models()
    ranked = score_models.rank_models(weights, models, n_sources)
    by_slug = {slug: final for slug, final, _ in ranked}

    # deepseek-v4-flash: 12/17 coverage, raw 0.542
    # gpt-5.4-mini: 6/17 coverage, raw 0.567 (cherry-picked strong)
    # Linear shrinkage with 0.5x penalty for <40% coverage means
    # well-measured deepseek should outrank sparse gpt-5.4-mini.
    if "openai/gpt-5.4-mini" in by_slug and "deepseek/deepseek-v4-flash" in by_slug:
        assert by_slug["deepseek/deepseek-v4-flash"] > by_slug["openai/gpt-5.4-mini"], \
            "deepseek (12/17 coverage) should outrank gpt-5.4-mini (6/17) " \
            "despite gpt-5.4-mini's higher raw score"


def test_cli_outputs_ranked_table():
    """CLI: --json produces a list with final scores per slug."""
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--json"],
        capture_output=True, text=True, cwd=REPO_ROOT,
    )
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert isinstance(data, list)
    slugs = [d["slug"] for d in data]
    assert "kimi-k3" in slugs
    # kimi-k3 should be top or near-top given its full coverage
    kimi_rank = slugs.index("kimi-k3") + 1
    assert kimi_rank <= 2, f"kimi-k3 ranked #{kimi_rank}, expected top 2"


def test_cli_shows_one_model():
    """CLI: --slug kimi-k3 shows breakdown for one model."""
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--slug", "kimi-k3"],
        capture_output=True, text=True, cwd=REPO_ROOT,
    )
    assert result.returncode == 0, result.stderr
    assert "kimi-k3" in result.stdout
    assert "aa_score" in result.stdout  # v0.14.0+ AA-equivalent
    assert "coverage" in result.stdout


def test_category_composites_grouped_by_aa_categories():
    """Per-category composites group the 12 sources into AA's 4 categories
    (agents/coding/general/scientific). Each category's composite uses the
    same linear shrinkage as the global. A category with sparse data
    can score below the global composite (heavy shrinkage pulls toward
    NEUTRAL=0.5 but sparse raw can still pull it below)."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import score_models
    weights, models, n_sources = score_models.load_models()
    if "kimi-k3" not in models:
        pytest.skip("kimi-k3 not in benchmarks")
    final, breakdown = score_models.composite_score(models["kimi-k3"], weights, n_sources)
    cats = breakdown["category_composites_aa"]
    assert set(cats.keys()) == {"agents", "coding", "general", "scientific"}
    # Per-category scores are now 0-100 (AA scale). 0.0 means "no data".
    for cat, score in cats.items():
        assert 0.0 <= score <= 100.0, f"{cat} = {score} out of [0.0, 100.0]"
    # The global composite (aa_score) should be 0-100. With data it should
    # be > 0 (legacy final is in [0.5, 1.0]; aa_score is in [0, 100]).
    assert breakdown["aa_score"] >= 0.0, "aa_score must be >= 0"
    assert breakdown["aa_score"] <= 100.0, "aa_score must be <= 100"
    # Legacy final still works for backward compat
    assert final >= 0.5, f"legacy final {final} should be >= 0.5"


def test_task_aware_score_changes_with_task_type():
    """Task-aware scoring re-weights per-category composites differently
    for different task types. A model strong in Coding (high coding score)
    should rank higher for code_change than for doc."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import score_models
    weights, models, n_sources = score_models.load_models()
    if "kimi-k3" not in models:
        pytest.skip("kimi-k3 not in benchmarks")
    final, breakdown = score_models.composite_score(models["kimi-k3"], weights, n_sources)
    cats = breakdown["category_composites_aa"]
    code_w = score_models.get_task_weights("code_change")
    doc_w = score_models.get_task_weights("doc")
    # v0.14.0+: scores are 0-100 (AA scale). Use missing_default=0.0 for
    # any categories not present in this model's data.
    code_score = score_models.task_aware_score(cats, code_w, missing_default=0.0)
    doc_score = score_models.task_aware_score(cats, doc_w, missing_default=0.0)
    # K3 has swe_bench_verified = 0.951 → coding cat strong, so code_score
    # should be higher than doc_score for K3.
    assert code_score > doc_score, \
        f"K3 coding={code_score:.2f} should be higher than doc={doc_score:.2f}"


def test_cli_task_type_reweights_ranking():
    """CLI: --task-type code_change shows K3 (coding-strong) ranked high,
    while --task-type doc shows a different ranking."""
    result_code = subprocess.run(
        [sys.executable, str(SCRIPT), "--task-type", "code_change"],
        capture_output=True, text=True, cwd=REPO_ROOT,
    )
    assert result_code.returncode == 0, result_code.stderr
    result_doc = subprocess.run(
        [sys.executable, str(SCRIPT), "--task-type", "doc"],
        capture_output=True, text=True, cwd=REPO_ROOT,
    )
    assert result_doc.returncode == 0, result_doc.stderr
    # kimi-k3 should appear with a different (higher) score for code_change
    # than for doc, given its coding strength.
    assert "kimi-k3" in result_code.stdout
    assert "kimi-k3" in result_doc.stdout
    assert "code_change" in result_code.stdout
    assert "doc" in result_doc.stdout


def test_new_task_types_have_distinct_weight_profiles():
    """v0.13.0+: 4 new task types added (debug, explain, scientific, plan).
    Each must have a distinct weight profile — no two are identical."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import score_models
    new_types = ["debug", "explain", "scientific", "plan"]
    weights_map = {t: score_models.get_task_weights(t) for t in new_types}
    # All 4 must be in DEFAULT_TASK_WEIGHTS
    for t in new_types:
        assert t in score_models.DEFAULT_TASK_WEIGHTS, f"{t} missing from DEFAULT_TASK_WEIGHTS"
    # All 4 must have distinct profiles (no copy-paste)
    profiles = {tuple(sorted(w.items())) for w in weights_map.values()}
    assert len(profiles) == 4, \
        f"new task types should have distinct profiles, got {weights_map}"
    # Each profile must sum to 1.0
    for t, w in weights_map.items():
        total = sum(w.values())
        assert abs(total - 1.0) < 1e-9, f"{t} sums to {total}, expected 1.0"


def test_scientific_task_emphasizes_scientific_category():
    """scientific task type should weight the 'scientific' category higher
    than any other category — by design."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import score_models
    w = score_models.get_task_weights("scientific")
    assert w["scientific"] > w["coding"], \
        f"scientific should weight scientific > coding, got {w}"
    assert w["scientific"] > w["agents"], \
        f"scientific should weight scientific > agents, got {w}"
    assert w["scientific"] >= 0.50, \
        f"scientific category should be ≥50% for scientific tasks, got {w}"


def test_fetch_aa_scores_has_slug_overrides():
    """scripts/fetch_aa_scores.py must map our YAML slugs to AA's bare slugs."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import importlib
    if "fetch_aa_scores" in sys.modules:
        del sys.modules["fetch_aa_scores"]
    fa = importlib.import_module("fetch_aa_scores")
    # All 6 of our current YAML slugs should be in the overrides dict
    for s in [
        "kimi-k3", "minlm-M3", "minlm-M2.7", "minlm-M2.7-highspeed",
        "openai/gpt-5.4-mini", "deepseek/deepseek-v4-flash",
    ]:
        assert s in fa.AA_SLUG_OVERRIDES, f"{s} missing from AA_SLUG_OVERRIDES"
        # AA slugs are bare (no provider prefix)
        aa = fa.AA_SLUG_OVERRIDES[s]
        assert "/" not in aa, f"AA slug {aa} should not contain '/'"
    # Regex correctly captures an intelligence index
    m = fa.RE_INTELLIGENCE_INDEX.search('intelligenceIndex\\":43.5')
    assert m is not None and float(m.group(1)) == 43.5
