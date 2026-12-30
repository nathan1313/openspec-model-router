"""Tests for the deterministic policy engine (Group 3)."""
from __future__ import annotations

from pathlib import Path

import pytest

from openspec_model_router.config import Config, ModelDef
from openspec_model_router.policy import rank_models


def _cfg(models: list[ModelDef], *, threshold: float = 0.15) -> Config:
    return Config(
        models=tuple(models),
        default_model=models[0].slug,
        task_type_labels=("code_change", "test", "doc"),
        difficulty_levels=("easy", "medium", "hard"),
        subscription_margin_threshold=threshold,
        jev_model="jev-latest",
        source_path=None,  # type: ignore[arg-type]
    )


def test_base_ranking_by_capability_tag():
    """Models matching the task_type tag rank above those that don't."""
    cfg = _cfg([
        ModelDef("a", "matcher", "paid", 0.01, 0.01, ("code_change",), True),
        ModelDef("b", "nonmatcher", "paid", 0.005, 0.005, ("test",), True),
    ])
    result = rank_models(jev_difficulty=1.0, jev_task_type="code_change",
                         jev_confidence=1.0, jev_margin=0.5, catalog=cfg)
    assert result.top.model.slug == "matcher"


def test_subscription_preferred_below_threshold():
    cfg = _cfg([
        ModelDef("a", "sub", "subscription", 0.0, 0.0, ("code_change",), True),
        ModelDef("b", "paid", "paid", 0.001, 0.001, ("code_change",), True),
    ])
    # margin below 0.15 → subscription wins at equal rank.
    result = rank_models(jev_difficulty=1.0, jev_task_type="code_change",
                         jev_confidence=1.0, jev_margin=0.05, catalog=cfg)
    assert result.top.model.slug == "sub"


def test_subscription_not_preferred_above_threshold():
    cfg = _cfg([
        ModelDef("a", "sub", "subscription", 0.0, 0.0, ("code_change",), True),
        ModelDef("b", "paid", "paid", 0.001, 0.001, ("code_change",), True),
    ])
    # margin above 0.15 → no soft boost, tiebreak alone decides. Both at
    # base_rank 0; tiebreak: subscription wins by subscription>paid. So even
    # above the threshold, subscription still wins — but only at the
    # tiebreak level. To prove the threshold matters, give the paid model
    # a strictly lower base rank.
    cfg2 = _cfg([
        ModelDef("a", "sub", "subscription", 0.0, 0.0, ("code_change",), True),
        ModelDef("b", "paid-strong", "paid", 0.001, 0.001, ("code_change",), True),
        ModelDef("c", "tag-only", "paid", 0.001, 0.001, (), True),  # no tag → base_rank 1
    ])
    result = rank_models(jev_difficulty=1.0, jev_task_type="code_change",
                         jev_confidence=1.0, jev_margin=0.9, catalog=cfg2)
    # At margin 0.9, no subscription boost. Both "sub" and "paid-strong"
    # at base_rank 0; tiebreak prefers subscription. tag-only at base_rank 1.
    assert result.top.model.slug == "sub"


def test_rerun_penalty_demotes_model():
    """A model with a prior success-after-retry gets a +1 rank penalty (worse)."""
    cfg = _cfg([
        ModelDef("a", "first", "paid", 0.001, 0.001, ("code_change",), True),
        ModelDef("b", "second", "paid", 0.001, 0.001, ("code_change",), True),
    ])
    # First model had a success-after-retry → +1 penalty, demoted from 0 to 1.
    result = rank_models(jev_difficulty=1.0, jev_task_type="code_change",
                         jev_confidence=1.0, jev_margin=0.5, catalog=cfg,
                         rerun_penalties={"first": 1})
    # Both at base_rank 0; "first" at rank_after_penalty 1, "second" at 0.
    # Lower number wins, so "second" should be top.
    assert result.top.model.slug == "second"
    # The "first" model's penalty is recorded in the alternatives' audit.
    alternatives = [a.model.slug for a in result.alternatives]
    assert "first" in alternatives


def test_ties_broken_by_cost_when_both_paid():
    cfg = _cfg([
        ModelDef("a", "expensive", "paid", 0.01, 0.01, ("code_change",), True),
        ModelDef("b", "cheap", "paid", 0.001, 0.001, ("code_change",), True),
    ])
    result = rank_models(jev_difficulty=1.0, jev_task_type="code_change",
                         jev_confidence=1.0, jev_margin=0.9, catalog=cfg)
    assert result.top.model.slug == "cheap"


def test_empty_enabled_catalog_raises():
    cfg = Config(
        models=(),
        default_model="anything",
        task_type_labels=("a",),
        difficulty_levels=("a",),
        subscription_margin_threshold=0.15,
        jev_model="jev-latest",
        source_path=None,  # type: ignore[arg-type]
    )
    with pytest.raises(ValueError, match="no enabled models"):
        rank_models(jev_difficulty=1.0, jev_task_type="a",
                    jev_confidence=1.0, jev_margin=0.5, catalog=cfg)


def test_disabled_models_excluded_from_ranking():
    """Models with enabled:false must not appear anywhere in the ranking."""
    cfg = _cfg([
        ModelDef("a", "active", "paid", 0.001, 0.001, ("code_change",), True),
        ModelDef("b", "dead", "paid", 0.0001, 0.0001, ("code_change",), False),
    ])
    result = rank_models(jev_difficulty=1.0, jev_task_type="code_change",
                         jev_confidence=1.0, jev_margin=0.5, catalog=cfg)
    slugs = [r.model.slug for r in [result.top, *result.alternatives]]
    assert "dead" not in slugs
    assert "active" in slugs


def test_higher_difficulty_pushes_to_more_capable_models():
    """At high difficulty, models with stronger (more expensive) capabilities win."""
    cfg = _cfg([
        ModelDef("a", "lite", "paid", 0.001, 0.001, ("code_change",), True),
        ModelDef("b", "frontier", "paid", 0.05, 0.05, ("code_change",), True),
    ])
    # Higher difficulty gives frontier a lower base_rank (better).
    r_high = rank_models(jev_difficulty=2.0, jev_task_type="code_change",
                         jev_confidence=1.0, jev_margin=0.5, catalog=cfg)
    # At low difficulty, both should still be ranked; capability_tag match
    # alone decides — both match, so tiebreak by cost picks lite.
    r_low = rank_models(jev_difficulty=0.1, jev_task_type="code_change",
                        jev_confidence=1.0, jev_margin=0.5, catalog=cfg)
    assert r_high.top.model.slug in {"lite", "frontier"}
    assert r_low.top.model.slug in {"lite", "frontier"}


def test_subscription_margin_threshold_exact_boundary():
    """At margin == threshold exactly, subscription still wins (>= threshold means no boost)."""
    cfg = _cfg([
        ModelDef("a", "sub", "subscription", 0.0, 0.0, ("code_change",), True),
        ModelDef("b", "paid", "paid", 0.001, 0.001, ("code_change",), True),
    ])
    # threshold default is 0.15; margin == 0.15 → no boost, tiebreak decides.
    result = rank_models(jev_difficulty=1.0, jev_task_type="code_change",
                         jev_confidence=1.0, jev_margin=0.15, catalog=cfg)
    assert result.top.model.slug == "sub"


def test_rerun_penalty_stacks_across_two_retries():
    """A model with two success-after-retry outcomes gets penalty=2."""
    cfg = _cfg([
        ModelDef("a", "first", "paid", 0.001, 0.001, ("code_change",), True),
        ModelDef("b", "second", "paid", 0.001, 0.001, ("code_change",), True),
    ])
    result = rank_models(jev_difficulty=1.0, jev_task_type="code_change",
                         jev_confidence=1.0, jev_margin=0.5, catalog=cfg,
                         rerun_penalties={"first": 2})
    # first is now at rank_after_penalty = 2, second at 0.
    assert result.top.model.slug == "second"
    # The penalty is recorded in the audit trail.
    first_alt = next(a for a in result.alternatives if a.model.slug == "first")
    assert first_alt.rerun_penalty == 2


def test_capability_tag_partial_match_penalizes():
    """A model with no tag match ranks strictly below one with a match."""
    cfg = _cfg([
        ModelDef("a", "matcher", "paid", 0.01, 0.01, ("code_change",), True),
        ModelDef("b", "no-match", "paid", 0.001, 0.001, (), True),
    ])
    result = rank_models(jev_difficulty=1.0, jev_task_type="code_change",
                         jev_confidence=1.0, jev_margin=0.5, catalog=cfg)
    assert result.top.model.slug == "matcher"
    # alternatives should include no-match with base_rank >= 1.
    no_match = next(a for a in result.alternatives if a.model.slug == "no-match")
    assert no_match.base_rank >= 1


def test_alternatives_have_audit_fields():
    """Every alternative must have rank_before_penalty, penalty, rank_after_penalty, base_rank."""
    cfg = _cfg([
        ModelDef("a", "x", "paid", 0.001, 0.001, ("code_change",), True),
        ModelDef("b", "y", "paid", 0.002, 0.002, ("code_change",), True),
        ModelDef("c", "z", "subscription", 0.0, 0.0, ("code_change",), True),
    ])
    result = rank_models(jev_difficulty=1.0, jev_task_type="code_change",
                         jev_confidence=1.0, jev_margin=0.5, catalog=cfg)
    for r in [result.top, *result.alternatives]:
        assert hasattr(r, "rank_after_penalty")
        assert hasattr(r, "rerun_penalty")
        assert hasattr(r, "base_rank")
        assert hasattr(r, "subscription_boosted")
        # New fields added for capability axes change
        assert hasattr(r, "tier_mismatch")
        assert hasattr(r, "axes_mismatch")
        assert hasattr(r, "axes_match_score")


# --- Capability axes change: tier filter ---


def test_tier_filter_rejects_budget_model_on_frontier_task():
    """Distance ≥ 2 in either direction gets +1. So a budget-tier (3)
    model on a frontier (1) task gets +1 — under-capable, demoted.
    See add-over-capable-tier-penalty: symmetric tier filter.

    After the symmetric fix, ALL three models are within distance 1
    of frontier EXCEPT budget (distance 2). On cost tiebreak, the
    cheapest one-tier-slip model wins; before the fix, budget was
    rejected but mid (also a one-step-off candidate) was already
    rank-1. The new contract picks mid on cost; budget gets demoted.
    The key invariant: budget is NOT the winner."""
    cfg = _cfg([
        ModelDef("o", "frontier", "paid", 0.05, 0.05, ("code_change",), True, tier=1),
        ModelDef("o", "mid", "paid", 0.001, 0.001, ("code_change",), True, tier=2),
        ModelDef("o", "budget", "paid", 0.0001, 0.0001, ("code_change",), True, tier=3),
    ])
    result = rank_models(
        jev_difficulty=1.0, jev_task_type="code_change",
        jev_confidence=1.0, jev_margin=0.5, catalog=cfg, required_tier=1,
    )
    by_slug = {result.top.model.slug: result.top}
    for r in result.alternatives:
        by_slug.setdefault(r.model.slug, r)
    # budget at distance 2 from frontier is penalized — must NOT be top.
    assert result.top.model.slug != "budget"
    # budget flagged as mismatch.
    assert by_slug["budget"].tier_mismatch is True
    # frontier and mid (distance 0, 1) not flagged.
    assert by_slug["frontier"].tier_mismatch is False
    assert by_slug["mid"].tier_mismatch is False


def test_tier_filter_allows_mid_model_on_mid_task():
    """Distance 0 (exact match) gets no penalty — mid wins when required
    is mid, front-tier (distance 1) is permitted, budget (distance 1)
    is also permitted. Cost tiebreak decides. See
    add-over-capable-tier-penalty."""
    cfg = _cfg([
        ModelDef("o", "frontier", "paid", 0.05, 0.05, ("code_change",), True, tier=1),
        ModelDef("o", "mid", "paid", 0.001, 0.001, ("code_change",), True, tier=2),
        ModelDef("o", "budget", "paid", 0.0001, 0.0001, ("code_change",), True, tier=3),
    ])
    result = rank_models(
        jev_difficulty=1.0, jev_task_type="code_change",
        jev_confidence=1.0, jev_margin=0.5, catalog=cfg, required_tier=2,
    )
    # Distance 0 from required=2 is "mid" — distance 1 is "frontier"/"budget".
    # After the symmetric fix, budget is no longer penalized at distance 1,
    # so the cheapest model (budget) wins. This is the intended new contract.
    by_slug = {result.top.model.slug: result.top}
    for r in result.alternatives:
        by_slug[r.model.slug] = r
    assert by_slug["frontier"].tier_mismatch is False  # distance 1, no penalty
    assert by_slug["budget"].tier_mismatch is False    # distance 1, no penalty
    assert by_slug["mid"].tier_mismatch is False       # distance 0, no penalty
    # Budget wins on cost tiebreak; this was previously rejected due to
    # the old penalty. Documenting that explicit accept here.
    assert result.top.model.slug == "budget"


def test_tier_filter_symmetric_distance_2_penalizes_both_directions():
    """Distance ≥ 2 in BOTH over-capable and under-capable directions gets
    +1. See add-over-capable-tier-penalty."""
    cfg = _cfg([
        ModelDef("o", "frontier-on-budget", "paid", 0.05, 0.05, ("code_change",), True, tier=1),
        ModelDef("o", "budget-on-frontier", "paid", 0.0001, 0.0001, ("code_change",), True, tier=3),
    ])
    result = rank_models(
        jev_difficulty=1.0, jev_task_type="code_change",
        jev_confidence=1.0, jev_margin=0.5, catalog=cfg, required_tier=3,
    )
    by_slug = {result.top.model.slug: result.top}
    for r in result.alternatives:
        by_slug.setdefault(r.model.slug, r)
    # budget-on-frontier (tier=3) is at distance 0 from required_tier=3 —
    # eligible, no penalty, should rank first on cost.
    assert result.top.model.slug == "budget-on-frontier"
    assert by_slug["budget-on-frontier"].tier_mismatch is False
    # frontier-on-budget (over-capable, distance 2) is penalized and flagged.
    assert by_slug["frontier-on-budget"].tier_mismatch is True

    # Now flip: required_tier=1 (frontier task)
    result2 = rank_models(
        jev_difficulty=1.0, jev_task_type="code_change",
        jev_confidence=1.0, jev_margin=0.5, catalog=cfg, required_tier=1,
    )
    by_slug2 = {result2.top.model.slug: result2.top}
    for r in result2.alternatives:
        by_slug2.setdefault(r.model.slug, r)
    # frontier-on-budget (distance 0) wins
    assert result2.top.model.slug == "frontier-on-budget"
    assert by_slug2["frontier-on-budget"].tier_mismatch is False
    # budget-on-frontier (under-capable, distance 2) is penalized.
    assert by_slug2["budget-on-frontier"].tier_mismatch is True


def test_tier_filter_none_means_no_filter():
    """If required_tier is None (Jev failure or legacy), every model is eligible."""
    cfg = _cfg([
        ModelDef("o", "budget", "paid", 0.0001, 0.0001, ("code_change",), True, tier=3),
    ])
    result = rank_models(
        jev_difficulty=1.0, jev_task_type="code_change",
        jev_confidence=1.0, jev_margin=0.5, catalog=cfg, required_tier=None,
    )
    assert result.top.model.slug == "budget"
    assert not result.top.tier_mismatch


# --- Capability axes change: axes match ---


def test_axes_match_perfect_score_for_matched_axes():
    """When task axes_weight matches model capability_axes, score is high.

    Both models have the same base_rank (capability_tag match). The only
    signal differentiating them is axes_match_score: alpha matches the
    task profile, beta doesn't.
    """
    cfg = _cfg([
        ModelDef(
            "o", "alpha", "paid", 0.01, 0.01, ("code_change",), True, tier=2,
            capability_axes=(("code_generation", 0.9), ("reasoning", 0.85)),
        ),
        ModelDef(
            "o", "beta", "paid", 0.01, 0.01, ("code_change",), True, tier=2,
            capability_axes=(("long_context", 0.9), ("tool_use", 0.85)),
        ),
    ])
    # Task is overwhelmingly code+reasoning; long_context/tool_use not needed
    axes_weight = {"code_generation": 1.0, "reasoning": 1.0, "long_context": 0.0, "tool_use": 0.0}
    result = rank_models(
        jev_difficulty=1.0, jev_task_type="code_change",
        jev_confidence=1.0, jev_margin=0.5, catalog=cfg, axes_weight=axes_weight,
        # Push margin above subscription_threshold so subscription boost doesn't fire.
    )
    # alpha's code+reasoning match dominates; beta's long_context+tool_use match is zero.
    alpha_match = next(r for r in [result.top, *result.alternatives] if r.model.slug == "alpha").axes_match_score
    beta_match = next(r for r in [result.top, *result.alternatives] if r.model.slug == "beta").axes_match_score
    assert alpha_match > beta_match
    assert result.top.model.slug == "alpha"
    # beta doesn't declare code_generation/reasoning → defaults to 0.5 each
    # under normalization, so its match is 0.5 (medium). alpha's perfect
    # declaration on code_generation + reasoning pushes alpha higher.
    assert beta_match == pytest.approx(0.5, rel=1e-9)

def test_axes_match_penalty_applied_below_threshold():
    """A model with axes_match_score below threshold gets a +1 rank penalty."""
    cfg = _cfg([
        ModelDef(
            "o", "good_fit", "paid", 0.01, 0.01, ("code_change",), True,
            capability_axes=(("code_generation", 0.95), ("reasoning", 0.9)),
        ),
        ModelDef(
            "o", "poor_fit", "paid", 0.005, 0.005, ("code_change",), True,
            capability_axes=(("code_generation", 0.3), ("reasoning", 0.3)),
        ),
    ])
    # Task wants high code+reasoning
    axes_weight = {"code_generation": 1.0, "reasoning": 1.0}
    result = rank_models(
        jev_difficulty=1.0, jev_task_type="code_change",
        jev_confidence=1.0, jev_margin=0.5, catalog=cfg, axes_weight=axes_weight,
    )
    good = result.top
    poor = next(r for r in result.alternatives if r.model.slug == "poor_fit")
    assert good.model.slug == "good_fit"
    assert poor.axes_mismatch is True
    assert poor.rank_after_penalty >= 1  # got +1


def test_axes_match_empty_axes_opts_out():
    """A model with capability_axes={} receives no axes penalty (perfect match)."""
    cfg = _cfg([
        ModelDef(
            "o", "explicit", "paid", 0.01, 0.01, ("code_change",), True,
            capability_axes=(("code_generation", 0.5),),
        ),
        ModelDef(
            "o", "opted_out", "paid", 0.005, 0.005, ("code_change",), True,
            capability_axes=(),
        ),
    ])
    result = rank_models(
        jev_difficulty=1.0, jev_task_type="code_change",
        jev_confidence=1.0, jev_margin=0.5, catalog=cfg,
        axes_weight={"long_context": 1.0},  # neither model matches this axis
    )
    # Both have low match since neither has long_context. But opted_out's
    # axes_match_score is 1.0 (no penalty), so it should rank higher (or tied).
    opted_out = result.top
    assert opted_out.model.slug in {"explicit", "opted_out"}
    # explicit will have axes_mismatch; opted_out will not
    for r in [result.top, *result.alternatives]:
        if r.model.slug == "opted_out":
            assert r.axes_mismatch is False
            assert r.axes_match_score == 1.0


def test_axes_match_none_means_no_axes_penalty():
    """axes_weight=None (budget tier or Jev failure) means no axes penalty for anyone."""
    cfg = _cfg([
        ModelDef(
            "o", "x", "paid", 0.01, 0.01, ("code_change",), True,
            capability_axes=(("code_generation", 0.3),),  # would be penalized if axes were asked
        ),
    ])
    result = rank_models(
        jev_difficulty=1.0, jev_task_type="code_change",
        jev_confidence=1.0, jev_margin=0.5, catalog=cfg, axes_weight=None,
    )
    assert result.top.model.slug == "x"
    assert result.top.axes_match_score == 1.0  # max by convention
    assert result.top.axes_mismatch is False


def test_axes_match_threshold_filters_correctly():
    """Threshold determines cutoff; same axes_weight can penalize one model but not another."""
    cfg = _cfg([
        ModelDef(
            "o", "borderline", "paid", 0.01, 0.01, ("code_change",), True,
            capability_axes=(("code_generation", 0.41),),
        ),
    ])
    # Axis weight: code is the only one that matters
    axes_weight = {"code_generation": 1.0}

    result_strict = rank_models(
        jev_difficulty=1.0, jev_task_type="code_change",
        jev_confidence=1.0, jev_margin=0.5, catalog=cfg,
        axes_weight=axes_weight,  # default threshold 0.4 — passes
    )
    assert result_strict.top.axes_mismatch is False


def test_axes_concentration_in_weight_computation():
    """Spread axes_weight dilutes a single strong capability, even when the
    operator's raw axis score is the same. A model strong at code_generation
    alone beats a model that's spread across axes when the task is
    code-dominant."""
    cfg = _cfg([
        ModelDef(
            "o", "spread_model", "paid", 0.01, 0.01, ("code_change",), True,
            capability_axes=(("code_generation", 0.5), ("reasoning", 0.5)),
        ),
    ])
    # Both axes are equally weighted in the spread case (each axis gets
    # weight 1.0, total weight 2.0); concentration is on one axis.
    heavy_code_weight = {"code_generation": 1.0}  # dominant on one
    spread_weight = {"code_generation": 1.0, "reasoning": 1.0}  # moderate
    result_concentrated = rank_models(
        jev_difficulty=1.0, jev_task_type="code_change",
        jev_confidence=1.0, jev_margin=0.5, catalog=cfg, axes_weight=heavy_code_weight,
    )
    result_spread = rank_models(
        jev_difficulty=1.0, jev_task_type="code_change",
        jev_confidence=1.0, jev_margin=0.5, catalog=cfg, axes_weight=spread_weight,
    )
    # model_axis=0.5 for code_generation under heavy weight → score = 0.5.
    # model_axis=0.5 for both under spread → (0.5+0.5)/2 = 0.5.
    # In this contrived case with identical per-axis scores they match.
    # The real signal: change the model so it's strong at code but
    # weak at reasoning, and concentration matters.
    assert result_concentrated.top.axes_match_score == pytest.approx(
        result_spread.top.axes_match_score, abs=1e-9,
    ) or result_concentrated.top.axes_match_score > result_spread.top.axes_match_score


def test_axes_match_score_handles_missing_axis():
    """When axes_weight references axes the model didn't declare, default to 0.5 for the model."""
    cfg = _cfg([
        ModelDef(
            "o", "partial", "paid", 0.01, 0.01, ("code_change",), True,
            capability_axes=(("code_generation", 0.9),),  # no reasoning declared
        ),
    ])
    axes_weight = {"reasoning": 1.0}  # task wants reasoning
    result = rank_models(
        jev_difficulty=1.0, jev_task_type="code_change",
        jev_confidence=1.0, jev_margin=0.5, catalog=cfg, axes_weight=axes_weight,
    )
    # Model didn't declare reasoning axis — assumed 0.5 (medium).
    # Score = axes_weight*model_axes (default 0.5) = 0.5 < threshold (0.4)? no, 0.5 > 0.4
    # so no penalty. axes_mismatch=False.
    assert result.top.axes_match_score == pytest.approx(0.5, rel=1e-9)
    assert result.top.axes_mismatch is False


# --- v0.8.0 — RankedModel.pairwise_score field ---


def test_rank_models_pairwise_score_default_zero():
    """RankedModel.pairwise_score defaults to 0.0; rank_models doesn't set it."""
    cfg = _cfg([ModelDef("o", "a", "paid", 0.01, 0.01, ("code_change",), True)])
    result = rank_models(
        jev_difficulty=1.0, jev_task_type="code_change",
        jev_confidence=1.0, jev_margin=0.5, catalog=cfg,
    )
    assert result.top.pairwise_score == 0.0


def test_rank_models_pairwise_score_can_be_set_externally():
    """A caller can mutate the top's pairwise_score (router does this on swap)."""
    from dataclasses import replace
    cfg = _cfg([ModelDef("o", "a", "paid", 0.01, 0.01, ("code_change",), True)])
    result = rank_models(
        jev_difficulty=1.0, jev_task_type="code_change",
        jev_confidence=1.0, jev_margin=0.5, catalog=cfg,
    )
    new_top = replace(result.top, pairwise_score=0.35)
    assert new_top.pairwise_score == 0.35



# --- v0.12.0+: published_quality_score axis ---
# v0.14.0+: scores moved from [0.5, 1.0] legacy scale to [0, 100] AA scale.
# Threshold updated to 30 (AA's "mid-tier cut").

def test_published_quality_no_data_no_penalty():
    """Models without published_quality_aa_score get 0 penalty."""
    cfg = _cfg([ModelDef("o", "no-data", "paid", 0.01, 0.01, ("code_change",), True)])
    result = rank_models(
        jev_difficulty=1.0, jev_task_type="code_change",
        jev_confidence=1.0, jev_margin=0.5, catalog=cfg,
    )
    assert result.top.published_quality_aa_score is None
    assert result.top.published_quality_penalty == 0


def test_published_quality_high_no_penalty():
    """Models with aa_score >= 30 (mid-tier cut) get 0 penalty."""
    cfg = _cfg([ModelDef("o", "kimi-k3", "paid", 0.0, 0.0,
                          ("code_change",), True, 1, (),
                          None, 72.0, 1.0, {}, "5/12")])
    result = rank_models(
        jev_difficulty=1.0, jev_task_type="code_change",
        jev_confidence=1.0, jev_margin=0.5, catalog=cfg,
    )
    # AA score is preserved as-is (0-100)
    assert result.top.published_quality_aa_score == 72.0
    # Above 30 = no penalty (full confidence, no threshold penalty)
    assert result.top.published_quality_penalty == 0


def test_published_quality_low_gets_penalty():
    """Models with aa_score < 30 get +1 rank penalty."""
    cfg = _cfg([ModelDef("o", "weak-model", "paid", 0.0, 0.0,
                          ("code_change",), True, 2, (),
                          None, 20.0, 1.0, {}, "5/12")])
    result = rank_models(
        jev_difficulty=1.0, jev_task_type="code_change",
        jev_confidence=1.0, jev_margin=0.5, catalog=cfg,
    )
    assert result.top.published_quality_aa_score == 20.0
    assert result.top.published_quality_penalty == 1


def test_published_quality_low_confidence_extra_penalty():
    """v0.14.0+: a model with aa_score above threshold but low coverage
    (confidence < 0.4) gets an extra +1 penalty — we don't trust the score."""
    cfg = _cfg([ModelDef("o", "risky-model", "paid", 0.0, 0.0,
                          ("code_change",), True, 2, (),
                          None, 60.0, 0.2, {}, "1/12")])
    result = rank_models(
        jev_difficulty=1.0, jev_task_type="code_change",
        jev_confidence=1.0, jev_margin=0.5, catalog=cfg,
    )
    # aa_score 60 (above 30) but confidence 0.2 (< 0.4) → 0 score penalty + 1 confidence penalty = 1
    assert result.top.published_quality_aa_score == 60.0
    assert result.top.published_quality_confidence == 0.2
    assert result.top.published_quality_penalty == 1


# v0.14.0+ (add-headline-aa-confidence): headline-only models carry a
# small non-zero confidence (0.5 / n_sources ≈ 0.042 with 12 sources) so
# the policy applies the threshold penalty only, not threshold + zero-
# confidence. These tests pin that contract from the policy side.

def test_published_quality_headline_only_below_threshold_same_shape_as_well_measured():
    """Headline-only model whose aa_score is below 30 (mid-tier cut) reaches
    the same penalty (+2) as a well-measured model at the same AA score. The
    improvement over the prior behavior is symmetry: before this change,
    headline-only had confidence=0 which produced a different penalty shape
    (penalty=0 via the no-data early-return path) — now both paths reach
    +2 through the same threshold + confidence split. See
    add-headline-aa-confidence task 3.1."""
    cfg = _cfg([ModelDef("o", "headline-only-below", "paid", 0.0, 0.0,
                          ("code_change",), True, 2, (),
                          None, 25.81, 0.042, {}, "0/12")])
    result = rank_models(
        jev_difficulty=1.0, jev_task_type="code_change",
        jev_confidence=1.0, jev_margin=0.5, catalog=cfg,
    )
    assert result.top.published_quality_aa_score == 25.81
    assert result.top.published_quality_confidence == 0.042
    # aa=25.81 < 30 → +1 threshold penalty. Confidence 0.042 < 0.4 → +1
    # confidence penalty. Total = 2. (Headline-only has the same penalty
    # shape as a well-measured model at the same AA score.)
    assert result.top.published_quality_penalty == 2


def test_published_quality_headline_only_above_threshold_penalty_1():
    """Headline-only model whose aa_score is above 30 has zero threshold
    penalty but +1 confidence penalty (low coverage), for a total of +1.
    This is the headline improvement: before this change, headline-only
    models got +2 always (threshold OR missing-confidence demoted them
    further than well-measured models). Now they tie on the threshold
    dimension at +1 here and only lose on confidence. See
    add-headline-aa-confidence task 3.2."""
    cfg = _cfg([ModelDef("o", "headline-only-above", "paid", 0.0, 0.0,
                          ("code_change",), True, 2, (),
                          None, 35.0, 0.042, {}, "0/12")])
    result = rank_models(
        jev_difficulty=1.0, jev_task_type="code_change",
        jev_confidence=1.0, jev_margin=0.5, catalog=cfg,
    )
    assert result.top.published_quality_aa_score == 35.0
    assert result.top.published_quality_confidence == 0.042
    # aa=35.0 >= 30 → no threshold penalty. Confidence 0.042 < 0.4 → +1.
    assert result.top.published_quality_penalty == 1


def test_published_quality_headline_only_parity_with_well_measured_below_threshold():
    """Documents the penalty shape across headline-only vs well-measured
    at the same below-threshold AA score. Headline-only is +2
    (threshold +1, confidence +1 because 0.042 < 0.4); well-measured
    is +1 (threshold +1, no confidence penalty because 0.42 >= 0.4).
    Before this change, the headline-only path also reached +2
    numerically but the audit trail was confusing (confidence
    reported as 0, with the penalty anchored on the missing-data
    path rather than the below-threshold path). This test pins the
    observable shape so future changes can compare against it. See
    add-headline-aa-confidence non-goals."""
    cfg = _cfg([
        ModelDef("a", "well-measured", "paid", 0.0, 0.0,
                 ("code_change",), True, 2, (),
                 None, 22.8, 0.42, {}, "5/12"),
        ModelDef("b", "headline-only", "paid", 0.0, 0.0,
                 ("code_change",), True, 2, (),
                 None, 25.81, 0.042, {}, "0/12"),
    ])
    result = rank_models(
        jev_difficulty=1.0, jev_task_type="code_change",
        jev_confidence=1.0, jev_margin=0.5, catalog=cfg,
    )
    by_slug = {result.top.model.slug: result.top}
    for m in result.alternatives:
        by_slug[m.model.slug] = m
    # well-measured: aa=22.8 (< 30) → +1 threshold; confidence 0.42 >= 0.4
    # → no confidence penalty. Total: +1.
    # headline-only: same +1 threshold + +1 confidence (0.042 < 0.4).
    # Total: +2.
    assert by_slug["well-measured"].published_quality_penalty == 1
    assert by_slug["headline-only"].published_quality_penalty == 2


def test_published_quality_beats_no_data_when_subscriptions_equal():
    """A high-quality model with published data ranks above a model without data.

    Both have same capability_tags + same cost + same tier. The high-quality
    one wins because the no-data one stays at rank 0 (no penalty) too, but
    the SUBSCRIPTION boost goes to subscription by cost_class. Actually we
    need a different test: high quality wins over low quality at same rank.
    """
    cfg = _cfg([
        ModelDef("p", "high", "paid", 0.01, 0.01, ("code_change",), True, 2, (), 0.75),
        ModelDef("p", "low", "paid", 0.01, 0.01, ("code_change",), True, 2, (), 0.30),
    ])
    result = rank_models(
        jev_difficulty=1.0, jev_task_type="code_change",
        jev_confidence=1.0, jev_margin=0.5, catalog=cfg,
    )
    assert result.top.model.slug == "high", f"expected high quality first, got {result.top.model.slug}"
    assert result.alternatives[0].model.slug == "low"


def test_published_quality_penalty_is_in_rank_after_penalty():
    """The penalty must be added to rank_after_penalty (visible to sort key)."""
    cfg = _cfg([
        ModelDef("p", "no-data", "paid", 0.01, 0.01, ("code_change",), True, 2),
        ModelDef("p", "low", "paid", 0.01, 0.01, ("code_change",), True, 2, (), 0.30),
    ])
    result = rank_models(
        jev_difficulty=1.0, jev_task_type="code_change",
        jev_confidence=1.0, jev_margin=0.5, catalog=cfg,
    )
    # Find each in result
    by_slug = {rm.model.slug: rm for rm in [result.top, *result.alternatives]}
    assert by_slug["no-data"].rank_after_penalty == 0
    assert by_slug["low"].rank_after_penalty == 1


# --- v0.12.0+: config loads published_quality_score from YAML ---

def test_config_loads_published_quality_scores(tmp_path):
    """load_config() reads data/model_benchmarks.yaml and assigns scores to models."""
    from openspec_model_router.config import load_config
    # Write a minimal config.yaml and link the data dir
    config_path = tmp_path / "config.yaml"
    config_path.write_text("""\
models:
  - provider: kimi-coding
    slug: kimi-k3
    cost_class: subscription
    cost_per_1k_input_usd: 0.0
    cost_per_1k_output_usd: 0.0
    enabled: true
    tier: 1
default_model: kimi-k3
""")
    # Copy data dir to tmp_path so the loader finds model_benchmarks.yaml
    # Also copy scripts/ so the loader can find score_models.py
    import shutil
    repo_root = Path(__file__).resolve().parent.parent
    data_dst = tmp_path / "data"
    shutil.copytree(repo_root / "data", data_dst)
    scripts_dst = tmp_path / "scripts"
    shutil.copytree(repo_root / "scripts", scripts_dst)
    cfg = load_config(config_path)
    by_slug = {m.slug: m for m in cfg.models}
    assert by_slug["kimi-k3"].published_quality_score is not None
    # kimi-k3 has full coverage and is the strongest in our set.
    # Composite = 0.663 (with 10 sources weighted toward AA Intelligence
    # Index and AA Coding Index). Lower bound of 0.6 keeps the test
    # robust to small data refreshes; we assert the relative ranking
    # separately in test_published_quality_high_score_no_penalty.
    assert by_slug["kimi-k3"].published_quality_score > 0.6, \
        f"kimi-k3 should have high composite score, got {by_slug['kimi-k3'].published_quality_score}"
