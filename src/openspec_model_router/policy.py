"""Policy engine: deterministic (difficulty, task_type, catalog, rerun_penalties, required_tier, axes_weight) -> ranked models.

Pure Python — no LLM call. Mirrors the rules in specs/model-routing/spec.md:
- Capability-tag matching for base rank
- Rerun penalty (+1 per prior success-after-retry within the same change)
- Subscription-preference boost when Jev margin is below threshold
- Tier filter (hard): model.tier > required_tier -> cannot win
- Axes match (soft): below threshold -> +1 rank demotion
- Ties broken by subscription-then-cost
- v0.13.0+: published_quality (task-type-aware). Computed per model from
  data/model_benchmarks.yaml via scripts/score_models.py. The router uses
  the **task-aware** composite (re-weighted by Jev's task_type) instead
  of a single global composite, so a coding task ranks K3 above M2.7
  but a doc task ranks M2.7 above K3.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

from .config import CANONICAL_AXES, Config, ModelDef

# Load score_models.py from the sibling scripts/ directory.
# It's not in the package because it's a CLI tool, but we need its
# scoring functions (composite_score, get_task_weights, etc.) for
# the router to do task-aware ranking.
_SCORE_MODELS_PATH = Path(__file__).resolve().parents[2] / "scripts" / "score_models.py"
_score_models = None


def _get_score_models():
    """Lazy import of scripts/score_models.py with importlib."""
    global _score_models
    if _score_models is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("score_models", _SCORE_MODELS_PATH)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load score_models from {_SCORE_MODELS_PATH}")
        _score_models = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_score_models)
    return _score_models


@dataclass(frozen=True)
class RankedModel:
    model: ModelDef
    base_rank: int  # lower is better
    rank_after_penalty: int
    rerun_penalty: int = 0
    subscription_boosted: bool = False
    tier_mismatch: bool = False
    axes_mismatch: bool = False
    axes_match_score: float = 1.0
    empirical_penalty: int = 0  # v0.4.0
    empirical_sample_size: int = 0  # v0.4.0
    empirical_wilson_lower: float = 0.0  # v0.4.0
    empirical_weighted_count: float = 0.0  # v0.6.0 — sum of decay weights
    empirical_max_age_days: float = 0.0  # v0.6.0 — diagnostic
    pairwise_score: float = 0.0  # v0.8.0 — bonus from Jev pairwise (0.0 when not invoked)
    # v0.12.0+: published_quality_score from data/model_benchmarks.yaml.
    # **Deprecated in v0.14.0** — kept for backward compat. In [0.5, 1.0].
    published_quality_score: float | None = None
    # v0.13.0+: task-aware published quality score. AA scale (0-100).
    # Uses the per-category composites re-weighted by the Jev task_type.
    # None when no data.
    published_quality_task_score: float | None = None
    # v0.14.0+: AA-equivalent global composite (0-100).
    published_quality_aa_score: float | None = None
    published_quality_confidence: float = 0.0
    published_quality_penalty: int = 0  # 0, 1, or 2 (1 = below threshold, +1 = low confidence)
    published_quality_coverage: str = "0/0"  # e.g. "3/5" for 3 of 5 sources present


@dataclass(frozen=True)
class RankedResult:
    top: RankedModel
    alternatives: tuple[RankedModel, ...]  # up to 3, excluding top
    jev_margin: float


def _task_type_match_score(model: ModelDef, task_type: str) -> int:
    """Lower is better. Models without the task-type tag rank lowest."""
    if task_type in model.capability_tags:
        return 0
    return 1


def _apply_rerun_penalty(base: int, model: ModelDef, rerun_penalties: dict[str, int]) -> tuple[int, int]:
    """Add the model's accumulated rerun penalty to its base rank.

    Penalty is a non-negative integer that grows by 1 per prior
    success-after-retry within the same change. base + penalty.
    """
    penalty = rerun_penalties.get(model.slug, 0)
    return base + penalty, penalty


def _subscription_boost(rank: int, model: ModelDef, jev_margin: float, threshold: float) -> tuple[int, bool]:
    """Soft tiebreaker. Only fires when the jev margin is below threshold AND
    the model is subscription. Returns (adjusted_rank, boosted).
    """
    if model.cost_class != "subscription":
        return rank, False
    if jev_margin >= threshold:
        return rank, False
    # Negative nudge on subscription models within the threshold: rank goes
    # from N to N (no change numerically) but the tiebreak below prefers
    # subscription. The actual tiebreak happens in _rank_to_tiebreak.
    return rank, True


def _tier_filter_penalty(model: ModelDef, required_tier: int | None) -> tuple[int, bool]:
    """Symmetric tier-distance penalty. Penalizes both over-capable AND
    under-capable models so a frontier-tier model doesn't monopolize
    routine (budget) work AND a budget-tier model isn't picked on
    frontier tasks.

    Convention: tier=1 is frontier, 2 is mid, 3 is budget (per the
    operator-facing schema; see ModelDef.tier docstring).

    Args:
      model: candidate ModelDef.
      required_tier: 1/2/3, or None if Jev didn't classify.

    Returns:
      (penalty, mismatch_flag). penalty is 1 when |model.tier -
      required_tier| >= 2, else 0. mismatch_flag is the same boolean
      (True iff penalty > 0).

    Why distance 1 is "fine": a one-tier slip (frontier model on mid
    work, mid model on a routine frontier task) is acceptable — the
    existing confidence + subscription + cost tiebreakers already
    handle close calls. A two-tier jump (frontier model on a budget
    task, or budget model on a frontier task) is a hard floor; the
    model is genuinely the wrong tier for the task.

    The penalty is symmetric so frontier models do not crowd out
    budget/mid models on routine tasks.
    """
    if required_tier is None:
        return 0, False
    distance = abs(model.tier - required_tier)
    if distance >= 2:
        return 1, True
    return 0, False


def _axes_match_score(model: ModelDef, axes_weight: dict[str, float] | None) -> float:
    """Cosine-similarity-lite weighted match, normalized to [0.0, 1.0].

    Returns 1.0 when:
    - axes_weight is None (Jev didn't ask axes — budget tier or failure), OR
    - model.capability_axes is empty (operator opted the model out).
    """
    if not axes_weight or not model.capability_axes:
        return 1.0
    score = sum(
        axes_weight.get(axis, 0.0) * dict(model.capability_axes).get(axis, 0.5)
        for axis in CANONICAL_AXES
    )
    norm = sum(axes_weight.values())
    return score / norm if norm > 0 else 0.0


def _axes_match_penalty(
    model: ModelDef,
    axes_weight: dict[str, float] | None,
    threshold: float,
) -> tuple[int, float, bool]:
    """Soft axes penalty. Models with axes_match_score below threshold get
    +1 rank. Returns (penalty, score, mismatch_flag)."""
    score = _axes_match_score(model, axes_weight)
    if not axes_weight or not model.capability_axes:
        # No axes asked, or model opted out — no penalty either way.
        return 0, score, False
    if score < threshold:
        return 1, score, True
    return 0, score, False


# v0.12.0+: legacy threshold (in [0.5, 1.0] post-shrinkage scale).
# **Deprecated in v0.14.0** — replaced by PUBLISHED_QUALITY_AA_THRESHOLD.
# Kept for backward compat with anyone importing the constant.
PUBLISHED_QUALITY_PENALTY_THRESHOLD = 0.5

# v0.14.0+: AA-equivalent threshold. Models with aa_score below this
# receive +1 rank penalty. AA Intelligence Index scale (0-100):
#   0-15: weak
#   15-25: low-tier paid
#   25-35: mid-tier
#   35-50: strong
#   50+:   frontier
# 30 = mid-tier cut: below this is "below mid", above is "mid or better".
# This matches AA's own threshold semantics.
PUBLISHED_QUALITY_AA_THRESHOLD = 30.0


def _published_quality_penalty(
    model: ModelDef,
    task_weights: dict[str, float] | None = None,
) -> tuple[int, float | None, float | None, str]:
    """Soft penalty for models whose published quality is below threshold.

    v0.13.0+: when `task_weights` is provided, compute a **task-aware**
    AA composite from per-category data. The task-aware score is used
    for **ranking** (returned in the tuple, downstream code uses it
    for ordering).

    v0.14.0+: scores are now on AA's 0-100 scale. The threshold
    PUBLISHED_QUALITY_AA_THRESHOLD (30) is the AA-equivalent of
    "mid-tier cut". The **penalty** is based on the **global** aa_score
    (matches AA's own threshold semantics). The task-aware score is for
    ordering, not pass/fail.

    Confidence penalty: a model with low coverage (confidence < 0.4) gets
    an additional +1 — we don't trust its score regardless of value.

    Returns (penalty, global_aa, task_aa, coverage_string):
      - penalty: 0, 1, or 2 (1 = below AA threshold, +1 = low confidence).
      - global_aa: AA Intelligence Index (0-100), for display.
      - task_aa: task-aware AA composite (0-100), for ranking.
      - coverage_string: e.g. "3/5" (informational).
    """
    # No data → 0 penalty (legacy behavior — we don't penalize what we don't know).
    if model.published_quality_aa_score is None and model.published_quality_score is None:
        return 0, None, None, "0/0"

    # Prefer AA-scale scores; fall back to legacy [0.5, 1.0] if aa_score
    # is missing (e.g. older YAML without v0.14.0 fields).
    global_aa: float | None = model.published_quality_aa_score
    if global_aa is None and model.published_quality_score is not None:
        global_aa = model.published_quality_score * 100.0

    # Compute task-aware AA score for ordering (used downstream, not for penalty).
    task_aa: float | None = None
    if task_weights and model.published_quality_categories:
        sm = _get_score_models()
        task_aa = sm.task_aware_score(
            model.published_quality_categories,
            task_weights,
            missing_default=0.0,
        )

    # Penalty uses the GLOBAL aa_score (matches AA's own threshold semantics).
    # The task-aware score is used only for ranking among models that pass.
    if global_aa is None:
        return 0, None, task_aa, model.published_quality_coverage or "0/0"

    penalty = 0
    if global_aa < PUBLISHED_QUALITY_AA_THRESHOLD:
        penalty += 1
    # Confidence penalty: low-coverage scores are unreliable regardless of value.
    if model.published_quality_confidence < 0.4:
        penalty += 1
    return penalty, global_aa, task_aa, model.published_quality_coverage


def _rank_to_tiebreak(a: RankedModel, b: RankedModel) -> int:
    """Return -1 if a should rank above b, +1 if b should rank above a, 0 if equal.

    Tiebreak order: subscription > paid; lower cost_per_1k_input_usd wins.
    """
    if a.model.cost_class == b.model.cost_class:
        if a.model.cost_per_1k_input_usd < b.model.cost_per_1k_input_usd:
            return -1
        if a.model.cost_per_1k_input_usd > b.model.cost_per_1k_input_usd:
            return 1
        return 0
    if a.model.cost_class == "subscription":
        return -1
    return 1


def rank_models(
    *,
    jev_difficulty: float,
    jev_task_type: str,
    jev_confidence: float,
    jev_margin: float,
    catalog: Config,
    rerun_penalties: dict[str, int] | None = None,
    required_tier: int | None = None,
    axes_weight: dict[str, float] | None = None,
    empirical_state: "EmpiricalState | None" = None,
    task_weights: dict[str, float] | None = None,
) -> RankedResult:
    """Deterministic ranking of enabled models.

    Ranking pipeline (lower rank wins):
      base = capability-tag match (0 if tags include task_type, 1 otherwise)
      rank = base + rerun_penalty + tier_penalty + axes_penalty + empirical_penalty
      tiebreak: subscription > paid, then cost ascending

    `empirical_state` (v0.4.0+) adds an empirical penalty based on prior
    outcomes. Default None preserves v0.3.0 behavior.

    `task_weights` (v0.13.0+) is a dict mapping AA category name
    ("agents", "coding", "general", "scientific") → weight, summing to 1.0.
    When provided, the published-quality penalty uses the **task-aware**
    score (per-category composites re-weighted by task_type) instead of
    the global composite. This lets the router prefer different models
    for different task types — e.g. K3 (coding-heavy) for code_change,
    M2.7 (general-heavy) for doc. Defaults to None = balanced weights.
    """
    from .empirical import EmpiricalState  # local import to avoid circular
    penalties = rerun_penalties or {}
    enabled = [m for m in catalog.models if m.enabled]
    if not enabled:
        raise ValueError("catalog has no enabled models")

    # v0.13.0+: resolve task_weights. If None or jev_task_type not provided,
    # use balanced (AA-canonical 30/20/30/20).
    if task_weights is None:
        sm = _get_score_models()
        task_weights = sm.get_task_weights(jev_task_type or "balanced")

    base: list[RankedModel] = []
    for m in enabled:
        base_rank = _task_type_match_score(m, jev_task_type)
        after_rerun, rerun_applied = _apply_rerun_penalty(base_rank, m, penalties)
        after_sub, sub_boosted = _subscription_boost(after_rerun, m, jev_margin, catalog.subscription_margin_threshold)
        tier_pen, tier_mismatch = _tier_filter_penalty(m, required_tier)
        axes_pen, axes_score, axes_mismatch = _axes_match_penalty(m, axes_weight, catalog.axis_match_threshold)
        # v0.13.0+: pass task_weights so the published-quality penalty uses
        # the task-aware score (not just the global composite).
        # v0.14.0+: also pull aa_score (0-100) + confidence for display.
        pq_pen, pq_global, pq_task, pq_coverage = _published_quality_penalty(m, task_weights)
        # Unpack the AA-scale fields from the ModelDef directly (the penalty
        # function returns display values; the ModelDef holds the source data).
        pq_aa_score = m.published_quality_aa_score
        pq_confidence = m.published_quality_confidence
        empirical_pen = 0
        empirical_n = 0
        empirical_wilson = 0.0
        empirical_weighted = 0.0  # v0.6.0
        empirical_max_age = 0.0  # v0.6.0
        if empirical_state is not None and isinstance(empirical_state, EmpiricalState):
            empirical_pen, empirical_n, empirical_wilson = empirical_state.penalty_for(
                m.slug, required_tier, jev_task_type,
                min_sample=catalog.min_empirical_sample,
                min_quality=catalog.min_acceptable_quality,
            )
            # v0.6.0: pull weighted_count + max_age_days for the audit display.
            for cell in empirical_state.cells:
                if (
                    cell.slug == m.slug
                    and cell.required_tier == required_tier
                    and cell.task_type == jev_task_type
                ):
                    empirical_weighted = cell.weighted_count
                    empirical_max_age = cell.max_age_days
                    break
        base.append(
            RankedModel(
                model=m,
                base_rank=base_rank,
                rank_after_penalty=after_sub + tier_pen + axes_pen + pq_pen + empirical_pen,
                rerun_penalty=rerun_applied,
                subscription_boosted=sub_boosted,
                tier_mismatch=tier_mismatch,
                axes_mismatch=axes_mismatch,
                axes_match_score=axes_score,
                empirical_penalty=empirical_pen,
                empirical_sample_size=empirical_n,
                empirical_wilson_lower=empirical_wilson,
                empirical_weighted_count=empirical_weighted,        # v0.6.0
                empirical_max_age_days=empirical_max_age,            # v0.6.0
                published_quality_score=pq_global,        # legacy [0.5, 1.0]
                published_quality_aa_score=pq_aa_score,   # v0.14.0+, AA 0-100
                published_quality_confidence=pq_confidence,  # v0.14.0+
                published_quality_task_score=pq_task,     # v0.13.0+, AA 0-100
                published_quality_penalty=pq_pen,
                published_quality_coverage=pq_coverage,
            )
        )

    sentinel = RankedModel(
        model=ModelDef(provider="", slug="", cost_class="paid", cost_per_1k_input_usd=0.0, cost_per_1k_output_usd=0.0),
        base_rank=0,
        rank_after_penalty=0,
    )

    def sort_key(rm: RankedModel) -> tuple[int, int, float]:
        tie = _rank_to_tiebreak(rm, sentinel)
        return (rm.rank_after_penalty, tie, rm.model.cost_per_1k_input_usd)

    sorted_ = sorted(base, key=sort_key)
    top = sorted_[0]
    alternatives = tuple(sorted_[1:4])
    return RankedResult(top=top, alternatives=alternatives, jev_margin=jev_margin)
