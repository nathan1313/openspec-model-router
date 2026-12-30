"""Routing core: one Jev call per task, deterministic policy, idempotent append."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Any

from . import jev_client, log
from .config import Config
from .log import LogWriteError
from .policy import rank_models, RankedModel, RankedResult
from .utilization import (
    UTILIZATION_CHECK_PROVIDERS,
    UtilizationCache,
    fetch_for_utilization_check,
    is_model_under_threshold,
)

# Re-export so callers can import either router.LogWriteError or log.LogWriteError.
__all__ = ["RouteResult", "RouterError", "InvalidTaskError", "LogWriteError",
           "NoSubscriptionModelError", "SubscriptionExhaustedError",
           "route_task", "route_task_with_context", "explain"]


@dataclass
class RouteResult:
    decision_id: str
    model: str
    provider: str
    reasoning: str
    jev_difficulty: str
    jev_task_type: str
    jev_confidence: float
    jev_margin: float
    alternatives: list[dict[str, Any]]
    cost_class: str
    estimated_cost_usd: float
    warnings: list[str] = None  # type: ignore[assignment]
    context_used: bool = False
    outcome: str = "ok"  # S4: "log_write_failed" when persistence failed
    # v0.14.0+ (add-utilization-blocked-snapshots-on-winner): list of
    # dicts (JSON-friendly) for every subscription model excluded by
    # the utilization gate. Empty list when nothing was blocked.
    # Each dict has keys: provider, slug, used_ratio, reset_time (ISO
    # string or null), error (string or null).
    utilization_blocked: list[dict[str, Any]] = field(default_factory=list)
    jev_required_tier: int | None = None  # add-capability-matching: 1-3, None on Jev failure
    jev_axes_scores: dict[str, float] | None = None  # add-capability-matching: frontier only
    jev_weight_score: str | None = None  # add-capability-matching: "budget"|"mid"|"frontier"|"unknown"
    pairwise_winner: str | None = None  # v0.8.0 — Jev's pick from top-3
    pairwise_probabilities: dict[str, float] | None = None  # v0.8.0 — distribution over top-3


class RouterError(Exception):
    """Raised for invalid inputs that the caller should fix."""


class InvalidTaskError(RouterError):
    """One of change_id / task_id / task_title / task_description was empty or non-string."""


class NoSubscriptionModelError(InvalidTaskError):
    """subscription_only=True but no subscription model fits this task's constraints.

    Raised when the flag is set and either:
    - the catalog has no enabled subscription models, OR
    - all subscription models are filtered out by tier / enabled rules, OR
    - Jev failed AND the default_model is paid."""


class SubscriptionExhaustedError(InvalidTaskError):
    """subscription_only=True AND every candidate subscription model is over
    its 5-hour quota threshold (>= 98%) per the provider's quota endpoint.

    Carries `blocked: list[UtilSnapshot]` of every snapshot that excluded the
    model and the `tag: str` that came from Jev's task_type classification.
    The router does NOT silently fall back to a paid model or to
    `default_model`. Callers (such as an MCP host or task runner) should
    surface this error to the operator and decide whether to retry without
    `subscription_only=True` or wait for the 5h window to roll.
    """

    def __init__(self, blocked: list, tag: str) -> None:
        self.blocked = list(blocked)
        self.tag = tag
        rows = [
            f"{s.slug}@{s.provider}={s.used_ratio:.1%}"
            + (f",resets={s.reset_time.isoformat()}" if s.reset_time else "")
            for s in self.blocked
        ]
        super().__init__(
            f"subscription_only=True and every subscription model matching "
            f"tag={tag!r} is at/over the 98% quota threshold: " + "; ".join(rows)
        )


def _snapshot_to_dict(snapshot) -> dict:
    """Convert a UtilSnapshot into a JSON-friendly dict.

    Used to surface blocked-model info into RouteResult.utilization_blocked
    and the JSONL log entry. Datetimes serialize to ISO strings; the
    `raw` field on UtilSnapshot is dropped (it can be large and is for
    debug only).
    """
    rt = snapshot.reset_time
    rt_iso = rt.isoformat() if rt is not None else None
    return {
        "provider": snapshot.provider,
        "slug": snapshot.slug,
        "used_ratio": float(snapshot.used_ratio),
        "reset_time": rt_iso,
        "error": snapshot.error,
        "fetched_at": snapshot.fetched_at.isoformat() if snapshot.fetched_at else None,
    }


def _format_blocked_note(blocked: list[dict]) -> str:
    """Build the audit Notes line for one or more blocked snapshots."""
    n = len(blocked)
    rows = []
    for s in blocked:
        pct = s.get("used_ratio", 0.0) * 100
        rt = s.get("reset_time") or "unknown"
        rows.append(f"{s.get('slug', '?')}@{pct:.1f}% (resets {rt})")
    return f"utilization_blocked: {n} model{'s' if n != 1 else ''} excluded — " + ", ".join(rows)


def _validate_inputs(change_id: Any, task_id: Any, task_title: Any, task_description: Any) -> None:
    for name, val in (("change_id", change_id), ("task_id", task_id),
                       ("task_title", task_title), ("task_description", task_description)):
        if not isinstance(val, str) or not val.strip():
            raise InvalidTaskError(f"invalid_{name}: must be a non-empty string, got {val!r}")


def _estimate_cost_usd(task_title: str, task_description: str, model) -> float:
    chars = len((task_title or "") + (task_description or ""))
    est_tokens = max(1, chars // 4)
    if model.cost_class == "subscription":
        return 0.0
    return est_tokens * (model.cost_per_1k_input_usd / 1000.0)


def _map_tier_score_to_tier(score: float, n_levels: int) -> int:
    """Map Jev's score (0..n_levels-1) to a tier (1..3) where 1=frontier, 3=budget.

    When n_levels == 3 (default): score=0 -> tier=3 (budget), score=1 -> tier=2 (mid),
    score=2 -> tier=1 (frontier). Higher score = more capable.
    """
    if n_levels <= 0:
        return 2  # mid
    # Clamp score to [0, n_levels-1].
    score = max(0.0, min(float(score), float(n_levels - 1)))
    # Map score in [0, n-1] to tier in [n, 1], so highest score → tier=1.
    # Use round(score) to snap to the nearest level (or floor).
    idx = int(round(score))
    return (n_levels - idx)


def _build_jev_state(change_id: str, task_id: str, task_title: str, task_description: str,
                     project_context: str | None, prior_entries: list[dict[str, Any]]) -> str:
    parts = [
        f"change_id: {change_id}",
        f"task_id: {task_id}",
        f"task_title: {task_title}",
        f"task_description: {task_description}",
    ]
    if project_context:
        parts.append(f"context: {project_context}")
    if prior_entries:
        parts.append("prior_decisions:")
        for e in prior_entries[-5:]:
            parts.append(f"  - {e.get('task_id')}: model={e.get('model')}, "
                         f"outcome={e.get('outcome', {}).get('outcome', 'pending')}")
    return "\n".join(parts)


def _format_alternatives(alternatives) -> list[dict[str, Any]]:
    out = []
    for alt in alternatives:
        out.append({
            "model": alt.model.slug,
            "provider": alt.model.provider,
            "cost_class": alt.model.cost_class,
        })
    return out


def route_task(
    *,
    change_id: str,
    task_id: str,
    task_title: str,
    task_description: str,
    catalog: Config,
    api_key: str | None = None,
    project_context: str | None = None,
    log_dir=None,
    jev_evaluate=jev_client.evaluate,
    decision_id: str | None = None,
    subscription_only: bool = False,
    util_api_keys: dict | None = None,    # v0.14.0
    util_cache=None,                      # v0.14.0
) -> RouteResult:
    """Classify one task and return a routing recommendation.

    Behavior:
    - Validates inputs; on bad inputs raises InvalidTaskError (no Jev call, no append).
    - Replays by decision_id if `decision_id` parameter is passed; returns the
      stored response without a new Jev call or new append (B4 fix).
    - On Jev failure after retries, returns default_model with reasoning
      "jev_unavailable" and logs the failure.
    - When `subscription_only=True`, the catalog is filtered to subscription
      models BEFORE ranking; pairwise override is suppressed; Jev-failure
      fallback uses a subscription default. Raises NoSubscriptionModelError
      if no subscription model fits.
    """
    _validate_inputs(change_id, task_id, task_title, task_description)
    return _route_task_impl(
        change_id=change_id,
        task_id=task_id,
        task_title=task_title,
        task_description=task_description,
        catalog=catalog,
        api_key=api_key,
        project_context=project_context,
        log_dir=log_dir,
        jev_evaluate=jev_evaluate,
        decision_id=decision_id,
        client_supplied_id=None,
        prior_entries=None,
        subscription_only=subscription_only,
        util_api_keys=util_api_keys,
        util_cache=util_cache,
    )


def route_task_with_context(
    *,
    change_id: str,
    task_id: str,
    task_title: str,
    task_description: str,
    context: str,
    catalog: Config,
    api_key: str | None = None,
    log_dir=None,
    jev_evaluate=jev_client.evaluate,
    subscription_only: bool = False,
    util_api_keys: dict | None = None,    # v0.14.0
    util_cache=None,                      # v0.14.0
) -> RouteResult:
    _validate_inputs(change_id, task_id, task_title, task_description)
    return _route_task_impl(
        change_id=change_id,
        task_id=task_id,
        task_title=task_title,
        task_description=task_description,
        catalog=catalog,
        api_key=api_key,
        project_context=context,
        log_dir=log_dir,
        jev_evaluate=jev_evaluate,
        decision_id=None,
        client_supplied_id=None,
        prior_entries=None,
        context_used=True,
        subscription_only=subscription_only,
        util_api_keys=util_api_keys,
        util_cache=util_cache,
    )


def _route_task_impl(
    *,
    change_id: str,
    task_id: str,
    task_title: str,
    task_description: str,
    catalog: Config,
    api_key: str | None,
    project_context: str | None,
    log_dir,
    jev_evaluate,
    decision_id: str | None,
    client_supplied_id: str | None,
    prior_entries: list[dict[str, Any]] | None,
    context_used: bool = False,
    subscription_only: bool = False,   # v0.10.0
    util_api_keys: dict[str, str] | None = None,   # v0.14.0 (add-subscription-utilization-gate)
    util_cache: "UtilizationCache | None" = None,
) -> RouteResult:
    """Internal: shared by route_task and route_task_with_context."""
    # S4 fix: invalid input -> clear error, no Jev call, no append.
    _validate_inputs(change_id, task_id, task_title, task_description)

    # v0.10.0 — subscription mode. Filter the catalog to subscription models
    # BEFORE any ranking. If the filtered set is empty, raise immediately
    # (no Jev call, no log append).
    if subscription_only:
        sub_models = tuple(
            m for m in catalog.models if m.enabled and m.cost_class == "subscription"
        )
        if not sub_models:
            raise NoSubscriptionModelError(
                "no_subscription_model_available: "
                "subscription_only=True but Config has no enabled subscription models"
            )
        effective_catalog = replace(catalog, models=sub_models)
    else:
        effective_catalog = catalog

    # Pre-check: when subscription_only=True and we know the Jev-tier requirement
    # ahead of time, ensure the filtered catalog has at least one model that
    # meets it. (rank_models only applies a tier penalty, not a hard filter,
    # so without this pre-check a tier-3-only catalog + Jev-required-tier=1
    # would silently demote all subs and route to a "best of worst" choice.)
    # Since we don't yet know the Jev tier requirement here, defer this check
    # until after the Jev call.

    if prior_entries is None:
        prior_entries = log.load_entries(change_id, log_dir=log_dir)

    decision_id = decision_id or log.make_decision_id()

    # B4 fix: replay by decision_id returns stored response, no new Jev call.
    if client_supplied_id is None:
        existing = log.find_by_decision_id(change_id, decision_id, log_dir=log_dir)
        if existing is not None:
            return _result_from_entry(existing)

    # Build prior rerun penalties. The spec (specs/observability/spec.md
    # "penalty applies on next routing pass") says "subtract 1 from M's base
    # rank before any tiebreaker" — that's the literal wording, but the
    # design intent is a *soft demotion* (the proposal says "soft penalty
    # on the previously chosen model"). We treat the penalty as a positive
    # additive demotion: base_rank + penalty, where penalty accumulates at
    # +1 per prior success-after-retry for that slug within this change.
    rerun_penalties: dict[str, int] = {}
    for entry in prior_entries:
        outcome = entry.get("outcome", {}).get("outcome") if entry.get("outcome") else None
        if outcome == "success-after-retry":
            slug = entry.get("model")
            if slug:
                rerun_penalties[slug] = rerun_penalties.get(slug, 0) + 1

    state = _build_jev_state(change_id, task_id, task_title, task_description, project_context, prior_entries)
    # v0.4.0: load empirical state from prior outcomes (read-only).
    empirical_state = None
    try:
        from .empirical import load_empirical_state
        empirical_state = load_empirical_state(
            change_id=change_id, log_dir=log_dir,
            min_empirical_sample=catalog.min_empirical_sample,
            min_acceptable_quality=catalog.min_acceptable_quality,
            valid_task_types=tuple(catalog.task_type_labels),
            decay_half_life_days=catalog.decay_half_life_days,  # v0.6.0
        )
    except Exception:
        # Read failure -> fall through to v0.3.0 behavior (no penalty).
        empirical_state = None
    # 3-question baseline: difficulty + task_type + required_tier.
    # Adaptive: axis questions added for mid (4) and frontier (7) tiers.
    # We don't yet know required_tier for THIS task — that's what we're asking
    # Jev. So we always send the baseline 3 questions first. If the Jev
    # response says required_tier=1 (frontier), we count it as 7; otherwise the
    # implementation that's calling us can pass `axes_weight` via a second
    # Jev call. For v1, we send 3 questions and treat required_tier as
    # derived from the third answer; the axes_weight (if any) is supplied
    # by the caller of route_task via a separate Jev call OR by repeating the
    # call with a known required_tier.
    # (See design.md add-capability-matching for the rationale on this
    # single-call vs multi-call trade-off.)
    tier_levels = list(catalog.tier_levels)
    if len(tier_levels) < 3:
        # pad so Jev's score->tier-index always maps cleanly
        while len(tier_levels) < 3:
            tier_levels.append(f"level_{len(tier_levels)+1}")
    # Build the candidate set for Jev's pairwise question. We use the
    # effective catalog (filtered when subscription_only=True) so the question
    # is sent in the SAME Jev call as the baseline 3 — adding 0 latency. The
    # router uses only the top-3 portion of the returned distribution.
    enabled_models = [m for m in effective_catalog.models if m.enabled]
    pairwise_criteria = {
        m.slug: (
            f"{m.provider}, tier={m.tier}, cost_class={m.cost_class}"
        )
        for m in enabled_models
    }
    questions = {
        "difficulty": jev_client._build_score(
            "Rate the implementation difficulty of this task.",
            list(catalog.difficulty_levels),
        ),
        "task_type": jev_client._build_choice(
            "Which task type best matches this work?",
            {label: f"task whose primary deliverable is {label}" for label in catalog.task_type_labels},
        ),
        "required_tier": jev_client._build_score(
            "How much model capability does this task require? "
            "`tier_levels=[budget, mid, frontier]` (low-to-high capability). "
            "A low score means the task is undemanding (budget-tier suffices); "
            "a high score means the task needs a frontier-tier model. "
            "Pick the index whose tier best fits the work.",
            tier_levels,
        ),
        # v0.8.0 — pairwise winner over the full enabled catalog. The router
        # uses only the top-3 portion; the rest is discarded.
        "pairwise_winner": jev_client._build_choice(
            "Pick the best model for this task based on the work to be done.",
            pairwise_criteria,
        ),
    }

    try:
        raw = jev_evaluate(
            state,
            questions,
            api_key=api_key,
            model=catalog.jev_model,
        )
    except jev_client.JevError as e:
        # Conservative-on-failure: default_model + log the error.
        # v0.10.0 — when subscription_only=True, only consider subscription
        # defaults. If the operator's default_model is paid and Jev fails,
        # raise rather than silently picking a different model. The operator's
        # intent was "no paid models"; falling back to any sub violates that
        # because they may have chosen the default for a reason.
        if subscription_only:
            fallback = next(
                (m for m in effective_catalog.models
                 if m.slug == catalog.default_model),
                None,
            )
            if fallback is None:
                raise NoSubscriptionModelError(
                    f"no_subscription_model_for_task: "
                    f"default_model={catalog.default_model!r} is paid or disabled "
                    f"and subscription_only=True; Jev unavailable so no reroute possible"
                )
            default_model = fallback
        else:
            default_model = next(
                m for m in catalog.models
                if m.slug == catalog.default_model and m.enabled
            )
        result = RouteResult(
            decision_id=decision_id,
            model=default_model.slug,
            provider=default_model.provider,
            reasoning="jev_unavailable",
            jev_difficulty="",
            jev_task_type="",
            jev_confidence=0.0,
            jev_margin=1.0,
            alternatives=[],
            cost_class=default_model.cost_class,
            estimated_cost_usd=0.0,
            jev_required_tier=2,  # mid default on Jev failure
            jev_axes_scores={},
            jev_weight_score="unknown",
        )
        entry = _entry_from_result(
            result, change_id=change_id, task_id=task_id, task_title=task_title,
            decision_id=decision_id, client_supplied_id=client_supplied_id,
            error=str(e),
            subscription_only=subscription_only,   # v0.10.0
        )
        try:
            log.append_decision(entry, change_id=change_id, log_dir=log_dir)
        except OSError:
            pass
        return result

    answers = raw.get("answers", {})
    diff_raw = answers.get("difficulty", {})
    type_raw = answers.get("task_type", {})
    tier_raw = answers.get("required_tier", {})

    jev_difficulty_score = float(diff_raw.get("score", 0.0))
    jev_task_type = str(type_raw.get("choice", "code_change"))
    jev_confidence = float(type_raw.get("confidence", 0.0))
    probabilities = type_raw.get("probabilities", {}) or {}
    sorted_probs = sorted(probabilities.values(), reverse=True)
    jev_margin = (sorted_probs[0] - sorted_probs[1]) if len(sorted_probs) >= 2 else (sorted_probs[0] if sorted_probs else 0.0)

    # Map tier score to required_tier 1-3.
    # tier_levels is ordered budget->frontier in our default, so index 0 = budget,
    # index 2 = frontier. Reverse the mapping so score=2 → tier=1 (frontier).
    tier_score = float(tier_raw.get("score", 0.0))
    jev_required_tier = _map_tier_score_to_tier(tier_score, len(catalog.tier_levels))

    # v0.10.0 — when subscription_only=True and Jev says the task needs a tier
    # that no subscription model in the catalog can meet, raise rather than
    # silently demoting. Without this check, the operator's "no paid models"
    # promise gets violated by a demoted fallback.
    if subscription_only:
        eligible_subs = [m for m in effective_catalog.models if m.tier <= jev_required_tier]
        if not eligible_subs:
            raise NoSubscriptionModelError(
                f"no_subscription_model_for_task: "
                f"Jev required tier={jev_required_tier} but no subscription model in catalog "
                f"meets that tier (all are tier>{jev_required_tier})"
            )

    # S4 fix: unknown task_type_choice falls back to "code_change" with a warning.
    jev_task_type_warning: str | None = None
    if jev_task_type not in catalog.task_type_labels:
        jev_task_type_warning = jev_task_type
        jev_task_type = "code_change"

    # v0.14.0 (add-subscription-utilization-gate): consult provider quota
    # endpoints for subscription models flagged with `utilization_check`.
    # Models over the 98% utilization threshold are filtered out before
    # rank_models runs. When subscription_only=True and every model is
    # blocked, raise SubscriptionExhaustedError rather than silently falling
    # back to a paid model.
    import os as _os
    api_keys_for_util: dict[str, str] = dict(util_api_keys or {})
    if "kimi" not in api_keys_for_util and _os.environ.get("KIMI_API_KEY"):
        api_keys_for_util["kimi"] = _os.environ["KIMI_API_KEY"]
    if "minimax" not in api_keys_for_util and _os.environ.get("MINIMAX_API_KEY"):
        api_keys_for_util["minimax"] = _os.environ["MINIMAX_API_KEY"]
    _util_cache = util_cache if util_cache is not None else UtilizationCache()
    blocked_snapshots: dict[str, Any] = {}  # slug -> UtilSnapshot, debug-only
    if any(m.utilization_check for m in effective_catalog.models):
        from datetime import datetime as _dt, timezone as _tz
        fetch_now = _dt.now(_tz.utc)
        kept_models = []
        for m in effective_catalog.models:
            if not m.utilization_check:
                kept_models.append(m)
                continue
            provider_key, _ = UTILIZATION_CHECK_PROVIDERS[m.utilization_check]
            snapshot = _util_cache.get_or_fetch(
                slug=m.slug,
                provider=provider_key,
                fetch_fn=lambda ck=m.utilization_check, sl=m.slug: fetch_for_utilization_check(  # noqa: E731
                    utilization_check=ck, api_keys=api_keys_for_util, slug=sl, now=fetch_now,
                ),
                ttl_seconds=m.utilization_throttle_seconds,
            )
            eligible = is_model_under_threshold(snapshot)
            # Fail-closed semantics: HTTP errors count as blocked.
            if snapshot.error is not None and not m.utilization_fail_open:
                eligible = False
            if eligible:
                kept_models.append(m)
            else:
                blocked_snapshots[m.slug] = snapshot
        effective_catalog = replace(effective_catalog, models=tuple(kept_models))
        # Re-check the subscription_only + tag-range guarantee, with the
        # new effective catalog in hand.
        if subscription_only:
            eligible_subs = [m for m in effective_catalog.models
                             if m.enabled and m.tier <= jev_required_tier
                             and m.cost_class == "subscription"]
            if not eligible_subs:
                blocked_for_tag = [s for s in blocked_snapshots.values()]
                raise SubscriptionExhaustedError(
                    blocked=blocked_for_tag, tag=jev_task_type,
                )

    # v1: no axes questions sent (budget-style behavior). axes_weight is None
    # unless an upstream caller supplies it (future API extension).
    ranked = rank_models(
        jev_difficulty=jev_difficulty_score,
        jev_task_type=jev_task_type,
        jev_confidence=jev_confidence,
        jev_margin=jev_margin,
        catalog=effective_catalog,  # v0.10.0: filtered when subscription_only=True
        rerun_penalties=rerun_penalties,
        required_tier=jev_required_tier,
        axes_weight=None,  # v1: single-call; axes scoring deferred to next change
        empirical_state=empirical_state,  # v0.4.0
    )

    # v0.8.0 — Jev pairwise comparison. After initial ranking, re-rank top-3
    # by Jev's explicit pairwise preference. The 4th question was sent in the
    # SAME evaluate() call above (no extra latency).
    #
    # Re-ranking rule: if Jev's top probability (over top-3) is > 0.5 AND
    # `pairwise_weight > 0`, Jev's pick becomes the routing decision. The
    # weighted formula `final = base + pw*prob` is too noisy because base
    # scores have integer gaps; Jev's choice is either honored (binary) or
    # ignored. Config.pairwise_weight = 0.0 disables the override entirely.
    #
    # v0.10.0 — when subscription_only=True, restrict top-3 to subscription
    # models BEFORE applying pairwise. If the filtered set has <2 models,
    # skip pairwise entirely (nothing to compare).
    pairwise_winner_slug: str | None = None
    pairwise_probabilities: dict[str, float] | None = None
    if catalog.pairwise_weight > 0.0:
        # Build the top-3 list (top + up to 2 alternatives).
        top3: list[RankedModel] = [ranked.top, *ranked.alternatives[:2]]
        # v0.10.0 — subscription mode suppresses paid overrides.
        if subscription_only:
            top3 = [rm for rm in top3 if rm.model.cost_class == "subscription"]
        top3_slugs = [rm.model.slug for rm in top3]
        pairwise_raw = answers.get("pairwise_winner", {}) or {}
        if len(top3_slugs) >= 2 and pairwise_raw:
            jev_probs = pairwise_raw.get("probabilities", {}) or {}
            # Filter to slugs that match the top-3 candidates.
            matched = {
                slug: float(p) for slug, p in jev_probs.items() if slug in top3_slugs
            }
            if matched:
                total = sum(matched.values())
                if total > 0:
                    matched = {slug: p / total for slug, p in matched.items()}
                jev_pick = max(matched, key=lambda s: matched[s])
                # Only override if Jev is confident (top prob > 0.5).
                if matched[jev_pick] > 0.5 and jev_pick != ranked.top.model.slug:
                    pairwise_winner_slug = jev_pick
                    # Swap: jev_pick becomes top, current top demotes to alts[0].
                    new_top = next(rm for rm in top3 if rm.model.slug == jev_pick)
                    new_alts: list[RankedModel] = [ranked.top]
                    for rm in top3:
                        if rm.model.slug != jev_pick and rm.model.slug != ranked.top.model.slug:
                            new_alts.append(rm)
                    # Carry over remaining alternatives beyond top-3.
                    remaining_alts = list(ranked.alternatives[2:])
                    ranked = RankedResult(
                        top=new_top,
                        alternatives=tuple(new_alts + remaining_alts),
                        jev_margin=jev_margin,
                    )
                pairwise_probabilities = matched

    top_model = next(m for m in effective_catalog.models if m.slug == ranked.top.model.slug)

    # B3 fix: report cost estimate via the pinned heuristic.
    est_cost = _estimate_cost_usd(task_title, task_description, top_model)

    # Apply rerun_penalty_applied audit field (S4 fix).
    rerun_penalty_applied: list[str] = []
    for alt in (ranked.top, *ranked.alternatives):
        if alt.rerun_penalty:
            rerun_penalty_applied.append(alt.model.slug)

    result = RouteResult(
        decision_id=decision_id,
        model=top_model.slug,
        provider=top_model.provider,
        reasoning="ok",
        jev_difficulty=str(jev_difficulty_score),
        jev_task_type=jev_task_type,
        jev_confidence=jev_confidence,
        jev_margin=jev_margin,
        alternatives=_format_alternatives(ranked.alternatives),
        cost_class=top_model.cost_class,
        estimated_cost_usd=est_cost,
        warnings=[f"jev_returned_unknown_task_type:{jev_task_type_warning}"] if jev_task_type_warning else [],
        context_used=context_used,
        outcome="ok",
        # v0.14.0+ (add-utilization-blocked-snapshots-on-winner): carry
        # the blocked-model snapshots from the gate onto the result so
        # they survive into the JSONL entry and AuditResult.notes.
        utilization_blocked=[
            _snapshot_to_dict(s) for s in blocked_snapshots.values()
        ],
        jev_required_tier=jev_required_tier,
        jev_axes_scores={},  # v1: axes questions not sent (single-call mode)
        jev_weight_score="unknown",
        pairwise_winner=pairwise_winner_slug,  # v0.8.0
        pairwise_probabilities=pairwise_probabilities,  # v0.8.0
    )
    entry = _entry_from_result(
        result, change_id=change_id, task_id=task_id, task_title=task_title,
        decision_id=decision_id, client_supplied_id=client_supplied_id,
        jev_task_type_warning=jev_task_type_warning,
        rerun_penalty_applied=rerun_penalty_applied or None,
        subscription_only=subscription_only,   # v0.10.0
    )
    try:
        log.append_decision(entry, change_id=change_id, log_dir=log_dir)
    except OSError as e:
        # S4 fix: surface log_write_failed to caller without losing the decision.
        result.outcome = "log_write_failed"
        if isinstance(e, LogWriteError):
            raise
        raise LogWriteError(f"failed to persist routing decision to log: {e}") from e
    return result


def _entry_from_result(
    result: RouteResult, *, change_id: str, task_id: str, task_title: str,
    decision_id: str, client_supplied_id: str | None,
    jev_task_type_warning: str | None = None,
    rerun_penalty_applied: list[str] | None = None,
    error: str | None = None,
    subscription_only: bool = False,   # v0.10.0
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "change_id": change_id,
        "task_id": task_id,
        "task_title_excerpt": (task_title or "")[:120],
        "decision_id": decision_id,
        "client_supplied_id": client_supplied_id,
        "model": result.model,
        "provider": result.provider,
        "cost_class": result.cost_class,
        "estimated_cost_usd": result.estimated_cost_usd,
        "jev_difficulty": result.jev_difficulty,
        "jev_task_type": result.jev_task_type,
        "jev_confidence": result.jev_confidence,
        "jev_margin": result.jev_margin,
        "alternatives": result.alternatives,
        "policy_version": "1",
    }
    if jev_task_type_warning is not None:
        entry["jev_task_type_warning"] = jev_task_type_warning
    if rerun_penalty_applied:
        entry["rerun_penalty_applied"] = rerun_penalty_applied
    # add-capability-matching: tier+axes fields (additive, optional on old logs)
    if result.jev_required_tier is not None:
        entry["jev_required_tier"] = result.jev_required_tier
    if result.jev_axes_scores is not None:
        entry["jev_axes_scores"] = result.jev_axes_scores
    entry["jev_weight_score"] = result.jev_weight_score or "unknown"
    # v0.8.0 — pairwise comparison
    if result.pairwise_winner is not None or result.pairwise_probabilities is not None:
        entry["pairwise_invoked"] = True
        if result.pairwise_winner is not None:
            entry["pairwise_winner_slug"] = result.pairwise_winner
        if result.pairwise_probabilities is not None:
            entry["pairwise_probabilities"] = result.pairwise_probabilities
    if error is not None:
        entry["error"] = error
    # v0.10.0 — record the subscription_only flag in the log entry for diagnostics.
    if subscription_only:
        entry["subscription_only"] = True
    # v0.14.0+ (add-utilization-blocked-snapshots-on-winner): persist
    # the structured gate result. Empty list means no models were
    # blocked; we OMIT the key in that case for cleaner historical
    # JSONL shape.
    if result.utilization_blocked:
        entry["utilization_blocked"] = result.utilization_blocked
    return entry


def _result_from_entry(entry: dict[str, Any]) -> RouteResult:
    return RouteResult(
        decision_id=entry["decision_id"],
        model=entry["model"],
        provider=entry["provider"],
        reasoning=("jev_unavailable" if entry.get("error") else "replay"),
        jev_difficulty=entry.get("jev_difficulty", ""),
        jev_task_type=entry.get("jev_task_type", ""),
        jev_confidence=float(entry.get("jev_confidence", 0.0)),
        jev_margin=float(entry.get("jev_margin", 0.0)),
        alternatives=list(entry.get("alternatives", [])),
        cost_class=entry.get("cost_class", "paid"),
        estimated_cost_usd=float(entry.get("estimated_cost_usd", 0.0)),
        warnings=list(entry.get("warnings", [])),
        context_used=bool(entry.get("context_used", False)),
        outcome=entry.get("outcome", "ok"),
        # v0.14.0+ (add-utilization-blocked-snapshots-on-winner):
        # round-trip the field; default to empty for pre-v0.14.0 logs.
        utilization_blocked=list(entry.get("utilization_blocked", [])),
        jev_required_tier=entry.get("jev_required_tier"),
        jev_axes_scores=entry.get("jev_axes_scores"),
        jev_weight_score=entry.get("jev_weight_score"),
        pairwise_winner=entry.get("pairwise_winner_slug"),
        pairwise_probabilities=entry.get("pairwise_probabilities"),
    )
