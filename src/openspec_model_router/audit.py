"""Routing audit: explain WHY a past routing decision was made.

Pure deterministic replay: read the JSONL entry by decision_id, call
`policy.rank_models` against the Jev inputs that produced it, surface
a per-candidate score breakdown. No Jev call. No log write. No state
mutation.

v0.3.0 — add-routing-audit-tool change.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .config import Config
from .log import find_by_decision_id
from .policy import rank_models


@dataclass(frozen=True)
class ScoreBreakdown:
    """The numeric decomposition of one model's rank in a routing decision."""

    model: str
    provider: str
    cost_class: str
    capability_tag_match: bool
    base_rank: int
    rerun_penalty: int
    tier_penalty: int
    axes_penalty: int
    subscription_boosted: bool
    final_rank: int
    axes_match_score: float
    tier_eligible: bool
    tier_mismatch: bool
    axes_mismatch: bool
    empirical_penalty: int = 0  # v0.4.0
    empirical_sample_size: int = 0  # v0.4.0
    empirical_wilson_lower: float = 0.0  # v0.4.0
    empirical_weighted_count: float = 0.0  # v0.6.0
    empirical_max_age_days: float = 0.0  # v0.6.0
    pairwise_score: float = 0.0  # v0.8.0 — bonus from Jev pairwise (0.0 when not invoked)
    pairwise_winner_slug: str | None = None  # v0.8.0
    chosen: bool = False
    # v0.14.0+ (add-subscription-utilization-gate): True when a model
    # was excluded from candidates by the quota check. Only one of
    # `utilization_blocked` and `chosen` is True for any given entry
    # in practice — blocked models don't appear in `breakdown` lists
    # that drive `chosen`, but `AuditResult.notes` may still mention
    # them.
    utilization_blocked: bool = False
    utilization_snapshot: dict | None = None  # JSON-friendly form of UtilSnapshot


@dataclass(frozen=True)
class AuditResult:
    change_id: str
    task_id: str
    decision_id: str
    ts: str | None
    winning_model: str
    winning_provider: str
    policy_version: str
    breakdown: list[ScoreBreakdown]
    jev_inputs: dict[str, Any]
    notes: list[str] = field(default_factory=list)


class AuditError(Exception):
    """Raised when an audit cannot be constructed (unknown decision_id etc)."""


def _extract_jev_inputs(entry: dict[str, Any]) -> dict[str, Any]:
    """Pull Jev-shaped fields from a log entry. Falls back to None where missing."""
    return {
        "task_type": entry.get("jev_task_type") or "",
        "task_type_warning": entry.get("jev_task_type_warning"),
        "difficulty": entry.get("jev_difficulty"),
        "confidence": entry.get("jev_confidence"),
        "margin": entry.get("jev_margin"),
        "required_tier": entry.get("jev_required_tier"),
        "axes_scores": entry.get("jev_axes_scores"),
        "weight_score": entry.get("jev_weight_score"),
    }


def _build_axes_weight(
    jev_inputs: dict[str, Any],
    catalog: Config,
) -> dict[str, Any] | None:
    """If the entry recorded axes_scores, derive an axes_weight from them.

    Otherwise, return None (no axes questions were asked; budget-tier-style
    classification or pre-axes deployment).
    """
    scores = jev_inputs.get("axes_scores")
    if not scores:
        return None
    return dict(scores)


def _extract_prior_outcome_penalties(
    change_id: str,
    decision_id: str,
    log_dir: Path | None,
) -> dict[str, int]:
    """Reproduce the rerun_penalties dict the original router call would have used.

    It scans the same change's log for `outcome: success-after-retry`
    entries that happened BEFORE the decision being explained.

    If the entry cannot be located (e.g. legacy log without ts ordering),
    this is silently empty — the audit returns base ranks only.
    """
    try:
        from .log import load_entries
        prior = load_entries(change_id, log_dir=log_dir)
    except Exception:
        return {}
    if not prior:
        return {}
    # Find the target entry's index
    target_idx = None
    for i, e in enumerate(prior):
        if e.get("decision_id") == decision_id:
            target_idx = i
            break
    if target_idx is None:
        return {}
    penalties: dict[str, int] = {}
    for i in range(target_idx):
        e = prior[i]
        outcome_obj = e.get("outcome")
        if not outcome_obj:
            continue
        outcome = outcome_obj.get("outcome") if isinstance(outcome_obj, dict) else outcome_obj
        if outcome == "success-after-retry":
            slug = e.get("model")
            if slug:
                penalties[slug] = penalties.get(slug, 0) + 1
    return penalties


def _breakdown_from_ranker(
    chosen_slug: str,
    catalog: Config,
    *,
    jev_inputs: dict[str, Any],
    rerun_penalties: dict[str, int],
    prior_outcome_penalties: dict[str, int],
    empirical_state: "EmpiricalState | None" = None,
) -> tuple[list[ScoreBreakdown], list[str]]:
    """Call rank_models with the same inputs the original router used,
    produce a breakdown of every candidate. The `chosen_slug` argument
    marks exactly one model with chosen=True.
    """
    notes: list[str] = []
    task_type = jev_inputs.get("task_type") or "code_change"
    if task_type not in catalog.task_type_labels:
        notes.append(
            f"task_type {task_type!r} not in catalog.task_type_labels; "
            f"ranker may treat as 'code_change'"
        )
    difficulty_raw = jev_inputs.get("difficulty")
    try:
        jev_difficulty_score = float(difficulty_raw) if difficulty_raw is not None else 0.0
    except (TypeError, ValueError):
        jev_difficulty_score = 0.0
        notes.append(f"jev_difficulty {difficulty_raw!r} unparseable; defaulted to 0.0")
    jev_confidence = float(jev_inputs.get("confidence") or 0.0)
    jev_margin = float(jev_inputs.get("margin") or 0.0)
    required_tier_raw = jev_inputs.get("required_tier")
    try:
        required_tier = int(required_tier_raw) if required_tier_raw is not None else None
    except (TypeError, ValueError):
        required_tier = None
        notes.append(f"required_tier {required_tier_raw!r} unparseable; tier filter disabled")
    axes_weight = _build_axes_weight(jev_inputs, catalog)
    # Merge log-derived prior outcomes with whatever caller passed
    merged_rerun = dict(rerun_penalties)
    for slug, n in prior_outcome_penalties.items():
        merged_rerun[slug] = merged_rerun.get(slug, 0) + n

    ranked = rank_models(
        jev_difficulty=jev_difficulty_score,
        jev_task_type=task_type,
        jev_confidence=jev_confidence,
        jev_margin=jev_margin,
        catalog=catalog,
        rerun_penalties=merged_rerun,
        required_tier=required_tier,
        axes_weight=axes_weight,
        empirical_state=empirical_state,  # v0.4.0
    )

    breakdown: list[ScoreBreakdown] = []
    for rm in (ranked.top, *ranked.alternatives):
        breakdown.append(
            ScoreBreakdown(
                model=rm.model.slug,
                provider=rm.model.provider,
                cost_class=rm.model.cost_class,
                capability_tag_match=(rm.base_rank == 0),
                base_rank=rm.base_rank,
                rerun_penalty=rm.rerun_penalty,
                tier_penalty=1 if rm.tier_mismatch else 0,
                axes_penalty=1 if rm.axes_mismatch else 0,
                subscription_boosted=rm.subscription_boosted,
                final_rank=rm.rank_after_penalty,
                axes_match_score=rm.axes_match_score,
                tier_eligible=not rm.tier_mismatch,
                tier_mismatch=rm.tier_mismatch,
                axes_mismatch=rm.axes_mismatch,
                empirical_penalty=rm.empirical_penalty,
                empirical_sample_size=rm.empirical_sample_size,
                empirical_wilson_lower=rm.empirical_wilson_lower,
                empirical_weighted_count=rm.empirical_weighted_count,  # v0.6.0
                empirical_max_age_days=rm.empirical_max_age_days,      # v0.6.0
                pairwise_score=rm.pairwise_score,                       # v0.8.0
                chosen=(rm.model.slug == chosen_slug),
            )
        )
    return breakdown, notes


def explain(
    *,
    change_id: str,
    decision_id: str,
    catalog: Config,
    log_dir: Path | None = None,
) -> AuditResult:
    """Read the log entry for `decision_id` and reconstruct the score breakdown.

    The audit re-runs the policy pipeline with the Jev inputs that
    produced the decision. It does NOT call Jev (no extra cost) and
    does NOT mutate state.

    Raises AuditError for unknown decision_id.
    """
    entry = find_by_decision_id(change_id, decision_id, log_dir=log_dir)
    if entry is None:
        raise AuditError(
            f"unknown_decision_id: {decision_id!r} (change {change_id!r}, log_dir={log_dir})"
        )

    notes: list[str] = []
    if entry.get("error"):
        notes.append(f"original routing failed: {entry.get('error')!r}")

    # Pre-axes compatibility: detect missing post-v0.2.0 fields
    if "jev_required_tier" not in entry:
        notes.append(
            "decision pre-dates tier support; tier filter and axes match unavailable"
        )
    notes.append(
        "config may have changed since the decision was made; "
        "audit uses current catalog"
    )

    # v0.14.0+ (add-utilization-blocked-snapshots-on-winner): when the
    # gate excluded one or more subscription models from the candidate
    # set, surface a single Notes line listing them with their ratio
    # and reset time. Operator reads the rendered audit and instantly
    # sees why a cheaper/subscription model wasn't picked.
    blocked = entry.get("utilization_blocked") or []
    if blocked:
        n = len(blocked)
        rows = [
            f"{s.get('slug', '?')}@{float(s.get('used_ratio', 0.0))*100:.1f}%"
            f" (resets {s.get('reset_time') or 'unknown'})"
            for s in blocked
        ]
        notes.append(
            f"utilization_blocked: {n} model{'s' if n != 1 else ''} excluded — "
            + ", ".join(rows)
        )

    jev_inputs = _extract_jev_inputs(entry)
    if jev_inputs.get("task_type_warning"):
        notes.append(
            f"original Jev returned unknown task_type_choice: "
            f"{jev_inputs['task_type_warning']!r}"
        )

    rerun_penalties = _extract_prior_outcome_penalties(change_id, decision_id, log_dir)

    # v0.4.0: load empirical state for the audit. If the log has
    # entries with recorded outcomes, the audit reflects the empirical
    # penalty the router would have applied at the time.
    empirical_state = None
    try:
        from .empirical import load_empirical_state
        empirical_state = load_empirical_state(
            change_id=change_id, log_dir=log_dir,
            min_empirical_sample=catalog.min_empirical_sample,
            min_acceptable_quality=catalog.min_acceptable_quality,
            valid_task_types=tuple(catalog.task_type_labels),
        )
        if empirical_state and (
            empirical_state.skipped_no_required_tier > 0
            or empirical_state.skipped_invalid_tier > 0
            or empirical_state.skipped_invalid_task_type > 0
            or empirical_state.skipped_no_outcome > 0
        ):
            parts = []
            if empirical_state.skipped_no_required_tier:
                parts.append(f"{empirical_state.skipped_no_required_tier} legacy entries skipped: missing jev_required_tier")
            if empirical_state.skipped_invalid_tier:
                parts.append(f"{empirical_state.skipped_invalid_tier} skipped: invalid jev_required_tier")
            if empirical_state.skipped_invalid_task_type:
                parts.append(f"{empirical_state.skipped_invalid_task_type} skipped: unknown task_type")
            if empirical_state.skipped_no_outcome:
                parts.append(f"{empirical_state.skipped_no_outcome} entries skipped: no outcome recorded")
            notes.extend(parts)
    except Exception:
        empirical_state = None

    breakdown, breakdown_notes = _breakdown_from_ranker(
        chosen_slug=entry.get("model", ""),
        catalog=catalog,
        jev_inputs=jev_inputs,
        rerun_penalties=rerun_penalties,
        prior_outcome_penalties={},  # already merged in via extract helper
        empirical_state=empirical_state,
    )
    notes.extend(breakdown_notes)

    return AuditResult(
        change_id=entry.get("change_id", change_id),
        task_id=entry.get("task_id", ""),
        decision_id=entry.get("decision_id", decision_id),
        ts=entry.get("ts"),
        winning_model=entry.get("model", ""),
        winning_provider=entry.get("provider", ""),
        policy_version=entry.get("policy_version", "?"),
        breakdown=breakdown,
        jev_inputs=jev_inputs,
        notes=notes,
    )


def render_audit_text(audit: AuditResult) -> str:
    """Human-readable audit rendering for the CLI explain subcommand."""
    lines: list[str] = []
    lines.append(
        f"Decision {audit.decision_id} in change {audit.change_id!r}"
    )
    if audit.task_id:
        lines.append(f"Task: {audit.task_id}")
    lines.append("")
    lines.append(
        f"Won by: {audit.winning_model} ({audit.winning_provider}, "
        f"cost_class={_find_cost_class(audit)})"
    )
    lines.append(f"Final rank: {_find_final_rank(audit)}")
    lines.append(f"Policy version: {audit.policy_version}")
    if audit.ts:
        lines.append(f"Logged at: {audit.ts}")
    lines.append("")

    lines.append("Jev inputs:")
    for k, v in audit.jev_inputs.items():
        if v is None or v == "":
            continue
        lines.append(f"  {k}: {v}")
    lines.append("")

    lines.append("Score breakdown (sorted by final_rank):")
    for b in audit.breakdown:
        marker = "✓" if b.chosen else " "
        flags = []
        if not b.tier_eligible:
            flags.append("TIER_FILTERED")
        if b.axes_mismatch:
            flags.append("axes_mismatch")
        if b.subscription_boosted:
            flags.append("sub_boosted")
        if b.empirical_penalty:
            flags.append(f"empirical_pen (n={b.empirical_sample_size}, w={b.empirical_wilson_lower:.2f})")
        if b.utilization_blocked:
            flags.append("utilization_blocked")
        flag_str = "  " + ", ".join(flags) if flags else ""
        lines.append(
            f"  {marker} {b.model:30s} rank={b.final_rank} "
            f"base={b.base_rank} rerun=+{b.rerun_penalty} "
            f"tier=+{b.tier_penalty} axes=+{b.axes_penalty} "
            f"empirical=+{b.empirical_penalty}"
            f"  axes_match={b.axes_match_score:.2f}"
            f"  empirical_n={b.empirical_sample_size}{flag_str}"
        )
        if b.utilization_blocked and b.utilization_snapshot:
            snap = b.utilization_snapshot
            rt = snap.get("reset_time") or "unknown"
            err = f" ({snap['error']})" if snap.get("error") else ""
            lines.append(
                f"        [utilization-blocked] {snap.get('used_ratio', 0.0)*100:.1f}% of 5h window, "
                f"resets {rt}{err}"
            )
    lines.append("")

    if audit.notes:
        lines.append("Notes:")
        for n in audit.notes:
            lines.append(f"  - {n}")
    return "\n".join(lines)


def _find_cost_class(audit: AuditResult) -> str:
    for b in audit.breakdown:
        if b.chosen:
            return b.cost_class
    return "?"


def _find_final_rank(audit: AuditResult) -> int:
    for b in audit.breakdown:
        if b.chosen:
            return b.final_rank
    return -1


def audit_to_dict(audit: AuditResult) -> dict[str, Any]:
    """JSON-serializable view of an AuditResult."""
    return {
        "change_id": audit.change_id,
        "task_id": audit.task_id,
        "decision_id": audit.decision_id,
        "ts": audit.ts,
        "winning_model": audit.winning_model,
        "winning_provider": audit.winning_provider,
        "policy_version": audit.policy_version,
        "breakdown": [asdict(b) for b in audit.breakdown],
        "jev_inputs": audit.jev_inputs,
        "notes": audit.notes,
    }
