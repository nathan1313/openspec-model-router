"""v0.9.0 — Empirical axis suggestions (closes bootstrap <-> outcomes loop).

Walks the JSONL log + operator's catalog; for each (slug, task_type)
cell with sufficient samples, emits an AxisSuggestion with a delta
the operator can apply to their `capability_axes` config.

NEVER auto-writes. Pure read-only + render. Operator review required.

Mirrors the v0.5.0 bootstrap pattern: print, don't write.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import Config


# Gates
MIN_EMPIRICAL_SAMPLE_AXES: int = 30
HIGH_SUCCESS_RATE: float = 0.85
LOW_SUCCESS_RATE: float = 0.5
BUMP_UP: float = 0.05
BUMP_DOWN: float = -0.10


@dataclass(frozen=True)
class AxisSuggestion:
    """One (slug, task_type) cell's suggested axis update.

    `delta` is the per-axis bump applied to every axis in
    `current_axes` (clamped to [0.0, 1.0]). The same delta is applied
    to every axis because we don't have per-axis attribution data —
    a successful outcome doesn't tell us which axis was responsible.
    """
    slug: str
    task_type: str
    n: int
    success_count: int
    success_rate: float
    current_axes: dict[str, float]
    suggested_axes: dict[str, float]
    delta: float
    rationale: str

    def to_dict(self) -> dict:
        return {
            "slug": self.slug,
            "task_type": self.task_type,
            "n": self.n,
            "success_count": self.success_count,
            "success_rate": self.success_rate,
            "current_axes": dict(self.current_axes),
            "suggested_axes": dict(self.suggested_axes),
            "delta": self.delta,
            "rationale": self.rationale,
        }


def _is_success(entry: dict) -> bool:
    """Mirror the canonical outcome check used by report.aggregate_calibration."""
    outcome_obj = entry.get("outcome")
    if isinstance(outcome_obj, dict):
        outcome = outcome_obj.get("outcome")
    else:
        outcome = outcome_obj
    return outcome in ("success", "success-after-retry")


def suggest_axis_updates(
    *,
    catalog: "Config",
    entries: list[dict] | None = None,
    change_id: str | None = None,
    log_dir=None,
    since_ts: str | None = None,
    min_sample: int = MIN_EMPIRICAL_SAMPLE_AXES,
    only_slug: str | None = None,
) -> list[AxisSuggestion]:
    """Walk entries and emit AxisSuggestion list.

    Args:
      catalog: the operator's loaded Config (for capability_axes lookup).
      entries: pre-gathered log entries; if None, gather via _gather.
      change_id: optional filter
      log_dir: optional override
      since_ts: optional ISO timestamp filter
      min_sample: threshold below which cells are skipped
      only_slug: if set, restrict suggestions to this slug

    Returns: list of AxisSuggestion sorted by (slug, task_type).
    """
    if entries is None:
        from . import log as log_mod
        from .report import _gather_entries  # reuse the report's gatherer
        if change_id is not None:
            entries = log_mod.load_entries(change_id, log_dir=log_dir)
        else:
            entries = _gather_entries(change_id=change_id, log_dir=log_dir, since_ts=since_ts)

    # Group by (slug, task_type).
    by_cell: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for e in entries:
        if not _is_success(e):
            # We still want failed entries — they contribute to the rate.
            outcome_obj = e.get("outcome")
            if isinstance(outcome_obj, dict):
                outcome = outcome_obj.get("outcome")
            else:
                outcome = outcome_obj
            if outcome not in ("failed", "success", "success-after-retry"):
                continue
        slug = e.get("model")
        tt = (e.get("jev_task_type") or "").strip()
        if not slug or not tt:
            continue
        by_cell[(slug, tt)].append(e)

    # Index catalog models by slug.
    by_slug = {m.slug: m for m in catalog.models}

    suggestions: list[AxisSuggestion] = []
    for (slug, tt), cell_entries in by_cell.items():
        if only_slug is not None and slug != only_slug:
            continue
        if len(cell_entries) < min_sample:
            continue
        succ = sum(1 for e in cell_entries if _is_success(e))
        rate = succ / len(cell_entries)
        model = by_slug.get(slug)
        if model is None:
            continue  # slug no longer in catalog
        current = dict(model.capability_axes)
        if not current:
            continue  # model opted out of axes; nothing to suggest
        if rate >= HIGH_SUCCESS_RATE:
            delta = BUMP_UP
            suggested = {axis: min(1.0, val + delta) for axis, val in current.items()}
            rationale = (
                f"success_rate {rate:.2f} with n={len(cell_entries)} "
                f"-> axes probably under-rated"
            )
        elif rate <= LOW_SUCCESS_RATE:
            delta = BUMP_DOWN
            suggested = {axis: max(0.0, val + delta) for axis, val in current.items()}
            rationale = (
                f"success_rate {rate:.2f} with n={len(cell_entries)} "
                f"-> axes over-rated"
            )
        else:
            continue  # 0.5 < rate < 0.85 — uncertain signal
        suggestions.append(
            AxisSuggestion(
                slug=slug,
                task_type=tt,
                n=len(cell_entries),
                success_count=succ,
                success_rate=rate,
                current_axes=current,
                suggested_axes=suggested,
                delta=delta,
                rationale=rationale,
            )
        )
    suggestions.sort(key=lambda s: (s.slug, s.task_type))
    return suggestions


def render_suggestions_yaml(suggestions: list[AxisSuggestion]) -> str:
    """Operator-readable YAML block. Pure formatting, no PyYAML output."""
    if not suggestions:
        return (
            "# v0.9.0 empirical axis suggestions\n"
            "# No cells met the thresholds. Need >= "
            f"{MIN_EMPIRICAL_SAMPLE_AXES} samples per (slug, task_type) "
            "with success_rate <="
            f" {LOW_SUCCESS_RATE} or >={HIGH_SUCCESS_RATE}.\n"
        )
    lines: list[str] = []
    lines.append("# v0.9.0 empirical axis suggestions")
    lines.append("# Generated from log; operator review required.")
    lines.append("# Paste 'suggested_axes' into your config.yaml under the")
    lines.append("# matching model's capability_axes (after verification).")
    lines.append("")
    # Group by slug for readability.
    by_slug: dict[str, list[AxisSuggestion]] = defaultdict(list)
    for s in suggestions:
        by_slug[s.slug].append(s)
    for slug, slugs in by_slug.items():
        lines.append(f"{slug}:")
        for s in slugs:
            lines.append(f"  {s.task_type}:")
            lines.append(f"    n: {s.n}")
            lines.append(f"    success_rate: {s.success_rate:.4f}")
            lines.append(f"    delta: {s.delta:+.2f}")
            cur = ", ".join(f"{k}: {v:g}" for k, v in s.current_axes.items())
            sug = ", ".join(f"{k}: {v:g}" for k, v in s.suggested_axes.items())
            lines.append(f"    current_axes: {{{cur}}}")
            lines.append(f"    suggested_axes: {{{sug}}}")
            lines.append(f"    rationale: {s.rationale}")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_suggestions_json(suggestions: list[AxisSuggestion]) -> str:
    """JSON-serializable form for tooling."""
    import json
    return json.dumps(
        {"suggestions": [s.to_dict() for s in suggestions]},
        indent=2,
    )
