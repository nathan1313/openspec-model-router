"""Report aggregator + CLI subcommand (Group 6).

Pure functions over the JSONL log; no LLM call. Mirrors N3 fix:
success_rate = success_count / (success_count + failed_count).

v0.7.0 — add-jev-calibration-tracking. Adds `aggregate_calibration()`
that walks the log and buckets entries by `jev_confidence` to
surface drift between Jev's stated confidence and observed success.
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, field
from typing import Any

from . import log


# v0.7.0: drift threshold. Cells with |midpoint - success_rate| > this
# are flagged. Tunable by operator review; not exposed as CLI flag.
DRIFT_FLAG_THRESHOLD = 0.05

# v0.7.0: minimum entries in a bucket for the drift flag to fire.
# Below this, statistical noise dominates and we don't alarm.
MIN_BUCKET_SAMPLE_FOR_FLAG = 10

# v0.8.1 — pairwise calibration gates
MIN_PAIRWISE_SAMPLE = 10
PAIRWISE_LOW_THRESHOLD = 0.5


def _default_bucket_boundaries() -> tuple[float, ...]:
    return (0.0, 0.3, 0.6, 0.9, 1.0)


@dataclass(frozen=True)
class CalibrationCell:
    """One row in the Jev calibration table.

    `midpoint` is the average confidence Jev expressed for entries in
    this bucket (used to compute drift = midpoint - success_rate).

    v0.7.1 added time-decay-aware counts. When `decay_half_life_days`
    is None at call time, weighted_n equals raw n and
    weighted_success_count equals raw success_count.
    """

    bucket_lo: float
    bucket_hi: float
    midpoint: float
    n: int
    success_count: int
    success_rate: float
    drift: float
    flagged: bool
    # v0.7.1 — weighted extension. Defaults match v0.7.0 behavior
    # (weighted == raw) when no decay is applied.
    weighted_n: float = 0.0
    weighted_success_count: float = 0.0


@dataclass(frozen=True)
class PairwiseCalibrationCell:
    """One row in the Jev pairwise-pick calibration table (v0.8.1).

    Buckets decisions by `pairwise_winner_slug`. `n` is the number of
    decisions where Jev picked this slug as the pairwise winner.
    `success_rate` is observed when this slug was picked AND the routed
    task succeeded (per `record_outcome`).
    """
    winner_slug: str
    n: int
    success_count: int
    success_rate: float
    flagged: bool   # True when n >= MIN_PAIRWISE_SAMPLE and success_rate < PAIRWISE_LOW_THRESHOLD


def aggregate(*, change_id: str | None = None, log_dir=None, since_ts: str | None = None) -> dict[str, dict[str, Any]]:
    """Return per-model aggregates. Empty dict when no entries match."""
    entries = _gather_entries(change_id=change_id, log_dir=log_dir, since_ts=since_ts)
    if not entries:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for e in entries:
        model = e.get("model", "<unknown>")
        agg = out.setdefault(model, _empty_aggregate())
        agg["task_count"] += 1
        if e.get("cost_class") == "subscription":
            agg["subscription_tasks_count"] += 1
        est = float(e.get("estimated_cost_usd", 0.0))
        agg["estimated_cost_usd_total"] += est
        outcome_obj = e.get("outcome") or {}
        outcome = outcome_obj.get("outcome") if isinstance(outcome_obj, dict) else None
        if outcome == "success":
            agg["success_count"] += 1
        elif outcome == "failed":
            agg["failed_count"] += 1
        elif outcome == "success-after-retry":
            # Counts as success AND bumps the retry counter; the spec
            # (observability spec, "penalty applies on next routing pass")
            # uses success-after-retry to fuel the rerun penalty.
            agg["success_count"] += 1
            agg["success_after_retry_count"] += 1
        else:
            agg["unrecorded_count"] += 1
        actual_cost = outcome_obj.get("actual_cost_usd") if isinstance(outcome_obj, dict) else None
        if actual_cost is not None:
            agg["actual_cost_usd_total"] += float(actual_cost)
    # Final pass: compute success_rate.
    for agg in out.values():
        denom = agg["success_count"] + agg["failed_count"]
        agg["success_rate"] = (agg["success_count"] / denom) if denom > 0 else 0.0
    return out


def _empty_aggregate() -> dict[str, Any]:
    return {
        "task_count": 0,
        "success_count": 0,
        "failed_count": 0,
        "success_after_retry_count": 0,
        "unrecorded_count": 0,
        "estimated_cost_usd_total": 0.0,
        "actual_cost_usd_total": 0.0,
        "subscription_tasks_count": 0,
        "success_rate": 0.0,
    }


def _gather_entries(*, change_id: str | None, log_dir, since_ts: str | None) -> list[dict[str, Any]]:
    base = log_dir or log.DEFAULT_LOG_DIR
    base = base.expanduser()
    if not base.exists():
        return []
    if change_id is not None:
        files = [base / f"{change_id}.jsonl"]
        out: list[dict[str, Any]] = []
        for f in files:
            out.extend(log.load_entries(change_id, log_dir=base))
        if since_ts is not None:
            out = [e for e in out if e.get("ts", "") >= since_ts]
        return out
    out = []
    for f in sorted(base.glob("*.jsonl")):
        cid = f.stem
        out.extend(log.load_entries(cid, log_dir=base))
    if since_ts is not None:
        out = [e for e in out if e.get("ts", "") >= since_ts]
    return out


def _bucket_for_confidence(conf: float, boundaries: tuple[float, ...]) -> tuple[float, float]:
    """Return (lo, hi) bucket for a confidence value in [0.0, 1.0].

    Bucket i covers [boundaries[i], boundaries[i+1]).
    Last bucket covers [..., 1.0] inclusive on the upper end.
    Out-of-range values: clamped to the nearest bucket boundary.
    """
    if conf < boundaries[0]:
        return (boundaries[0], boundaries[1])
    for i in range(len(boundaries) - 1):
        if boundaries[i] <= conf < boundaries[i + 1]:
            return (boundaries[i], boundaries[i + 1])
    # conf >= last boundary -> last bucket, hi clamped to 1.0
    return (boundaries[-2], 1.0)


def aggregate_calibration(
    *,
    change_id: str | None = None,
    log_dir=None,
    since_ts: str | None = None,
    task_type: str | None = None,
    bucket_boundaries: tuple[float, ...] | None = None,
    decay_half_life_days: float | None = None,   # v0.7.1
) -> dict[str, list[CalibrationCell]]:
    """Walk entries and produce a per-task_type calibration table.

    Args:
      change_id: optional filter
      log_dir: optional override
      since_ts: optional ISO timestamp filter
      task_type: if set, only entries with this task_type are considered;
                 the result dict will have one key: that task_type.
      bucket_boundaries: confidence range edges; default
                 (0.0, 0.3, 0.6, 0.9, 1.0).

    Returns: {task_type -> [CalibrationCell rows sorted by bucket_lo]}.

    Entries without outcomes are skipped (can't compute success rate).
    Entries without `jev_confidence` are skipped (no bucket).
    Entries with task_type == "" collapse into key "<unspecified>".
    """
    boundaries = bucket_boundaries or _default_bucket_boundaries()
    if len(boundaries) < 2 or boundaries[0] != 0.0 or boundaries[-1] != 1.0:
        # Validate softly — boundary must start at 0.0 and end at 1.0
        # for the table to make sense. The CLI surfaces a stderr warning
        # for non-canonical configurations.
        boundaries = (0.0,) + tuple(boundaries[1:-1]) + (1.0,)

    entries = _gather_entries(change_id=change_id, log_dir=log_dir, since_ts=since_ts)

    # v0.7.1: when decay is enabled, compute per-entry weights relative
    # to the most recent entry's ts. Import lazily to avoid a hard dep
    # cycle at module load time.
    use_decay = decay_half_life_days is not None
    entry_weights: dict[int, float] = {}
    if use_decay:
        from .empirical import _parse_iso, decay_weight
        parsed_ts: list = []
        for e in entries:
            ts = e.get("ts")
            if not ts:
                continue
            dt = _parse_iso(str(ts))
            if dt is not None:
                parsed_ts.append(dt)
        if parsed_ts:
            ref_ts = max(parsed_ts)
        else:
            from datetime import datetime, timezone
            ref_ts = datetime.now(timezone.utc)
        for i, e in enumerate(entries):
            ts = e.get("ts")
            if not ts:
                entry_weights[i] = 1.0  # unknown timestamp -> full weight
                continue
            dt = _parse_iso(str(ts))
            if dt is None:
                entry_weights[i] = 1.0
                continue
            age_days = max((ref_ts - dt).total_seconds() / 86400.0, 0.0)
            entry_weights[i] = decay_weight(age_days, decay_half_life_days)

    # bucket_key: (task_type, bucket_lo) -> [list of entries]
    by_task_bucket: dict[tuple[str, float], list[dict[str, Any]]] = {}

    for e in entries:
        # Outcome gate.
        outcome_obj = e.get("outcome") or {}
        outcome = outcome_obj.get("outcome") if isinstance(outcome_obj, dict) else None
        if outcome not in ("success", "success-after-retry", "failed"):
            continue

        # Confidence bucket.
        conf_raw = e.get("jev_confidence")
        if conf_raw is None:
            continue
        try:
            conf = float(conf_raw)
        except (TypeError, ValueError):
            continue

        tt = (e.get("jev_task_type") or "").strip()
        if task_type is not None and tt != task_type:
            continue
        if tt == "":
            tt = "<unspecified>"

        lo, _ = _bucket_for_confidence(conf, boundaries)
        by_task_bucket.setdefault((tt, lo), []).append(e)

    # Build per-task_type list of CalibrationCell.
    out: dict[str, list[CalibrationCell]] = {}
    bucket_pairs = [
        (boundaries[i], boundaries[i + 1]) for i in range(len(boundaries) - 1)
    ]
    # Re-key by task_type first.
    by_task: dict[str, dict[float, list[dict[str, Any]]]] = {}
    for (tt, lo), entries_list in by_task_bucket.items():
        by_task.setdefault(tt, {}).setdefault(lo, []).extend(entries_list)

    # Index entries for weight lookup (entries list is stable).
    entries_index = {id(e): i for i, e in enumerate(entries)}

    for tt, by_lo in sorted(by_task.items()):
        cells: list[CalibrationCell] = []
        for lo, hi in bucket_pairs:
            entries_list = by_lo.get(lo, [])
            n = len(entries_list)
            if n == 0:
                # Skip empty buckets (don't show 0,0,0 rows in the table)
                continue

            def _weight(e):
                if not use_decay:
                    return 1.0
                return entry_weights.get(entries_index[id(e)], 1.0)

            def _is_success(e):
                oc = e.get("outcome")
                outcome = oc.get("outcome") if isinstance(oc, dict) else oc
                return outcome in ("success", "success-after-retry")

            succ = sum(1 for e in entries_list if _is_success(e))
            success_rate = succ / n  # raw rate (default; matches v0.7.0 output)

            if use_decay:
                weighted_n = sum(_weight(e) for e in entries_list)
                weighted_succ = sum(
                    _weight(e) for e in entries_list if _is_success(e)
                )
                if weighted_n > 0:
                    success_rate = weighted_succ / weighted_n
            else:
                weighted_n = float(n)
                weighted_succ = float(succ)

            midpoint = (lo + hi) / 2.0
            drift = midpoint - success_rate
            # v0.7.1: gate uses weighted_n when decay is on, raw n otherwise.
            sample_for_flag = weighted_n if use_decay else n
            flagged = (
                sample_for_flag >= MIN_BUCKET_SAMPLE_FOR_FLAG
                and abs(drift) > DRIFT_FLAG_THRESHOLD
            )
            cells.append(
                CalibrationCell(
                    bucket_lo=lo,
                    bucket_hi=hi,
                    midpoint=midpoint,
                    n=n,
                    success_count=succ,
                    success_rate=success_rate,
                    drift=drift,
                    flagged=flagged,
                    weighted_n=weighted_n,
                    weighted_success_count=weighted_succ,
                )
            )
        out[tt] = cells
    return out


def aggregate_pairwise_calibration(
    *,
    change_id: str | None = None,
    log_dir=None,
    since_ts: str | None = None,
    task_type: str | None = None,
) -> list[PairwiseCalibrationCell]:
    """Walk entries and group by `pairwise_winner_slug` (v0.8.1).

    Returns: list[PairwiseCalibrationCell] sorted by n descending.
    Slugs with no picks are absent from the result (not surfaced).
    Entries without `pairwise_invoked=True` are skipped (legacy v0.7.x logs).
    Entries with `pairwise_winner_slug=None` (no swap happened) are skipped.

    `task_type` is a filter: only entries with this `jev_task_type` are
    considered. Default (None) accepts all task_types.
    """
    entries = _gather_entries(change_id=change_id, log_dir=log_dir, since_ts=since_ts)
    by_slug: dict[str, dict[str, int]] = {}
    for e in entries:
        if not e.get("pairwise_invoked"):
            continue
        slug = e.get("pairwise_winner_slug")
        if not slug:
            continue
        tt = (e.get("jev_task_type") or "").strip()
        if task_type is not None and tt != task_type:
            continue
        agg = by_slug.setdefault(slug, {"n": 0, "success": 0})
        agg["n"] += 1
        outcome_obj = e.get("outcome") or {}
        outcome = outcome_obj.get("outcome") if isinstance(outcome_obj, dict) else None
        if outcome in ("success", "success-after-retry"):
            agg["success"] += 1
    cells: list[PairwiseCalibrationCell] = []
    for slug, agg in by_slug.items():
        n = agg["n"]
        succ = agg["success"]
        rate = (succ / n) if n > 0 else 0.0
        flagged = n >= MIN_PAIRWISE_SAMPLE and rate < PAIRWISE_LOW_THRESHOLD
        cells.append(
            PairwiseCalibrationCell(
                winner_slug=slug,
                n=n,
                success_count=succ,
                success_rate=rate,
                flagged=flagged,
            )
        )
    cells.sort(key=lambda c: c.n, reverse=True)
    return cells


def render_pairwise_calibration_text(
    cells: list[PairwiseCalibrationCell],
) -> str:
    """Human-readable render of the v0.8.1 pairwise calibration table."""
    if not cells:
        return "no pairwise calibration data — entries lack pairwise_winner_slug + outcome."
    lines: list[str] = []
    lines.append("== Pairwise calibration (Jev's pick success rate per slug) ==")
    lines.append(f"   min n per slug: {MIN_PAIRWISE_SAMPLE}, low threshold: {PAIRWISE_LOW_THRESHOLD:.2f}")
    header = (
        f"{'slug':>20s}  {'n':>5s}  {'succ':>5s}  {'rate':>6s}  notes"
    )
    lines.append(header)
    lines.append("-" * len(header))
    warnings: list[str] = []
    for c in cells:
        flag_marker = " ! LOW" if c.flagged else (
            " (low n)" if c.n < MIN_PAIRWISE_SAMPLE else ""
        )
        line = (
            f"{c.winner_slug:>20s}  {c.n:>5d}  {c.success_count:>5d}  "
            f"{c.success_rate:>6.2%}{flag_marker}"
        )
        lines.append(line)
        if c.flagged:
            warnings.append(
                f"Jev pairwise pick {c.winner_slug!r} has {c.success_rate:.0%} success "
                f"rate over {c.n} picks; consider lowering pairwise_weight or rephrasing "
                f"the pairwise question"
            )
    if warnings:
        lines.append("")
        lines.append("Pairwise warnings:")
        for w in warnings:
            lines.append(f"  - {w}")
    return "\n".join(lines)


def render_text(agg: dict[str, dict[str, Any]]) -> str:
    """Human-readable report."""
    if not agg:
        return "no entries match."
    lines = []
    for model, a in sorted(agg.items()):
        lines.append(f"== {model} ==")
        lines.append(f"  task_count:           {a['task_count']}")
        lines.append(f"  success_count:        {a['success_count']}")
        lines.append(f"  failed_count:         {a['failed_count']}")
        lines.append(f"  success_after_retry:  {a['success_after_retry_count']}")
        lines.append(f"  unrecorded_count:     {a['unrecorded_count']}")
        lines.append(f"  subscription_tasks:   {a['subscription_tasks_count']}")
        lines.append(f"  est_cost_usd:         {a['estimated_cost_usd_total']:.6f}")
        lines.append(f"  actual_cost_usd:      {a['actual_cost_usd_total']:.6f}")
        lines.append(f"  success_rate:         {a['success_rate']:.4f}")
        lines.append("")
    return "\n".join(lines)


def render_calibration_text(
    calibration: dict[str, list[CalibrationCell]],
    *,
    drift_threshold: float = DRIFT_FLAG_THRESHOLD,
    decay_half_life_days: float | None = None,   # v0.7.1
) -> str:
    """Human-readable Jev calibration render.

    One block per task_type. Each block lists buckets with
    `n`, `success_rate`, `drift`, and a `!` flag when drift exceeds
    the threshold (and the cell has enough samples).

    v0.7.1: when `decay_half_life_days` is set, also surfaces the
    weighted counts (effective sample sizes that drove the drift
    detection) and notes the half-life in the header.
    """
    if not calibration:
        return "no calibration data — entries lack jev_confidence + outcome."
    lines: list[str] = []
    header_intro = "== Jev calibration (drift = Jev midpoint - observed success) =="
    if decay_half_life_days is not None:
        header_intro += f" [weighted, half_life={decay_half_life_days}d]"
    lines.append(header_intro)
    lines.append(f"   drift threshold: {drift_threshold:.2f}, min n per bucket: {MIN_BUCKET_SAMPLE_FOR_FLAG}")
    use_decay = decay_half_life_days is not None
    for tt in sorted(calibration.keys()):
        cells = calibration[tt]
        if not cells:
            continue
        lines.append("")
        lines.append(f"-- task_type: {tt} --")
        if use_decay:
            header = (
                f"{'range':>11s}  {'n':>5s}  {'succ':>5s}  "
                f"{'rate':>6s}  {'drift':>8s}  {'wn':>7s}  notes"
            )
        else:
            header = (
                f"{'range':>11s}  {'n':>5s}  {'succ':>5s}  "
                f"{'rate':>6s}  {'drift':>8s}  notes"
            )
        lines.append(header)
        lines.append("-" * len(header))
        warnings: list[str] = []
        for c in cells:
            flag_marker = " ! DRIFT" if c.flagged else (
                " (low n)" if (c.weighted_n if use_decay else c.n) < MIN_BUCKET_SAMPLE_FOR_FLAG else ""
            )
            range_str = f"[{c.bucket_lo:.1f},{c.bucket_hi:.1f}{']' if c.bucket_hi == 1.0 else ')'}"
            base_line = (
                f"{range_str:>11s}  {c.n:>5d}  {c.success_count:>5d}  "
                f"{c.success_rate:>6.2%}  {c.drift:>+7.2f}"
            )
            if use_decay:
                base_line += f"  {c.weighted_n:>7.2f}"
            base_line += flag_marker
            lines.append(base_line)
            if c.flagged:
                note = "over" if c.drift < 0 else "under"
                warnings.append(
                    f"{tt} bucket [{c.bucket_lo:.1f},{c.bucket_hi:.1f}] "
                    f"n={c.n} drift={c.drift:+.2f} ({note}-confident Jev)"
                )
        if warnings:
            lines.append("")
            lines.append("Drift warnings:")
            for w in warnings:
                lines.append(f"  - {w}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    import argparse
    p = argparse.ArgumentParser(prog="openspec-model-router report")
    p.add_argument("--change-id", default=None)
    p.add_argument("--since", default=None)
    p.add_argument("--json", action="store_true")
    p.add_argument("--calibration", action="store_true",
                   help="also surface Jev calibration drift per confidence bucket")
    p.add_argument("--task-type", default=None,
                   help="restrict calibration to one task_type")
    p.add_argument("--bucket-boundaries", default=None,
                   help="comma-separated floats; default 0.0,0.3,0.6,0.9,1.0")
    p.add_argument("--weighted", action="store_true",
                   help="v0.7.1: apply time-decay to per-entry weights (default half-life: 30 days)")
    p.add_argument("--half-life-days", type=float, default=None,
                   help="v0.7.1: time-decay half-life in days (default 30 when --weighted is set)")
    p.add_argument("--pairwise-calibration", action="store_true",
                   help="v0.8.1: include Jev pairwise pick success rate per slug")
    args = p.parse_args(argv)

    boundaries = None
    if args.bucket_boundaries:
        try:
            boundaries = tuple(float(x) for x in args.bucket_boundaries.split(","))
        except ValueError as e:
            print(f"--bucket-boundaries: invalid float: {e}", file=sys.stderr)
            return 2
        if len(boundaries) < 2 or boundaries[0] != 0.0 or boundaries[-1] != 1.0:
            print(
                f"--bucket-boundaries: must start at 0.0 and end at 1.0 "
                f"(got {boundaries})",
                file=sys.stderr,
            )
            return 2
        if any(boundaries[i] >= boundaries[i + 1] for i in range(len(boundaries) - 1)):
            print(
                f"--bucket-boundaries: must be strictly increasing "
                f"(got {boundaries})",
                file=sys.stderr,
            )
            return 2

    agg = aggregate(change_id=args.change_id, since_ts=args.since)

    decay_half_life_days: float | None = None
    calibration = None
    pairwise_calibration: list = []
    if args.calibration:
        decay_half_life_days = args.half_life_days
        if decay_half_life_days is None and args.weighted:
            decay_half_life_days = 30.0  # default half-life when --weighted is on
        calibration = aggregate_calibration(
            change_id=args.change_id,
            since_ts=args.since,
            task_type=args.task_type,
            bucket_boundaries=boundaries,
            decay_half_life_days=decay_half_life_days,
        )

    if args.pairwise_calibration:
        pairwise_calibration = aggregate_pairwise_calibration(
            change_id=args.change_id,
            since_ts=args.since,
            task_type=args.task_type,
            log_dir=None,  # uses default log dir
        )

    if args.json:
        payload: dict[str, Any] = {"per_model": agg}
        if calibration is not None:
            payload["calibration"] = {
                tt: [
                    {**asdict(c), "flagged": c.flagged}
                    for c in cells
                ]
                for tt, cells in calibration.items()
            }
            payload["drift_warnings"] = [
                f"{tt} bucket [{c.bucket_lo:.1f},{c.bucket_hi:.1f}] "
                f"n={c.n} drift={c.drift:+.2f}"
                for tt, cells in calibration.items()
                for c in cells if c.flagged
            ]
            if decay_half_life_days is not None:
                payload["decay_half_life_days"] = decay_half_life_days
        if args.pairwise_calibration:
            payload["pairwise_calibration"] = [asdict(c) for c in pairwise_calibration]
            payload["pairwise_calibration_warnings"] = [
                f"Jev pairwise pick {c.winner_slug!r} has {c.success_rate:.0%} success "
                f"rate over {c.n} picks; consider lowering pairwise_weight or rephrasing "
                f"the pairwise question"
                for c in pairwise_calibration if c.flagged
            ]
        print(json.dumps(payload, indent=2))
    else:
        out = render_text(agg)
        if calibration is not None:
            out += "\n\n" + render_calibration_text(
                calibration,
                decay_half_life_days=decay_half_life_days,
            )
        if args.pairwise_calibration:
            out += "\n\n" + render_pairwise_calibration_text(pairwise_calibration)
        print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
