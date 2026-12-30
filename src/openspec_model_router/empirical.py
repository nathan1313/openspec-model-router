"""Empirical feedback loop: learn from prior routing outcomes.

Walk the change's JSONL log, group entries by
(slug, required_tier, task_type), count successes/partials/failures,
compute Wilson lower-bound confidence on per-cell success rates,
return a state object the policy can consult.

v0.4.0 — add-empirical-feedback change.
v0.6.0 — add-empirical-decay change. Optional exponential time-decay
         weighted by `decay_half_life_days` from Config. Newer
         outcomes count more; older outcomes decay toward zero.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .log import load_entries


# z-value for one-sided 95% Wilson CI. Standard normal table.
WILSON_Z = 1.65


def wilson_lower_bound(successes: int, failures: int, *, z: float = WILSON_Z) -> float:
    """Wilson score interval lower bound for a binomial proportion.

    Pure function. Returns 0.0 for n=0 (no data). Bounded [0.0, 1.0].

    Ref: Edwin B. Wilson, "Probable Inference, the Law of Succession,
    and Statistical Inference," JASA, 1927.
    """
    n = successes + failures
    if n <= 0:
        return 0.0
    p_hat = successes / n
    denom = 1.0 + z * z / n
    center = (p_hat + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p_hat * (1 - p_hat) / n + z * z / (4 * n * n)) / denom
    lower = center - margin
    if lower < 0.0:
        return 0.0
    if lower > 1.0:
        return 1.0
    return lower


def _parse_iso(ts: str) -> datetime | None:
    """Parse an ISO 8601 timestamp like '2026-09-26T12:00:00Z'.

    Returns None if the string can't be parsed. Accepts the trailing
    'Z' and explicit '+HH:MM' offsets.
    """
    if not ts:
        return None
    s = ts.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except (ValueError, TypeError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def decay_weight(age_days: float, half_life_days: float | None) -> float:
    """Exponential decay weight for an outcome.

    `half_life_days=None` or <=0 disables decay (returns 1.0).
    Negative ages (future timestamps) clamp to 1.0.
    """
    if half_life_days is None or half_life_days <= 0:
        return 1.0
    if age_days <= 0:
        return 1.0
    return 0.5 ** (age_days / half_life_days)


@dataclass(frozen=True)
class EmpiricalCell:
    """Aggregate outcomes for one (model, tier, task_type) bucket.

    `partials` are `success-after-retry` outcomes. They count as
    0.5 success (a partial signal — the model eventually worked
    but not on the first attempt).

    v0.6.0 added time-decay awareness:
    - `weighted_count` is the sum of decay weights, used as the
      effective sample size for `min_empirical_sample` comparisons.
    - `max_age_days` is the maximum age among entries in this cell
      (diagnostic only).
    """
    slug: str
    required_tier: int | None
    task_type: str
    successes: int        # outcome in {"success"}
    partials: int         # outcome == "success-after-retry"
    failures: int         # outcome == "failed"
    weighted_successes: float
    weighted_attempts: float
    n: int                # raw total (successes + partials + failures)
    weighted_count: float = 0.0       # v0.6.0 — sum of decay weights
    max_age_days: float = 0.0         # v0.6.0 — diagnostic only

    @property
    def wilson_lower(self) -> float:
        """Wilson lower bound using weighted counts."""
        # Floor to ints for the formula — Wilson does not accept float weighted input.
        # Treat the partial (0.5) as best approximated by `round(partials * 0.5)`
        eff_successes = round(self.weighted_successes)
        eff_failures = round(self.weighted_attempts - self.weighted_successes)
        return wilson_lower_bound(eff_successes, eff_failures)

    @property
    def insufficient_data(self) -> bool:
        return self.n == 0


@dataclass(frozen=True)
class EmpiricalState:
    """Precomputed empirical feedback for one change's log."""
    cells: tuple[EmpiricalCell, ...] = field(default_factory=tuple)
    skipped_no_required_tier: int = 0
    skipped_invalid_tier: int = 0
    skipped_invalid_task_type: int = 0
    skipped_no_outcome: int = 0

    def penalty_for(
        self,
        slug: str,
        required_tier: int | None,
        task_type: str,
        *,
        min_sample: int,
        min_quality: float,
    ) -> tuple[int, int, float]:
        """Look up the (slug, tier, task_type) cell and decide a penalty.

        Returns (penalty, n, wilson_lower):
          - penalty is 0 if insufficient data (weighted_count < min_sample)
          - penalty is 1 if wilson_lower < min_quality
          - penalty is 0 otherwise

        v0.6.0: `n` returned is `weighted_count` (rounded) when the cell
        is matched, so the audit displays the effective sample size that
        drove the decision.
        """
        if required_tier is None:
            return 0, 0, 0.0
        for cell in self.cells:
            if (
                cell.slug == slug
                and cell.required_tier == required_tier
                and cell.task_type == task_type
            ):
                # v0.6.0: insufficient_data is now driven by weighted_count.
                if cell.weighted_count < min_sample:
                    return 0, round(cell.weighted_count), cell.wilson_lower
                if cell.wilson_lower < min_quality:
                    return 1, round(cell.weighted_count), cell.wilson_lower
                return 0, round(cell.weighted_count), cell.wilson_lower
        # No cell match — insufficient data (model has zero entries)
        return 0, 0, 0.0


def _normalize_outcome(outcome_obj: Any) -> str | None:
    """Pull the outcome string from the various log shapes."""
    if not outcome_obj:
        return None
    if isinstance(outcome_obj, str):
        return outcome_obj
    if isinstance(outcome_obj, dict):
        return outcome_obj.get("outcome")
    return None


def _make_entry_age(dt: datetime | None, ref: datetime) -> float:
    """Days between an entry's parsed timestamp and the reference time."""
    if dt is None:
        return 0.0
    delta = (ref - dt).total_seconds() / 86400.0
    return max(delta, 0.0)


def load_empirical_state(
    *,
    change_id: str,
    log_dir: Path | None = None,
    min_empirical_sample: int = 30,
    min_acceptable_quality: float = 0.6,
    valid_task_types: tuple[str, ...] | None = None,
    decay_half_life_days: float | None = None,   # v0.6.0
    reference_time: datetime | None = None,       # v0.6.0 — for tests
) -> EmpiricalState:
    """Walk the change's JSONL and build an EmpiricalState.

    Pure read; never modifies the log. Skips entries missing
    `jev_required_tier` (pre-v0.2.0) and entries without recorded
    outcomes.

    v0.6.0 — when `decay_half_life_days` is set, each outcome is
    weighted by `0.5^(age_days / half_life)` where age is measured
    from a reference time (defaulting to the most recent entry's
    `ts`, or `now()` if the log is empty). Cells with weighted
    count below `min_empirical_sample` are treated as insufficient.
    """
    try:
        entries = load_entries(change_id, log_dir=log_dir)
    except Exception:
        return EmpiricalState()

    # Pass 1 — collect per-entry (parsed_ts, age_weighted).
    parsed_entries: list[tuple[dict, float]] = []
    all_parsed_ts: list[datetime] = []
    for e in entries:
        ts_dt = _parse_iso(str(e.get("ts", "")) if e.get("ts") is not None else "")
        if ts_dt is not None:
            all_parsed_ts.append(ts_dt)
            parsed_entries.append((e, 0.0))  # weight filled in pass 2
        else:
            parsed_entries.append((e, 1.0))  # unknown ts -> full weight

    # Reference time = max parsed ts, or override, or now.
    if reference_time is not None:
        ref = reference_time
    elif all_parsed_ts:
        ref = max(all_parsed_ts)
    else:
        ref = datetime.now(timezone.utc)

    # Pass 1.5 — fill in age weights for entries with parsed timestamps.
    filled: list[tuple[dict, float]] = []
    for (e, pre_weight), parsed_ts in zip(parsed_entries, [None] * len(parsed_entries)):
        pass

    # Actually do that in one pass:
    filled = []
    for (e, pre_weight) in parsed_entries:
        ts_dt = _parse_iso(str(e.get("ts", "")) if e.get("ts") is not None else "")
        if ts_dt is not None:
            age = _make_entry_age(ts_dt, ref)
            w = decay_weight(age, decay_half_life_days)
            filled.append((e, w))
        else:
            filled.append((e, pre_weight))

    # Pass 2 — bucket entries.
    buckets: dict[tuple[str, int | None, str], list[tuple[str, float, float]]] = {}
    skipped_no_required_tier = 0
    skipped_invalid_tier = 0
    skipped_invalid_task_type = 0
    skipped_no_outcome = 0

    for entry, weight in filled:
        outcome = _normalize_outcome(entry.get("outcome"))
        if outcome is None:
            skipped_no_outcome += 1
            continue

        slug = entry.get("model")
        if not slug:
            continue

        raw_tier = entry.get("jev_required_tier")
        if raw_tier is None:
            skipped_no_required_tier += 1
            continue
        try:
            tier = int(raw_tier)
        except (TypeError, ValueError):
            skipped_invalid_tier += 1
            continue

        task_type = entry.get("jev_task_type") or ""
        if valid_task_types and task_type not in valid_task_types:
            skipped_invalid_task_type += 1
            continue

        # diagnostic age for the cell
        ts_dt = _parse_iso(str(entry.get("ts", "")) if entry.get("ts") is not None else "")
        age = _make_entry_age(ts_dt, ref) if ts_dt is not None else 0.0
        key = (slug, tier, task_type)
        buckets.setdefault(key, []).append((outcome, weight, age))

    cells: list[EmpiricalCell] = []
    for (slug, tier, task_type), items in buckets.items():
        succ = sum(1 for o, _, _ in items if o == "success")
        part = sum(1 for o, _, _ in items if o == "success-after-retry")
        fail = sum(1 for o, _, _ in items if o == "failed")
        n = succ + part + fail

        # Decay-weighted counts.
        weighted_succ_raw = sum(w for o, w, _ in items if o == "success")
        weighted_succ_raw += 0.5 * sum(w for o, w, _ in items if o == "success-after-retry")
        weighted_fail_raw = sum(w for o, w, _ in items if o == "failed")
        weighted_count = weighted_succ_raw + weighted_fail_raw

        max_age = max((age for _, _, age in items), default=0.0)

        cells.append(
            EmpiricalCell(
                slug=slug,
                required_tier=tier,
                task_type=task_type,
                successes=succ,
                partials=part,
                failures=fail,
                weighted_successes=weighted_succ_raw,
                weighted_attempts=weighted_count,
                n=n,
                weighted_count=weighted_count,
                max_age_days=max_age,
            )
        )

    return EmpiricalState(
        cells=tuple(cells),
        skipped_no_required_tier=skipped_no_required_tier,
        skipped_invalid_tier=skipped_invalid_tier,
        skipped_invalid_task_type=skipped_invalid_task_type,
        skipped_no_outcome=skipped_no_outcome,
    )
