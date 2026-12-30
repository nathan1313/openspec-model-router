"""Provider-side utilization checks for subscription models.

For each subscription-enabled provider, fetch the current 5-hour rolling
window utilization from the provider's quota endpoint and surface it as a
UtilSnapshot. The router consults these snapshots via UtilizationCache
during routing decisions.

Both providers expose the quota over HTTP with bearer auth (the same
header the operator already uses for the actual model calls). The fetch
functions return a UtilSnapshot with `error` populated on any failure
rather than raising — caller decides fail-open vs fail-closed via
`ModelDef.utilization_fail_open`.

Endpoints (shape-pinned from public docs/issues at the time of writing):
- Kimi (Moonshot): GET {base}/usages → usages.limit_5h.used_ratio
  See MoonshotAI/kimi-code#4046 for the modern shape; older deployments
  may also expose the legacy `usage.used / limit / remaining` fields.
- MiniMax: GET {base}/api/monitor/usage/quota/limit → quota[] windows.
  See dscott98/quota-axi#1 for a live payload reference. The five-hour
  window is identified by `window.duration=300` + `window.timeUnit=TIME_UNIT_MINUTE`
  in the spec, or matched by a `kind=five_hour` marker.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

DEFAULT_TIMEOUT: float = 5.0
DEFAULT_THRESHOLD: float = 0.98

# Recognized utilization_check identifiers, mapped to (fetcher_key, base_url).
# Adding a new provider: extend this dict with the (slug, fetcher_key) entry,
# then implement a fetch_<provider>_5h_utilization in this module.
UTILIZATION_CHECK_PROVIDERS: dict[str, tuple[str, str]] = {
    # utilization_check → (fetcher_key, default_base_url)
    "kimi_coding_5h":    ("kimi",    "https://api.moonshot.ai/v1"),
    "minimax_coding_5h": ("minimax", "https://api.minimax.io"),
}


@dataclass(frozen=True)
class UtilSnapshot:
    """One fetch result from a provider's quota endpoint.

    `error` is non-None exactly when the fetch itself failed (HTTP error,
    timeout, parse error). Providers that legitimately report a non-blocked
    state have `error=None` and `used_ratio` populated.

    `reset_time` may be in the past when the cache TTLs out — callers
    should treat that as a re-fetch signal, not as a blocked state.
    """
    provider: str          # "kimi", "minimax", ...
    slug: str              # catalog slug the snapshot is for
    used_ratio: float      # 0.0..1.0 fraction of 5h window consumed
    reset_time: datetime | None
    fetched_at: datetime
    error: str | None = None
    raw: dict | None = field(default=None, repr=False, compare=False)


class UtilizationCache:
    """In-memory cache keyed by (slug, provider). Bounded by TTL per entry.

    One instance per process. The router holds one and threads it through
    _route_task_impl. v1 has no background refresh; misses block on fetch.
    """
    def __init__(self, clock: Callable[[], datetime] | None = None) -> None:
        self._cache: dict[tuple[str, str], tuple[datetime, UtilSnapshot]] = {}
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def get_or_fetch(
        self,
        slug: str,
        provider: str,
        fetch_fn: Callable[[], UtilSnapshot],
        ttl_seconds: float,
    ) -> UtilSnapshot:
        """Return cached snapshot if fresh; otherwise call fetch_fn and cache."""
        now = self._clock()
        key = (slug, provider)
        existing = self._cache.get(key)
        if existing is not None:
            cached_at, snapshot = existing
            age = (now - cached_at).total_seconds()
            if age <= ttl_seconds:
                return snapshot
        # Miss or stale.
        snapshot = fetch_fn()
        self._cache[key] = (now, snapshot)
        return snapshot

    def clear(self) -> None:
        """Drop all cached snapshots. Useful for tests."""
        self._cache.clear()


def _to_iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.isoformat()


def is_model_under_threshold(
    snapshot: UtilSnapshot,
    threshold: float = DEFAULT_THRESHOLD,
    *,
    now: datetime | None = None,
) -> bool:
    """True if the snapshot allows the model to be offered as a candidate.

    Returns False when ANY of these is true:
      - snapshot.error is set AND the caller wants fail-closed (caller
        consults ModelDef.utilization_fail_open before invoking this fn;
        this function treats error=None as "no failure signal").
      - used_ratio >= threshold
      - reset_time is in the past (the window has rolled; we should
        re-fetch rather than trust stale data).

    Returns True otherwise (model is eligible — below threshold, window
    hasn't rolled).
    """
    if snapshot.used_ratio >= threshold:
        return False
    if snapshot.reset_time is not None:
        check_now = now or datetime.now(timezone.utc)
        rt = snapshot.reset_time
        if rt.tzinfo is None:
            rt = rt.replace(tzinfo=timezone.utc)
        if check_now >= rt:
            return False
    return True


def utilization_blocked_reason(
    snapshot: UtilSnapshot,
    threshold: float = DEFAULT_THRESHOLD,
    *,
    now: datetime | None = None,
) -> str | None:
    """Return a short human-readable reason if the snapshot blocks the model,
    else None. Used by audit rendering."""
    if snapshot.used_ratio >= threshold:
        return f"{snapshot.used_ratio:.1%} of 5h window ≥ {threshold:.0%} threshold"
    if snapshot.reset_time is not None:
        check_now = now or datetime.now(timezone.utc)
        rt = snapshot.reset_time
        if rt.tzinfo is None:
            rt = rt.replace(tzinfo=timezone.utc)
        if check_now >= rt:
            return "5h window has rolled; snapshot stale"
    return None


def fetch_kimi_5h_utilization(
    api_key: str,
    base_url: str = "https://api.moonshot.ai/v1",
    *,
    slug: str = "kimi",
    timeout: float = DEFAULT_TIMEOUT,
    now: datetime | None = None,
) -> UtilSnapshot:
    """Fetch Kimi's 5-hour rolling utilization.

    Endpoint: GET {base_url}/usages
    Auth: Authorization: Bearer <KIMI_API_KEY>

    Modern payload shape (per MoonshotAI/kimi-code#4046):
        {
          "usages": {
            "limit_5h": {"used_ratio": 0.083, "reset_time": "2026-09-22T07:32:31Z"},
            "limit_7d": {...}
          }
        }
    Legacy payload shape (older deployments):
        {
          "usage":     {"limit": "100", "used": "9", "remaining": "91", "resetTime": "..."},
          "limits":     [{"window": {"duration": 300, "timeUnit": "TIME_UNIT_MINUTE"}, "detail": {...}}]
        }
    Both shapes are tolerated; modern takes precedence when present.
    """
    fetched_at = now or datetime.now(timezone.utc)
    url = f"{base_url.rstrip('/')}/usages"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "openspec-model-router/0.14 (utilization)",
            "Accept": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return UtilSnapshot(
                    provider="kimi", slug=slug,
                    used_ratio=0.0, reset_time=None,
                    fetched_at=fetched_at,
                    error=f"HTTP {resp.status}",
                )
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    except (urllib.error.HTTPError, urllib.error.URLError) as e:
        return UtilSnapshot(
            provider="kimi", slug=slug,
            used_ratio=0.0, reset_time=None,
            fetched_at=fetched_at,
            error=str(e),
        )
    except json.JSONDecodeError as e:
        return UtilSnapshot(
            provider="kimi", slug=slug,
            used_ratio=0.0, reset_time=None,
            fetched_at=fetched_at,
            error=f"json_decode: {e}",
        )

    used_ratio, reset_time = _parse_kimi_payload(payload)
    if used_ratio is None:
        return UtilSnapshot(
            provider="kimi", slug=slug,
            used_ratio=0.0, reset_time=None,
            fetched_at=fetched_at,
            error="no_5h_field_in_payload",
            raw=payload,
        )
    return UtilSnapshot(
        provider="kimi", slug=slug,
        used_ratio=used_ratio, reset_time=reset_time,
        fetched_at=fetched_at,
        error=None,
        raw=payload,
    )


def _parse_kimi_payload(payload: dict) -> tuple[float | None, datetime | None]:
    """Extract (used_ratio, reset_time) from a Kimi /usages payload.
    Modern shape first; legacy fallback."""
    # Modern: usages.limit_5h.{used_ratio, reset_time}
    usages = payload.get("usages")
    if isinstance(usages, dict):
        limit_5h = usages.get("limit_5h")
        if isinstance(limit_5h, dict):
            ratio = limit_5h.get("used_ratio")
            if isinstance(ratio, (int, float)) and 0.0 <= ratio <= 1.0:
                rt_str = limit_5h.get("reset_time")
                rt = _parse_iso_or_none(rt_str) if isinstance(rt_str, str) else None
                return float(ratio), rt
    # Legacy: usage.{used, limit, resetTime}
    usage = payload.get("usage")
    if isinstance(usage, dict):
        try:
            used = float(usage.get("used", 0))
            limit = float(usage.get("limit", 0))
            if limit > 0:
                ratio = used / limit
                rt_str = usage.get("resetTime")
                rt = _parse_iso_or_none(rt_str) if isinstance(rt_str, str) else None
                return float(ratio), rt
        except (TypeError, ValueError):
            pass
    # Legacy: limits[] with window.duration=300 → detail.{used, limit}
    limits = payload.get("limits")
    if isinstance(limits, list):
        for entry in limits:
            if not isinstance(entry, dict):
                continue
            window = entry.get("window", {})
            if not isinstance(window, dict):
                continue
            duration = window.get("duration")
            time_unit = window.get("timeUnit")
            if duration == 300 and time_unit == "TIME_UNIT_MINUTE":
                detail = entry.get("detail", {})
                if isinstance(detail, dict):
                    try:
                        used = float(detail.get("used", 0))
                        limit = float(detail.get("limit", 0))
                        if limit > 0:
                            ratio = used / limit
                            rt_str = detail.get("resetTime")
                            rt = _parse_iso_or_none(rt_str) if isinstance(rt_str, str) else None
                            return float(ratio), rt
                    except (TypeError, ValueError):
                        pass
    return None, None


def fetch_minimax_5h_utilization(
    api_key: str,
    base_url: str = "https://api.minimax.io",
    *,
    slug: str = "minimax",
    timeout: float = DEFAULT_TIMEOUT,
    now: datetime | None = None,
) -> UtilSnapshot:
    """Fetch MiniMax's 5-hour rolling utilization.

    Endpoint: GET {base_url}/api/monitor/usage/quota/limit
    Auth: Authorization: Bearer <MINIMAX_API_KEY>

    Payload (per the quota-axi project's captured payload):
        {
          "quota": [
            {"kind": "five_hour", "limit": ..., "usage": ..., "remaining": ...,
             "percentage": 50.0, "reset_time": "2026-09-22T07:32:31Z", ...},
            ...
          ]
        }

    The five-hour window is identified by `kind == "five_hour"`. If the
    payload uses a different marker (e.g. duration=300 like Kimi), we also
    accept that as a fallback. Percentage / (usage / limit) ratios are
    accepted as the numeric signal.
    """
    fetched_at = now or datetime.now(timezone.utc)
    url = f"{base_url.rstrip('/')}/api/monitor/usage/quota/limit"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "openspec-model-router/0.14 (utilization)",
            "Accept": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return UtilSnapshot(
                    provider="minimax", slug=slug,
                    used_ratio=0.0, reset_time=None,
                    fetched_at=fetched_at,
                    error=f"HTTP {resp.status}",
                )
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    except (urllib.error.HTTPError, urllib.error.URLError) as e:
        return UtilSnapshot(
            provider="minimax", slug=slug,
            used_ratio=0.0, reset_time=None,
            fetched_at=fetched_at,
            error=str(e),
        )
    except json.JSONDecodeError as e:
        return UtilSnapshot(
            provider="minimax", slug=slug,
            used_ratio=0.0, reset_time=None,
            fetched_at=fetched_at,
            error=f"json_decode: {e}",
        )

    used_ratio, reset_time = _parse_minimax_payload(payload)
    if used_ratio is None:
        return UtilSnapshot(
            provider="minimax", slug=slug,
            used_ratio=0.0, reset_time=None,
            fetched_at=fetched_at,
            error="no_5h_field_in_payload",
            raw=payload,
        )
    return UtilSnapshot(
        provider="minimax", slug=slug,
        used_ratio=used_ratio, reset_time=reset_time,
        fetched_at=fetched_at,
        error=None,
        raw=payload,
    )


def _parse_minimax_payload(payload: dict) -> tuple[float | None, datetime | None]:
    """Extract (used_ratio, reset_time) from a MiniMax quota/limit payload."""
    quota = payload.get("quota")
    if not isinstance(quota, list):
        return None, None
    for entry in quota:
        if not isinstance(entry, dict):
            continue
        kind = entry.get("kind")
        # Primary signal: kind == "five_hour"
        if kind == "five_hour":
            return _extract_ratio_and_reset(entry)
    # Fallback: window.duration=300
    for entry in quota:
        if not isinstance(entry, dict):
            continue
        window = entry.get("window", {})
        if not isinstance(window, dict):
            continue
        if window.get("duration") == 300:
            return _extract_ratio_and_reset(entry)
    return None, None


def _extract_ratio_and_reset(entry: dict) -> tuple[float | None, datetime | None]:
    """Pull ratio from {percentage, usage/limit} and reset_time from entry."""
    def _to_float(x) -> float | None:
        if isinstance(x, (int, float)):
            return float(x)
        if isinstance(x, str):
            try:
                return float(x)
            except (TypeError, ValueError):
                return None
        return None

    ratio: float | None = None
    pct = entry.get("percentage")
    if isinstance(pct, (int, float)) and 0 <= pct <= 100:
        ratio = float(pct) / 100.0
    elif pct is not None:
        # Some payloads may emit percentage as a 0..1 fraction. Trust 0..1
        # when value is in that range.
        try:
            pct_v = float(pct)
            if 0 <= pct_v <= 1:
                ratio = pct_v
        except (TypeError, ValueError):
            pass
    # Fallback: usage / limit (tolerate numeric strings)
    if ratio is None:
        usage = _to_float(entry.get("usage"))
        limit = _to_float(entry.get("limit"))
        if usage is not None and limit is not None and limit > 0:
            ratio = usage / limit
    if ratio is None:
        return None, None
    rt_str = entry.get("reset_time")
    rt = _parse_iso_or_none(rt_str) if isinstance(rt_str, str) else None
    return float(ratio), rt


def _parse_iso_or_none(s: str) -> datetime | None:
    """Parse an ISO 8601 timestamp; tolerant of the Z-suffix and naive ISO."""
    if not s:
        return None
    try:
        # Replace Z with +00:00 for fromisoformat compatibility.
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        return datetime.fromisoformat(s)
    except ValueError:
        return None


def fetch_for_utilization_check(
    utilization_check: str,
    api_keys: dict[str, str],
    slug: str,
    *,
    timeout: float = DEFAULT_TIMEOUT,
    now: datetime | None = None,
) -> UtilSnapshot:
    """Dispatch a single fetch by utilization_check identifier.

    api_keys: dict mapping provider_key (e.g. "kimi", "minimax") to the
    bearer token to use. The router calls this once per candidate with
    the appropriate key.

    Returns a UtilSnapshot with provider=key (kimi, minimax, ...), slug,
    and used_ratio + reset_time when parseable, or error populated.
    """
    if utilization_check not in UTILIZATION_CHECK_PROVIDERS:
        return UtilSnapshot(
            provider="unknown", slug=slug,
            used_ratio=0.0, reset_time=None,
            fetched_at=now or datetime.now(timezone.utc),
            error=f"unknown utilization_check: {utilization_check!r}",
        )
    provider_key, base_url = UTILIZATION_CHECK_PROVIDERS[utilization_check]
    api_key = api_keys.get(provider_key)
    if not api_key:
        return UtilSnapshot(
            provider=provider_key, slug=slug,
            used_ratio=0.0, reset_time=None,
            fetched_at=now or datetime.now(timezone.utc),
            error=f"no api_key for provider={provider_key!r}",
        )
    if provider_key == "kimi":
        return fetch_kimi_5h_utilization(
            api_key, base_url=base_url, slug=slug,
            timeout=timeout, now=now,
        )
    if provider_key == "minimax":
        return fetch_minimax_5h_utilization(
            api_key, base_url=base_url, slug=slug,
            timeout=timeout, now=now,
        )
    return UtilSnapshot(
        provider=provider_key, slug=slug,
        used_ratio=0.0, reset_time=None,
        fetched_at=now or datetime.now(timezone.utc),
        error=f"fetcher not implemented for provider_key={provider_key!r}",
    )
