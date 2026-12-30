"""Tests for src/openspec_model_router/utilization.py."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest

from openspec_model_router.utilization import (
    DEFAULT_THRESHOLD,
    UtilizationCache,
    UtilSnapshot,
    _parse_iso_or_none,
    _parse_kimi_payload,
    _parse_minimax_payload,
    fetch_for_utilization_check,
    fetch_kimi_5h_utilization,
    fetch_minimax_5h_utilization,
    is_model_under_threshold,
    utilization_blocked_reason,
)


# ---- payload parser tests ----

def test_parse_kimi_modern_payload():
    payload = {
        "usages": {
            "limit_5h": {
                "used_ratio": 0.083,
                "reset_time": "2026-09-22T07:32:31Z",
            }
        }
    }
    ratio, rt = _parse_kimi_payload(payload)
    assert ratio == pytest.approx(0.083)
    assert rt is not None
    assert rt.year == 2026
    assert rt.month == 9
    assert rt.day == 22


def test_parse_kimi_legacy_usage_shape():
    payload = {
        "usage": {
            "used": "23",
            "limit": "100",
            "resetTime": "2026-09-22T07:32:31Z",
        }
    }
    ratio, rt = _parse_kimi_payload(payload)
    assert ratio == pytest.approx(0.23)
    assert rt is not None


def test_parse_kimi_legacy_window_shape():
    payload = {
        "limits": [
            {
                "window": {"duration": 300, "timeUnit": "TIME_UNIT_MINUTE"},
                "detail": {"used": "5", "limit": "100", "resetTime": "2026-09-22T07:32:31Z"},
            }
        ]
    }
    ratio, rt = _parse_kimi_payload(payload)
    assert ratio == pytest.approx(0.05)
    assert rt is not None


def test_parse_minimax_kind_five_hour_payload():
    payload = {
        "quota": [
            {
                "kind": "five_hour",
                "usage": 50.0,
                "limit": 100.0,
                "percentage": 50.0,
                "reset_time": "2026-09-22T07:32:31Z",
            }
        ]
    }
    ratio, rt = _parse_minimax_payload(payload)
    assert ratio == pytest.approx(0.50)
    assert rt is not None


def test_parse_minimax_window_duration_300_payload():
    payload = {
        "quota": [
            {
                "window": {"duration": 300, "timeUnit": "TIME_UNIT_MINUTE"},
                "usage": "5",
                "limit": "100",
            }
        ]
    }
    ratio, rt = _parse_minimax_payload(payload)
    assert ratio == pytest.approx(0.05)


def test_parse_minimax_no_quota_field():
    assert _parse_minimax_payload({"foo": "bar"}) == (None, None)


# ---- is_model_under_threshold matrix ----

def make_snapshot(used_ratio: float, reset_in_minutes: float = 60, **kw) -> UtilSnapshot:
    rt = datetime.now(timezone.utc) + timedelta(minutes=reset_in_minutes)
    return UtilSnapshot(
        provider=kw.get("provider", "test"),
        slug=kw.get("slug", "test"),
        used_ratio=used_ratio,
        reset_time=rt,
        fetched_at=kw.get("fetched_at", datetime.now(timezone.utc)),
        error=kw.get("error"),
    )


def test_is_under_threshold_below_threshold():
    snap = make_snapshot(0.50)
    assert is_model_under_threshold(snap) is True


def test_is_under_threshold_at_threshold_excluded():
    snap = make_snapshot(0.98)
    assert is_model_under_threshold(snap) is False


def test_is_under_threshold_above_threshold_excluded():
    snap = make_snapshot(0.99)
    assert is_model_under_threshold(snap) is False


def test_is_under_threshold_reset_in_past_excluded():
    snap = make_snapshot(0.50, reset_in_minutes=-1)
    assert is_model_under_threshold(snap) is False


def test_is_under_threshold_error_with_none_fail_open_implementation():
    """is_model_under_threshold itself doesn't see ModelDef, so error=None
    means 'no failure signal'. Caller decides fail-open vs fail-closed."""
    snap = make_snapshot(0.50, error="HTTP 503")
    assert is_model_under_threshold(snap) is True  # caller fails-open → eligible


def test_blocked_reason_at_threshold():
    snap = make_snapshot(0.99)
    reason = utilization_blocked_reason(snap)
    assert reason is not None
    assert "98%" in reason


def test_blocked_reason_reset_in_past():
    snap = make_snapshot(0.50, reset_in_minutes=-10)
    reason = utilization_blocked_reason(snap)
    assert reason is not None
    assert "rolled" in reason.lower()


def test_blocked_reason_when_eligible():
    snap = make_snapshot(0.50)
    assert utilization_blocked_reason(snap) is None


# ---- cache tests ----

def test_cache_returns_fresh_snapshot_first_call():
    cache = UtilizationCache()
    now = datetime.now(timezone.utc)
    calls = [0]

    def fetch_fn() -> UtilSnapshot:
        calls[0] += 1
        return UtilSnapshot(
            provider="kimi", slug="kimi-k3",
            used_ratio=0.5,
            reset_time=now + timedelta(hours=4),
            fetched_at=now,
        )

    snap = cache.get_or_fetch("kimi-k3", "kimi", fetch_fn, ttl_seconds=60)
    assert calls[0] == 1
    assert snap.used_ratio == 0.5


def test_cache_reuses_within_ttl():
    cache = UtilizationCache()
    now = datetime.now(timezone.utc)
    calls = [0]

    def fetch_fn() -> UtilSnapshot:
        calls[0] += 1
        return UtilSnapshot(
            provider="kimi", slug="kimi-k3",
            used_ratio=0.5,
            reset_time=now + timedelta(hours=4),
            fetched_at=now,
        )

    cache.get_or_fetch("kimi-k3", "kimi", fetch_fn, ttl_seconds=60)
    snap2 = cache.get_or_fetch("kimi-k3", "kimi", fetch_fn, ttl_seconds=60)
    assert calls[0] == 1
    assert snap2.used_ratio == 0.5


def test_cache_refreshes_after_ttl():
    fake_clock = [datetime(2026, 9, 22, 12, 0, 0, tzinfo=timezone.utc)]
    cache = UtilizationCache(clock=lambda: fake_clock[0])
    calls = [0]

    def fetch_fn() -> UtilSnapshot:
        calls[0] += 1
        return UtilSnapshot(
            provider="kimi", slug="kimi-k3",
            used_ratio=calls[0] * 0.1,  # each call has a different ratio
            reset_time=fake_clock[0] + timedelta(hours=4),
            fetched_at=fake_clock[0],
        )

    cache.get_or_fetch("kimi-k3", "kimi", fetch_fn, ttl_seconds=60)
    # Advance past TTL
    fake_clock[0] += timedelta(seconds=61)
    snap2 = cache.get_or_fetch("kimi-k3", "kimi", fetch_fn, ttl_seconds=60)
    assert calls[0] == 2
    assert snap2.used_ratio == pytest.approx(0.2)


# ---- dispatcher test ----

def test_fetch_for_utilization_check_dispatch_kimi():
    snap = UtilSnapshot(
        provider="kimi", slug="kimi-k3",
        used_ratio=0.5, reset_time=None,
        fetched_at=datetime.now(timezone.utc),
    )
    with patch(
        "openspec_model_router.utilization.fetch_kimi_5h_utilization",
        return_value=snap,
    ) as mock_fn:
        result = fetch_for_utilization_check(
            utilization_check="kimi_coding_5h",
            api_keys={"kimi": "***redacted***"},
            slug="kimi-k3",
        )
    assert result is snap
    mock_fn.assert_called_once()


def test_fetch_for_utilization_check_unknown_check():
    result = fetch_for_utilization_check(
        utilization_check="unknown_5h",
        api_keys={},
        slug="any",
    )
    assert result.error is not None
    assert "unknown" in result.error and "utilization_check" in result.error


def test_fetch_for_utilization_check_no_api_key_returns_error_snapshot():
    result = fetch_for_utilization_check(
        utilization_check="kimi_coding_5h",
        api_keys={},  # no kimi key
        slug="kimi-k3",
    )
    assert result.error is not None
    assert "no api_key" in result.error


# ---- fetch integration tests with mocked urlopen ----

def test_fetch_kimi_5h_utilization_success():
    payload = b'{"usages":{"limit_5h":{"used_ratio":0.91,"reset_time":"2026-09-22T13:00:00Z"}}}'
    import io

    class FakeResp(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): self.close()
        status = 200

    with patch("urllib.request.urlopen", return_value=FakeResp(payload)):
        snap = fetch_kimi_5h_utilization("***redacted***", slug="kimi-k3")
    assert snap.error is None
    assert snap.used_ratio == pytest.approx(0.91)
    assert snap.reset_time is not None


def test_fetch_kimi_5h_utilization_http_error_returns_error_snapshot():
    import urllib.error

    with patch(
        "urllib.request.urlopen",
        side_effect=urllib.error.HTTPError("u", 503, "unavailable", {}, None),
    ):
        snap = fetch_kimi_5h_utilization("***redacted***", slug="kimi-k3")
    assert snap.error is not None
    assert "503" in snap.error


def test_fetch_minimax_5h_utilization_success():
    payload = b'{"quota":[{"kind":"five_hour","percentage":96.5,"reset_time":"2026-09-22T13:00:00Z"}]}'
    import io

    class FakeResp(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): self.close()
        status = 200

    with patch("urllib.request.urlopen", return_value=FakeResp(payload)):
        snap = fetch_minimax_5h_utilization("***redacted***", slug="minlm-M3")
    assert snap.error is None
    # 96.5 / 100 = 0.965
    assert snap.used_ratio == pytest.approx(0.965)
    assert snap.reset_time is not None


def test_fetch_minimax_5h_utilization_no_5h_field():
    payload = b'{"quota":[{"kind":"unrelated","percentage":50.0}]}'
    import io

    class FakeResp(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): self.close()
        status = 200

    with patch("urllib.request.urlopen", return_value=FakeResp(payload)):
        snap = fetch_minimax_5h_utilization("***redacted***", slug="minlm-M3")
    assert snap.error is not None
    assert "no_5h_field" in snap.error


# ---- helper iso parser ----

def test_parse_iso_helper_z_suffix():
    result = _parse_iso_or_none("2026-09-22T13:00:00Z")
    assert result is not None
    assert result.tzinfo is not None


def test_parse_iso_helper_invalid_returns_none():
    assert _parse_iso_or_none("not an iso timestamp") is None
    assert _parse_iso_or_none("") is None
