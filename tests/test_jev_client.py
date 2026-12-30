"""Tests for the Jev HTTP client + question/answer helpers (Group 2)."""
from __future__ import annotations

import json
from unittest import mock

import pytest

from openspec_model_router import jev_client


def _http_response(code: int, body: dict | str = ""):
    """Build a fake urllib HTTP response for urlopen."""
    resp = mock.Mock()
    resp.read = mock.Mock(return_value=json.dumps(body).encode("utf-8") if isinstance(body, dict) else body.encode("utf-8"))
    resp.__enter__ = mock.Mock(return_value=resp)
    resp.__exit__ = mock.Mock(return_value=False)
    return resp, code


def test_evaluate_requires_api_key():
    with pytest.raises(jev_client.JevAuthError):
        jev_client.evaluate("state", {"difficulty": {"type": "noul", "instructions": "x"}})


def test_evaluate_requires_non_empty_questions():
    with pytest.raises(jev_client.JevValidationError):
        jev_client.evaluate("state", {}, api_key="k")


def test_evaluate_noul_response_parsing():
    raw_response = {
        "answers": {
            "main": {"noul": 0.87, "criteria": {"true": "yes", "false": "no"}}
        }
    }
    resp_obj, _ = _http_response(200, raw_response)
    with mock.patch("urllib.request.urlopen", return_value=resp_obj):
        result = jev_client.evaluate(
            "the state", {"main": jev_client._build_noul("Is this urgent?")},
            api_key="test-key",
        )
    assert result == raw_response
    ans = jev_client.parse_answer("noul", result["answers"]["main"])
    assert isinstance(ans, jev_client.NoulAnswer)
    assert ans.noul == 0.87
    assert ans.as_bool(threshold=0.5) is True
    assert ans.as_bool(threshold=0.9) is False


def test_evaluate_choice_response_parsing():
    raw_response = {
        "answers": {
            "main": {"choice": "billing", "probabilities": {"billing": 0.7, "technical": 0.2, "sales": 0.1}, "confidence": 0.7}
        }
    }
    resp_obj, _ = _http_response(200, raw_response)
    with mock.patch("urllib.request.urlopen", return_value=resp_obj):
        result = jev_client.evaluate(
            "state", {"main": jev_client._build_choice("Which team?", {"billing": "Billing", "technical": "Tech", "sales": "Sales"})},
            api_key="test-key",
        )
    ans = jev_client.parse_answer("choice", result["answers"]["main"])
    assert isinstance(ans, jev_client.ChoiceAnswer)
    assert ans.choice == "billing"
    assert ans.confidence == 0.7


def test_evaluate_score_response_parsing():
    raw_response = {
        "answers": {
            "main": {"score": 1.5, "legend": ["easy", "medium", "hard"], "probabilities": [0.2, 0.6, 0.2], "confidence": 0.6}
        }
    }
    resp_obj, _ = _http_response(200, raw_response)
    with mock.patch("urllib.request.urlopen", return_value=resp_obj):
        result = jev_client.evaluate(
            "state", {"main": jev_client._build_score("How hard?", ["easy", "medium", "hard"])},
            api_key="test-key",
        )
    ans = jev_client.parse_answer("score", result["answers"]["main"])
    assert isinstance(ans, jev_client.ScoreAnswer)
    assert ans.score == 1.5
    assert ans.legend == ["easy", "medium", "hard"]


def test_build_score_requires_two_levels():
    with pytest.raises(ValueError):
        jev_client._build_score("How hard?", ["only"])


def test_evaluate_request_shape():
    captured = {}

    def fake_urlopen(req, timeout=None):
        captured["url"] = req.full_url
        captured["headers"] = dict(req.headers)
        captured["body"] = json.loads(req.data.decode("utf-8"))
        captured["method"] = req.method
        resp_obj = mock.Mock()
        resp_obj.read = mock.Mock(return_value=b'{"answers": {"x": {"noul": 0.5}}}')
        resp_obj.__enter__ = mock.Mock(return_value=resp_obj)
        resp_obj.__exit__ = mock.Mock(return_value=False)
        return resp_obj

    with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
        jev_client.evaluate(
            "the state",
            {"x": jev_client._build_noul("Q?")},
            api_key="my-key",
            model="jev-latest",
        )
    assert captured["url"].endswith("/v1/systemone")
    assert captured["method"] == "POST"
    assert captured["headers"]["Authorization"] == "Bearer my-key"
    assert captured["body"]["model"] == "jev-latest"
    assert captured["body"]["state"] == "the state"
    assert "x" in captured["body"]["questions"]


def test_evaluate_401_raises_auth_error_no_retry():
    err = mock.Mock()
    err.code = 401
    err.read = mock.Mock(return_value=b'{"error": "bad key"}')
    http_err = mock.Mock(spec_set=["code", "read"])
    http_err.code = 401
    http_err.read = mock.Mock(return_value=b'{"error": "bad key"}')

    def fake_urlopen(req, timeout=None):
        raise jev_client.urllib.error.HTTPError(
            url=req.full_url, code=401, msg="Unauthorized", hdrs={}, fp=mock.Mock(read=lambda: b'{"error":"bad key"}')
        )

    with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
        with pytest.raises(jev_client.JevAuthError):
            jev_client.evaluate("s", {"x": {"type": "noul", "instructions": "q"}}, api_key="bad")


def test_evaluate_422_raises_validation_error_no_retry():
    def fake_urlopen(req, timeout=None):
        raise jev_client.urllib.error.HTTPError(
            url=req.full_url, code=422, msg="Bad", hdrs={}, fp=mock.Mock(read=lambda: b'{"error":"bad q"}')
        )

    with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
        with pytest.raises(jev_client.JevValidationError):
            jev_client.evaluate("s", {"x": {"type": "noul", "instructions": "q"}}, api_key="k")


def test_evaluate_429_retries_then_raises():
    """429 should be retried 3 times then raise JevRateLimitError."""
    call_count = {"n": 0}

    def fake_urlopen(req, timeout=None):
        call_count["n"] += 1
        raise jev_client.urllib.error.HTTPError(
            url=req.full_url, code=429, msg="Slow down", hdrs={}, fp=mock.Mock(read=lambda: b'{"error":"rate"}')
        )

    with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen), \
         mock.patch("time.sleep") as fake_sleep:
        with pytest.raises(jev_client.JevRateLimitError):
            jev_client.evaluate("s", {"x": {"type": "noul", "instructions": "q"}}, api_key="k")
    assert call_count["n"] == 4  # 1 initial + 3 retries
    assert fake_sleep.call_count == 3  # backoff fires between retries


def test_evaluate_429_then_success():
    """429 twice, then 200 — should succeed after backoff."""
    call_count = {"n": 0}

    def fake_urlopen(req, timeout=None):
        call_count["n"] += 1
        if call_count["n"] <= 2:
            raise jev_client.urllib.error.HTTPError(
                url=req.full_url, code=429, msg="rate", hdrs={}, fp=mock.Mock(read=lambda: b'{}')
            )
        resp_obj = mock.Mock()
        resp_obj.read = mock.Mock(return_value=b'{"answers":{"x":{"noul":0.4}}}')
        resp_obj.__enter__ = mock.Mock(return_value=resp_obj)
        resp_obj.__exit__ = mock.Mock(return_value=False)
        return resp_obj

    with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen), \
         mock.patch("time.sleep"):
        result = jev_client.evaluate("s", {"x": {"type": "noul", "instructions": "q"}}, api_key="k")
    assert call_count["n"] == 3
    assert result["answers"]["x"]["noul"] == 0.4


def test_mcp_version_returns_installed_version():
    # mcp is installed in the test venv (pyproject dependency).
    v = jev_client.mcp_version()
    parts = v.split(".")
    assert parts[0].isdigit()
