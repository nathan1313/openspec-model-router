"""Jev (TypeSafe AI System One) HTTP client and question/answer shapes.

Three primitives in one /v1/systemone call:
- noul   — yes/no probability in [0..1]
- choice — pick one of up to 255 options, with full distribution
- score  — weighted value across 2..10 ordered levels

Auth: bearer token from TYPESAFE_API_KEY.
Pricing: $0.042 / 1M input tokens; output is free.
Retry: 429 + 5xx with backoff 1s/2s/4s; no retry on 401/422.
"""
from __future__ import annotations

import importlib.metadata as _md
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Optional

JEV_INPUT_COST_PER_TOKEN_USD: float = 0.042 / 1_000_000.0
DEFAULT_BASE_URL: str = "https://api.typesafe.ai"
_RETRY_BACKOFFS: tuple[float, ...] = (1.0, 2.0, 4.0)
_DEFAULT_TIMEOUT: float = 30.0
_DEFAULT_MODEL: str = "jev-latest"


class JevError(Exception):
    """Base Jev error. Carries status_code + parsed body when available."""

    def __init__(self, message: str, status_code: int | None = None, body: Any = None):
        super().__init__(message)
        self.status_code = status_code
        self.body = body


class JevAuthError(JevError):
    """401 — bad/expired key. Never retried."""


class JevValidationError(JevError):
    """422 — caller bug (bad question shape). Never retried."""


class JevRateLimitError(JevError):
    """429 — retried with backoff before raising."""


class JevServerError(JevError):
    """5xx — retried with backoff before raising."""


@dataclass
class NoulAnswer:
    noul: float
    criteria: dict[str, str] | None = None

    def as_bool(self, threshold: float = 0.5) -> bool:
        return self.noul >= threshold


@dataclass
class ChoiceAnswer:
    choice: str
    probabilities: dict[str, float]
    confidence: float = 0.0


@dataclass
class ScoreAnswer:
    score: float
    legend: list[str]
    probabilities: list[float]
    confidence: float = 0.0


def _build_noul(instructions: str, criteria_true: str | None = None, criteria_false: str | None = None) -> dict:
    q: dict[str, Any] = {"type": "noul", "instructions": instructions}
    crit: dict[str, str] = {}
    if criteria_true is not None:
        crit["true"] = criteria_true
    if criteria_false is not None:
        crit["false"] = criteria_false
    if crit:
        q["criteria"] = crit
    return q


def _build_choice(instructions: str, criteria: dict[str, str]) -> dict:
    return {"type": "choice", "instructions": instructions, "criteria": criteria}


def _build_score(instructions: str, criteria: list[str]) -> dict:
    if len(criteria) < 2:
        raise ValueError("score question requires at least 2 levels")
    return {"type": "score", "instructions": instructions, "criteria": criteria}


def _request_json(url: str, payload: dict, headers: dict, timeout: float) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def evaluate(
    state: str,
    questions: dict[str, dict],
    *,
    api_key: str | None = None,
    model: str = _DEFAULT_MODEL,
    base_url: str = DEFAULT_BASE_URL,
    timeout: float = _DEFAULT_TIMEOUT,
) -> dict:
    """One /v1/systemone call returning all answers in one response.

    `state` is free-form context the model reads to inform its judgments.
    `questions` maps question_id → question dict (see _build_* helpers).
    Returns the parsed response dict; the per-question answers are in
    response["answers"][question_id].

    Retries on 429 and 5xx with backoff 1s/2s/4s; never retries 401/422.
    """
    if not api_key:
        raise JevAuthError("TYPESAFE_API_KEY is required", status_code=401)
    if not questions:
        raise JevValidationError("questions dict must be non-empty", status_code=422)

    url = f"{base_url.rstrip('/')}/v1/systemone"
    payload = {"state": state, "model": model, "questions": questions}
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    last_exc: JevError | None = None
    for attempt in range(len(_RETRY_BACKOFFS) + 1):
        try:
            return _request_json(url, payload, headers, timeout)
        except urllib.error.HTTPError as e:
            body_text = e.read().decode("utf-8", errors="replace")
            try:
                body = json.loads(body_text)
            except json.JSONDecodeError:
                body = body_text
            err = JevError(f"HTTP {e.code}", status_code=e.code, body=body)
            if e.code == 401:
                raise JevAuthError(str(err), status_code=e.code, body=body) from e
            if e.code == 422:
                raise JevValidationError(str(err), status_code=e.code, body=body) from e
            if e.code == 429:
                last_exc = JevRateLimitError(str(err), status_code=e.code, body=body)
            elif 500 <= e.code < 600:
                last_exc = JevServerError(str(err), status_code=e.code, body=body)
            else:
                raise err from e
        except urllib.error.URLError as e:
            last_exc = JevServerError(f"network error: {e}", status_code=None, body=None)
        if attempt < len(_RETRY_BACKOFFS):
            time.sleep(_RETRY_BACKOFFS[attempt])
    assert last_exc is not None
    raise last_exc


def parse_answer(question_type: str, raw: dict) -> Any:
    """Dispatch a single question's raw response to the right typed answer."""
    if question_type == "noul":
        return NoulAnswer(noul=float(raw.get("noul", 0.0)), criteria=raw.get("criteria"))
    if question_type == "choice":
        return ChoiceAnswer(
            choice=str(raw.get("choice", "")),
            probabilities=dict(raw.get("probabilities", {})),
            confidence=float(raw.get("confidence", 0.0)),
        )
    if question_type == "score":
        return ScoreAnswer(
            score=float(raw.get("score", 0.0)),
            legend=list(raw.get("legend", [])),
            probabilities=list(raw.get("probabilities", [])),
            confidence=float(raw.get("confidence", 0.0)),
        )
    raise JevValidationError(f"unknown question_type: {question_type}", status_code=422)


def mcp_version() -> str:
    """Return the installed mcp package version (used for the startup pin check).

    The mcp 2.x package no longer exposes __version__ as a module attribute,
    so we go through importlib.metadata which works on every modern Python.
    """
    try:
        return _md.version("mcp")
    except _md.PackageNotFoundError:
        return "0.0.0+unknown"
