"""Bootstrap capability_axes from public benchmark sources.

Reads two free, no-auth data sources:

1. **OpenRouter `/api/v1/models`** — for paid/proprietary models. Parses
   the ``description`` text field for benchmark tokens and the
   ``context_length`` field for the ``long_context`` axis.
2. **HuggingFace Open LLM Leaderboard v2 dataset** — for community
   open-weight models. Reads dated JSON files with ``acc_norm,none``
   per benchmark (mmlu, bbh, gpqa, ifeval, math_hard, etc.).

Neither fetch writes to ``config.yaml`` — the bootstrap returns a
``BootstrapSuggestion`` that the operator reviews and merges manually.
"""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Literal

# CANONICAL_AXES is defined in config.py. Importing here would risk a
# cycle; we hard-code the canonical names so the bootstrap module
# remains independently testable.
from .config import CANONICAL_AXES  # noqa: E402

DEFAULT_OR_URL = "https://openrouter.ai/api/v1/models"
DEFAULT_HF_INDEX_URL = (
    "https://huggingface.co/api/datasets/open-llm-leaderboard/results"
)
DEFAULT_HF_RESOLVE_BASE = (
    "https://huggingface.co/datasets/open-llm-leaderboard/results/resolve/main"
)

# Long-context inference thresholds (matched on OpenRouter context_length).
_LONG_CONTEXT_HIGH = 100_000
_LONG_CONTEXT_MID = 32_000

# Benchmark tokens -> CANONICAL_AXES name. First match in lowercase
# description wins. Tokens are matched as whole words (case-insensitive).
_DESCRIPTION_BENCHMARK_TO_AXIS: dict[str, str] = {
    "humaneval": "code_generation",
    "livecodebench": "code_generation",
    "live codebench": "code_generation",
    "mbpp": "code_generation",
    "swe-bench": "code_generation",
    "swe bench": "code_generation",
    "codexglue": "code_generation",
    "alphacode": "code_generation",
    "mmlu": "factual_knowledge",
    "mmlu-pro": "factual_knowledge",
    "mmlu pro": "factual_knowledge",
    "multichallenge": "instruction_following",
    "longbench": "long_context",
    "long bench": "long_context",
    "long context": "long_context",
    "long-context": "long_context",
    "longcontext": "long_context",
    "ruler": "long_context",
    "locobench": "long_context",
    "gsm8k": "math",
    "math": "math",
    "gsm": "math",
    "gpqa": "reasoning",
    "bbh": "reasoning",
    "ifeval": "instruction_following",
    "toolbench": "tool_use",
    "gorilla": "tool_use",
    "bfcl": "tool_use",
}

# HuggingFace leaderboard benchmark key (post-strip "leaderboard_") -> axis.
# This is authoritative: HF data is structured, no parsing required.
_HF_BENCHMARK_TO_AXIS: dict[str, str] = {
    "arc_challenge": "reasoning",
    "bbh": "reasoning",
    "gpqa": "reasoning",
    "ifeval": "instruction_following",
    "math_hard": "math",
    "math": "math",
    "musr": "reasoning",
    "mmlu_pro": "factual_knowledge",
    "mmlu": "factual_knowledge",
    "winogrande": "instruction_following",
    "truthfulqa": "factual_knowledge",
    "hellaswag": "reasoning",
    "drop": "reasoning",
}


class BootstrapError(Exception):
    """Base error for bootstrap module."""


class BootstrapNetworkError(BootstrapError):
    """HTTP fetch failed (timeout, 5xx, connection refused)."""


class BootstrapConfigError(BootstrapError):
    """Invalid slug or config passed to bootstrap."""


@dataclass(frozen=True)
class BootstrapSuggestion:
    """Operator review of one model's bootstrap-derived capability_axes."""

    slug: str
    matched_source: Literal["openrouter", "huggingface", "none"]
    matched_model_id: str | None
    capability_axes: dict[str, float]
    missing_axes: list[str]
    notes: list[str] = field(default_factory=list)

    def to_yaml_block(self) -> str:
        """Render as a YAML block ready to paste under `capability_axes:`."""
        if not self.capability_axes:
            return f"    # {self.slug}: no axes\n    {{}}"
        lines = [f"    # {self.slug} (source: {self.matched_source})"]
        for axis, value in sorted(self.capability_axes.items()):
            lines.append(f"    {axis}: {round(value, 3)}")
        return "\n".join(lines)


def _infer_long_context(context_length: int | None) -> float | None:
    """Map OpenRouter context_length to a long_context axis score.

    Returns ``None`` if no signal is available.
    """
    if context_length is None:
        return None
    if context_length >= _LONG_CONTEXT_HIGH:
        return 0.9
    if context_length >= _LONG_CONTEXT_MID:
        return 0.7
    return 0.5


def _normalize_openrouter_slug(slug: str) -> tuple[str, str | None]:
    """Strip the OpenRouter `:variant` suffix.

    Returns ``(canonical_slug, variant_or_none)``.
    """
    if ":" in slug:
        canonical, variant = slug.split(":", 1)
        return canonical, variant
    return slug, None


def _axes_from_description(description: str) -> dict[str, float]:
    """Parse OpenRouter description text for benchmark tokens.

    Each unique axis match becomes 0.7 (cap). Multiple descriptions
    referencing the same axis don't stack — the operator can edit up.
    """
    if not description:
        return {}
    text = description.lower()
    matched: dict[str, float] = {}
    for token, axis in _DESCRIPTION_BENCHMARK_TO_AXIS.items():
        # Whole-word match. ``-`` inside the token acts as a separator.
        pattern = r"(?:^|\b|[^a-z0-9])" + re.escape(token) + r"(?:$|\b|[^a-z0-9])"
        if re.search(pattern, text):
            # If we already matched a stronger token for this axis, keep
            # the existing value (deterministic: first-in-mapping wins).
            matched.setdefault(axis, 0.7)
    return matched


def _http_get_json(url: str, *, timeout_s: float) -> Any:
    """GET ``url`` and parse the response as JSON.

    Raises ``BootstrapNetworkError`` for any HTTP or network failure
    other than 404 (which raises ``BootstrapError`` with a specific
    message so callers can distinguish).
    """
    req = urllib.request.Request(url, headers={"User-Agent": "openspec-model-router/bootstrap"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
            raw = resp.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise BootstrapError(f"404 not found: {url}") from e
        raise BootstrapNetworkError(f"HTTP {e.code} for {url}") from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise BootstrapNetworkError(f"network error fetching {url}: {e}") from e
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        raise BootstrapNetworkError(f"invalid JSON from {url}: {e}") from e


def fetch_openrouter_models(
    url: str = DEFAULT_OR_URL, *, timeout_s: float = 15.0
) -> list[dict[str, Any]]:
    """Fetch the OpenRouter model catalog.

    Returns a list of raw model dicts as the endpoint emits them.
    Raises ``BootstrapNetworkError`` on any HTTP failure (including 5xx).
    """
    payload = _http_get_json(url, timeout_s=timeout_s)
    if not isinstance(payload, dict) or "data" not in payload:
        raise BootstrapNetworkError(f"unexpected OpenRouter payload shape: {type(payload).__name__}")
    models = payload["data"]
    if not isinstance(models, list):
        raise BootstrapNetworkError("OpenRouter `data` is not a list")
    return models


def _hf_index_to_slugs(payload: Any) -> list[str]:
    """Convert the HF datasets listing payload to a flat list of org/model paths.

    The HF API returns ``siblings`` with ``rfilename`` paths like
    ``01-ai/Yi-1.5-9B/results_2024.json``. We extract unique ``org/model``
    prefixes (first two path segments).
    """
    if not isinstance(payload, dict):
        return []
    out: set[str] = set()
    for sib in payload.get("siblings", []):
        rfn = sib.get("rfilename", "")
        if "/" in rfn:
            parts = rfn.split("/", 2)
            if len(parts) >= 2:
                out.add(f"{parts[0]}/{parts[1]}")
    return sorted(out)


def fetch_hf_leaderboard_index(
    url: str = DEFAULT_HF_INDEX_URL, *, timeout_s: float = 15.0
) -> list[str]:
    """List the HF leaderboard ``org/model`` slugs."""
    payload = _http_get_json(url, timeout_s=timeout_s)
    return _hf_index_to_slugs(payload)


def _pick_latest_hf_json(slugs_files: list[str], org_model: str) -> str | None:
    """From a list of rfilename strings, pick the latest dated one for org_model."""
    prefix = f"{org_model}/results_"
    matches = [f for f in slugs_files if f.startswith(prefix)]
    if not matches:
        return None
    # Sort lexicographically by full rfilename — the ISO timestamp string
    # sorts correctly as text.
    return sorted(matches)[-1]


def _parse_hf_scores(payload: Any) -> dict[str, float] | None:
    """Extract ``{benchmark_name: acc_norm}`` from a HF leaderboard JSON.

    Returns None if the payload isn't shaped like a results document.
    """
    if not isinstance(payload, dict):
        return None
    results = payload.get("results")
    if not isinstance(results, dict):
        return None
    out: dict[str, float] = {}
    for bench_name, bench_data in results.items():
        if not isinstance(bench_data, dict):
            continue
        val = bench_data.get("acc_norm,none")
        if isinstance(val, (int, float)):
            # Strip the `leaderboard_` prefix so we can match against the map.
            key = bench_name
            if key.startswith("leaderboard_"):
                key = key[len("leaderboard_"):]
            out[key] = float(val)
    return out


def fetch_hf_leaderboard_scores(
    org_model: str,
    *,
    resolve_base: str = DEFAULT_HF_RESOLVE_BASE,
    index_url: str = DEFAULT_HF_INDEX_URL,
    timeout_s: float = 15.0,
) -> dict[str, float] | None:
    """Fetch and return the most recent dated JSON scores for ``org_model``.

    Returns None if the slug isn't in the HF dataset or no dated file
    exists. Raises ``BootstrapNetworkError`` only on transport failure
    to the resolve CDN; 404 from the resolve call returns None.
    """
    index = fetch_hf_leaderboard_index(index_url, timeout_s=timeout_s)
    if org_model not in index:
        return None
    # Need the actual rfilenames list (not just unique slugs).
    payload = _http_get_json(index_url, timeout_s=timeout_s)
    slugs_files = [
        sib.get("rfilename", "")
        for sib in (payload.get("siblings", []) if isinstance(payload, dict) else [])
    ]
    latest = _pick_latest_hf_json(slugs_files, org_model)
    if not latest:
        return None
    # urllib-encoded slash inside org_model.
    from urllib.parse import quote
    encoded = quote(latest, safe="/")
    url = f"{resolve_base}/{encoded}"
    try:
        payload = _http_get_json(url, timeout_s=timeout_s)
    except BootstrapError as e:
        # 404 = no dated file (shouldn't happen if index listed it), but
        # treat as no signal rather than hard error.
        if "404" in str(e):
            return None
        raise
    return _parse_hf_scores(payload)


def _find_or_model(slug: str, or_models: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Find a model in the OpenRouter catalog by slug.

    Tries full-slug match first (after ``:variant`` strip), then
    last-segment match (e.g., ``anthropic/claude-sonnet-4.5`` matches
    if the OR id is ``claude-sonnet-4.5``). Last-segment is a fallback
    so that ``meta-llama/Llama-3-70B`` can match an OR entry that
    happens to omit the provider.
    """
    canonical, _ = _normalize_openrouter_slug(slug)
    last = canonical.split("/", 1)[-1] if "/" in canonical else canonical
    full_match = None
    last_match = None
    for m in or_models:
        m_id = m.get("id", "")
        if m_id == canonical:
            return m  # exact full-slug match wins immediately.
        if m_id == slug:
            return m
        if m_id == last:
            last_match = m
        elif full_match is None and last.lower() in m_id.lower():
            full_match = m
    return full_match or last_match


def _default_axes_dict() -> dict[str, float]:
    return {axis: 0.5 for axis in CANONICAL_AXES}


def bootstrap_axes_for_slug(
    slug: str,
    *,
    or_models: list[dict[str, Any]] | None = None,
    hf_index: list[str] | None = None,
    hf_scores_cache: dict[str, dict[str, float] | None] | None = None,
    resolve_base: str = DEFAULT_HF_RESOLVE_BASE,
    timeout_s: float = 15.0,
) -> BootstrapSuggestion:
    """Compute the bootstrap suggestion for a single slug.

    Strategy: try OpenRouter first (full match OR last-segment match).
    If that yields axes AND a context_length, return. Otherwise,
    fall back to HuggingFace. If both yield nothing, return axes
    all at 0.5 with a "no public signal" note.
    """
    if not slug or not slug.strip():
        raise BootstrapConfigError("slug must be non-empty")

    axes = _default_axes_dict()
    missing = list(CANONICAL_AXES)
    matched_source: Literal["openrouter", "huggingface", "none"] = "none"
    matched_id: str | None = None
    notes: list[str] = []

    # -------- OpenRouter --------
    if or_models:
        m = _find_or_model(slug, or_models)
        if m:
            desc = m.get("description") or ""
            ctx = m.get("context_length")
            from_desc = _axes_from_description(desc)
            for axis, val in from_desc.items():
                if axis in axes:
                    axes[axis] = val
                    if axis in missing:
                        missing.remove(axis)
            ctx_axis = _infer_long_context(ctx)
            if ctx_axis is not None and "long_context" in missing:
                axes["long_context"] = ctx_axis
                missing.remove("long_context")
            matched_source = "openrouter"
            matched_id = m.get("id")
            if desc:
                notes.append(f"openrouter description matched ({len(desc)} chars)")

    # -------- HuggingFace fallback --------
    if missing and (hf_index is not None):
        # Try matching the slug against HF index case-insensitively.
        slug_lower = slug.lower()
        hf_candidate = None
        for candidate in hf_index:
            if candidate.lower() == slug_lower:
                hf_candidate = candidate
                break
        # Fallback: strip provider from slug before matching.
        if not hf_candidate and "/" in slug:
            tail = slug.split("/", 1)[1].lower()
            for candidate in hf_index:
                if candidate.lower().endswith("/" + tail):
                    hf_candidate = candidate
                    break
        if hf_candidate:
            cache = hf_scores_cache if hf_scores_cache is not None else {}
            scores = cache.get(hf_candidate)
            if scores is None and hf_candidate not in cache:
                scores = fetch_hf_leaderboard_scores(
                    hf_candidate, resolve_base=resolve_base, timeout_s=timeout_s,
                )
                cache[hf_candidate] = scores
            if scores:
                for bench_key, val in scores.items():
                    axis = _HF_BENCHMARK_TO_AXIS.get(bench_key)
                    if axis and axis in axes:
                        axes[axis] = val
                        if axis in missing:
                            missing.remove(axis)
                matched_source = "huggingface"
                matched_id = hf_candidate
                notes.append(f"huggingface leaderboard matched {len(scores)} benchmarks")

    if matched_source == "none":
        notes.append("no public signal for slug")

    return BootstrapSuggestion(
        slug=slug,
        matched_source=matched_source,
        matched_model_id=matched_id,
        capability_axes=axes,
        missing_axes=missing,
        notes=notes,
    )
