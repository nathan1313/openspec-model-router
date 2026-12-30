"""Configuration loader for openspec-model-router.

Reads ~/.config/openspec-model-router/config.yaml (or ~/.openspec-model-router/config.yaml)
and validates it against the operator-facing schema, including direct-provider
enforcement for subscription models and provider/slug blocklist rules.
"""
from __future__ import annotations

import os
import re
import stat
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover
    yaml = None

DEFAULT_CONFIG_PATH = Path("~/.openspec-model-router/config.yaml").expanduser()
DEFAULT_LOG_DIR = Path("~/.openspec-model-router/logs").expanduser()
DEFAULT_JEV_MODEL = "jev-latest"


def resolve_config_path(explicit: str | Path | None = None) -> Path:
    """Resolve the config file path with this precedence:

    1. Explicit argument (CLI --config flag, programmatic call).
    2. $OPENSPEC_MODEL_ROUTER_CONFIG env var.
    3. $XDG_CONFIG_HOME/openspec-model-router/config.yaml (XDG Base Directory).
    4. ~/.openspec-model-router/config.yaml (legacy default).

    Returns the first path that exists; if none exist, returns the XDG
    path so error messages point at a writable location.
    """
    if explicit is not None:
        return Path(explicit).expanduser()
    env = os.environ.get("OPENSPEC_MODEL_ROUTER_CONFIG")
    if env:
        return Path(env).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME", "~/.config")
    xdg_path = Path(xdg).expanduser() / "openspec-model-router" / "config.yaml"
    if xdg_path.exists():
        return xdg_path
    if DEFAULT_CONFIG_PATH.exists():
        return DEFAULT_CONFIG_PATH
    return xdg_path


def resolve_log_dir(explicit: str | Path | None = None) -> Path:
    """Resolve the log directory with this precedence:

    1. Explicit argument.
    2. $OPENSPEC_MODEL_ROUTER_LOG_DIR env var.
    3. $XDG_DATA_HOME/openspec-model-router/logs (XDG Base Directory).
    4. ~/.openspec-model-router/logs (legacy default).
    """
    if explicit is not None:
        return Path(explicit).expanduser()
    env = os.environ.get("OPENSPEC_MODEL_ROUTER_LOG_DIR")
    if env:
        return Path(env).expanduser()
    xdg = os.environ.get("XDG_DATA_HOME", "~/.local/share")
    xdg_path = Path(xdg).expanduser() / "openspec-model-router" / "logs"
    if xdg_path.exists():
        return xdg_path
    return DEFAULT_LOG_DIR

# Subscription models must go direct, never via openrouter.
SUBSCRIPTION_MODEL_PREFIXES: tuple[str, ...] = ("minimax", "minimaxi", "kimi")
# Claude and Anthropic are project-wide hard blocks.
CLAUDE_MODEL_PREFIXES: tuple[str, ...] = ("claude", "anthropic")
CLAUDE_PROVIDER_NAMES: frozenset[str] = frozenset({"claude", "anthropic"})

# B3 fix: mcp SDK version pin.
MCP_REQUIRED_MIN: tuple[int, ...] = (2, 2)
MCP_REQUIRED_MAX_EXCLUSIVE: tuple[int, ...] = (3, 0)

# Canonical capability axes for the router's soft axes-match step.
# Each axis maps to a public benchmark family; operator-declared
# model scores (0.0-1.0) are matched against Jev's per-task
# characterization. See design.md (add-capability-matching change)
# for the rationale + benchmark source mapping.
CANONICAL_AXES: tuple[str, ...] = (
    "code_generation",      # HumanEval, MBPP, LiveCodeBench
    "code_understanding",   # SWE-bench Verified
    "long_context",         # LongBench, LoCoBench, RULER (100K+ tokens)
    "reasoning",            # GPQA, BBH, MATH
    "math",                 # GSM8K, MATH, AIME
    "tool_use",             # BFCL, ToolBench
    "instruction_following",  # IFEval, MultiChallenge
    "factual_knowledge",    # MMLU, GPQA
)


@dataclass(frozen=True)
class ModelDef:
    provider: str
    slug: str
    cost_class: str  # "subscription" | "paid"
    cost_per_1k_input_usd: float
    cost_per_1k_output_usd: float
    capability_tags: tuple[str, ...] = ()
    enabled: bool = True
    tier: int = 2  # 1=frontier, 2=mid, 3=budget
    capability_axes: tuple[tuple[str, float], ...] = ()  # frozen dict-as-tuple
    # v0.12.0+: published quality score from data/model_benchmarks.yaml.
    # **Deprecated in v0.14.0** — kept for backward compat. The legacy
    # value is in [0.5, 1.0] (post-shrinkage). New code should use
    # published_quality_aa_score (0-100, AA-equivalent) + confidence.
    published_quality_score: float | None = None
    # v0.14.0+: AA-equivalent quality score (0-100, unscaled weighted
    # average). Matches Artificial Analysis Intelligence Index scale.
    # None means "no published data" — model is not penalized.
    published_quality_aa_score: float | None = None
    # v0.14.0+: confidence in the aa_score. Linear n_avail / n_sources,
    # halved if <40%. Independent of the score itself.
    published_quality_confidence: float = 0.0
    # v0.13.0+: per-AA-category composites for task-aware re-weighting.
    # Keys are category names ("agents", "coding", "general", "scientific").
    # v0.14.0+: values are now 0-100 (AA scale, unscaled). 0.0 means
    # "no data in this category" — distinct from "low score".
    published_quality_categories: dict[str, float] = field(default_factory=dict)
    published_quality_coverage: str = "0/0"
    # v0.14.0+ (add-subscription-utilization-gate): subscription-only
    # models can be opted into a per-provider quota gate. Recognized
    # values:
    #   None                  → no quota check (default; paid models).
    #   "kimi_coding_5h"      → hit Kimi's GET /usages for the 5h window.
    #   "minimax_coding_5h"   → hit MiniMax's GET /api/monitor/usage/quota/limit
    #                           for the 5h window.
    # See src/openspec_model_router/utilization.py for endpoint shapes.
    # utilization_throttle_seconds: cache TTL per (slug, provider) pair,
    #   default 60s. utilization_fail_open: on HTTP/parse error, treat
    #   the model as below threshold (True) or as blocked (False). Defaults
    #   are fail-open to stay backwards-compatible with v0.14.0 behavior;
    #   operators who want strict-mode enforcement should set
    #   `utilization_fail_open: False` per subscription entry.
    utilization_check: str | None = None
    utilization_throttle_seconds: float = 60.0
    utilization_fail_open: bool = True


@dataclass(frozen=True)
class Config:
    models: tuple[ModelDef, ...]
    default_model: str
    task_type_labels: tuple[str, ...]
    difficulty_levels: tuple[str, ...]
    subscription_margin_threshold: float
    jev_model: str
    source_path: Path
    tier_levels: tuple[str, ...] = ("budget", "mid", "frontier")
    axis_match_threshold: float = 0.4
    min_empirical_sample: int = 30  # v0.4.0
    min_acceptable_quality: float = 0.6  # v0.4.0
    # v0.6.0 — add-empirical-decay. None = no decay (v0.4.0 behavior).
    # When set, exponential weight = 0.5^(age_days / half_life) is
    # applied to each outcome's contribution before Wilson bounding.
    decay_half_life_days: float | None = None
    # v0.8.0 — add-jev-pairwise-comparison. Weight applied to Jev's
    # 4th question (pairwise preference over top-3 candidates).
    # 0.0 = disable (v0.7.1 ranking); 1.0 = full Jev override.
    pairwise_weight: float = 0.5
    loaded_at: str = ""


class ConfigError(Exception):
    """Raised on any config validation failure. Operator-facing message only."""


def _is_subscription(slug: str) -> bool:
    return any(slug.lower().startswith(p) for p in SUBSCRIPTION_MODEL_PREFIXES)


def _is_claude(slug: str, provider: str) -> bool:
    if provider.lower() in CLAUDE_PROVIDER_NAMES:
        return True
    return any(slug.lower().startswith(p) for p in CLAUDE_MODEL_PREFIXES)


def _load_published_quality_scores(config_dir: Path) -> dict[str, dict]:
    """Load composite quality scores from data/model_benchmarks.yaml.

    Looks for `data/model_benchmarks.yaml` relative to the config dir,
    then in the config dir's parent, etc. Missing file → empty dict
    (no penalty applied).

    Returns a dict mapping slug → {"final": float, "categories": dict,
    "coverage": str}. The "final" is the global composite (legacy);
    "categories" is the per-AA-category breakdown for task-aware
    re-weighting; "coverage" is the n_avail/n_sources string.

    The score_models script lives in scripts/ relative to the repo root.
    We try multiple locations to find it.
    """
    # Find the benchmarks.yaml
    yaml_candidates = [
        config_dir / "data" / "model_benchmarks.yaml",
        config_dir.parent / "data" / "model_benchmarks.yaml",
    ]
    yaml_path = next((p for p in yaml_candidates if p.exists()), None)
    if yaml_path is None:
        return {}
    # Find the score_models script. Walk up from yaml_path's real location
    # (in case data/ is a symlink), then fall back to relative paths.
    try:
        real_yaml_dir = yaml_path.resolve().parent
    except (OSError, RuntimeError):
        real_yaml_dir = yaml_path.parent
    script_candidates = [
        real_yaml_dir.parent / "scripts" / "score_models.py",   # repo_root/scripts
        yaml_path.parent.parent / "scripts" / "score_models.py", # relative (no symlink)
    ]
    script_dir = next(
        (p.parent for p in script_candidates if p.exists()), None
    )
    if script_dir is None:
        return {}
    try:
        # Import score_models. Save/restore sys.path to avoid leaking.
        added = False
        sd = str(script_dir)
        if sd not in sys.path:
            sys.path.insert(0, sd)
            added = True
        try:
            import score_models  # type: ignore[import-not-found]
        finally:
            if added:
                sys.path.remove(sd)
        weights, models, n_sources = score_models.load_models(yaml_path)
        result: dict[str, dict] = {}
        for slug, m in models.items():
            final, breakdown = score_models.composite_score(m, weights, n_sources)
            # v0.14.0+: if the YAML has an explicit `aa_intelligence_index`
            # field (the canonical AA composite, fetched via scripts/fetch_aa_scores.py),
            # use THAT as the global signal. Otherwise fall back to our
            # 12-component composite. AA's published number is more
            # authoritative than our reconstruction from 12 sources.
            yaml_aa = m.get("aa_intelligence_index")
            if yaml_aa is not None:
                aa_score = float(yaml_aa)
            else:
                aa_score = breakdown.get("aa_score") or 0.0
            result[slug] = {
                # v0.14.0+: aa_score is the canonical number (0-100, AA-equivalent).
                # final is kept for backward compat (in [0.5, 1.0]).
                "final": final,
                "aa_score": aa_score,
                "confidence": breakdown.get("confidence"),
                "categories": breakdown.get("category_composites_aa", {}),
                "coverage": breakdown.get("coverage", "0/0"),
                "raw": breakdown.get("raw_composite"),
            }
        return result
    except Exception:
        # If scoring fails for any reason, return empty so the router
        # doesn't break — the published-quality axis is opt-in.
        return {}


def _validate_model(m: dict, *, where: str) -> ModelDef:
    if not isinstance(m, dict):
        raise ConfigError(f"{where}: each model must be a mapping, got {type(m).__name__}")
    for field_name in ("provider", "slug"):
        if field_name not in m or not isinstance(m[field_name], str) or not m[field_name].strip():
            raise ConfigError(f"{where}: '{field_name}' is required and must be a non-empty string")
    provider = m["provider"].strip()
    slug = m["slug"].strip()
    cost_class = m.get("cost_class", "paid")
    if cost_class not in ("subscription", "paid"):
        raise ConfigError(f"{where}: cost_class must be 'subscription' or 'paid', got {cost_class!r}")
    # Subscription + openrouter is forbidden — subscription traffic must go direct.
    if cost_class == "subscription" and provider == "openrouter":
        raise ConfigError(
            f"{where}: subscription model {slug!r} uses provider 'openrouter' — "
            f"subscription models must use a direct provider (minimax-oauth / "
            f"moonshot-kimi / kimi-coding / etc.)."
        )
    # Claude/Anthropic family is hard-blocked by route guard.
    if _is_claude(slug, provider):
        raise ConfigError(
            f"{where}: Claude/Anthropic hard block — model {slug!r} on provider "
            f"{provider!r} is rejected by route guard."
        )
    try:
        cost_in = float(m.get("cost_per_1k_input_usd", 0.0))
        cost_out = float(m.get("cost_per_1k_output_usd", 0.0))
    except (TypeError, ValueError) as e:
        raise ConfigError(f"{where}: cost_per_1k_*_usd must be numeric, got {e}") from e
    if cost_in < 0 or cost_out < 0:
        raise ConfigError(f"{where}: cost_per_1k_*_usd must be >= 0")
    tags = m.get("capability_tags", [])
    if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
        raise ConfigError(f"{where}: capability_tags must be a list of strings")
    enabled = bool(m.get("enabled", True))
    tier_raw = m.get("tier", 2)
    try:
        tier = int(tier_raw)
    except (TypeError, ValueError) as e:
        raise ConfigError(f"{where}: tier must be an integer 1-3, got {tier_raw!r}") from e
    if tier not in (1, 2, 3):
        raise ConfigError(f"{where}: tier must be 1 (frontier), 2 (mid), or 3 (budget); got {tier}")
    # Capability axes: optional, defaults to empty (model opts out).
    axes_raw = m.get("capability_axes", {})
    if not isinstance(axes_raw, dict):
        raise ConfigError(f"{where}: capability_axes must be a mapping of axis_name -> float 0.0-1.0")
    axes: list[tuple[str, float]] = []
    for axis, val in axes_raw.items():
        if axis not in CANONICAL_AXES:
            raise ConfigError(
                f"{where}: capability_axes key {axis!r} not in CANONICAL_AXES "
                f"(allowed: {', '.join(CANONICAL_AXES)})"
            )
        try:
            fval = float(val)
        except (TypeError, ValueError) as e:
            raise ConfigError(f"{where}: capability_axes[{axis!r}] must be numeric: {e}") from e
        if not 0.0 <= fval <= 1.0:
            raise ConfigError(
                f"{where}: capability_axes[{axis!r}] must be in [0.0, 1.0]; got {fval}"
            )
        axes.append((axis, fval))
    # v0.14.0+ (add-subscription-utilization-gate): optional utilization
    # gate fields. Defaults already on the dataclass; YAML may override.
    util_check_raw = m.get("utilization_check")
    if util_check_raw is not None and not isinstance(util_check_raw, str):
        raise ConfigError(f"{where}: utilization_check must be a string or null")
    util_throttle_raw = m.get("utilization_throttle_seconds", 60.0)
    try:
        util_throttle = float(util_throttle_raw)
    except (TypeError, ValueError) as e:
        raise ConfigError(f"{where}: utilization_throttle_seconds must be numeric, got {e}") from e
    if util_throttle < 0:
        raise ConfigError(f"{where}: utilization_throttle_seconds must be >= 0")
    util_fail_open = bool(m.get("utilization_fail_open", True))
    return ModelDef(
        provider=provider,
        slug=slug,
        cost_class=cost_class,
        cost_per_1k_input_usd=cost_in,
        cost_per_1k_output_usd=cost_out,
        capability_tags=tuple(tags),
        enabled=enabled,
        tier=tier,
        capability_axes=tuple(axes),
        utilization_check=util_check_raw,
        utilization_throttle_seconds=util_throttle,
        utilization_fail_open=util_fail_open,
    )


def load_config(path: Path | str | None = None) -> Config:
    """Load and validate the operator's config file.

    Raises ConfigError on any validation failure with a single-line message
    the operator can act on.
    """
    if yaml is None:  # pragma: no cover
        raise ConfigError(
            "PyYAML is required to read config.yaml. Install with `uv pip install pyyaml`."
        )
    resolved = Path(path).expanduser() if path is not None else DEFAULT_CONFIG_PATH
    if not resolved.exists():
        raise ConfigError(
            f"config file not found at {resolved}. Create one or pass --config PATH. "
            f"See examples/config.yaml for the schema."
        )
    try:
        raw = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ConfigError(f"config at {resolved} is not valid YAML: {e}") from e
    if not isinstance(raw, dict):
        raise ConfigError(f"config at {resolved} must be a YAML mapping at the top level")

    # Required top-level keys.
    for k in ("models", "default_model"):
        if k not in raw:
            raise ConfigError(f"config at {resolved}: missing required key {k!r}")

    raw_models = raw["models"]
    if not isinstance(raw_models, list):
        raise ConfigError("config: 'models' must be a list")
    models = tuple(
        _validate_model(m, where=f"models[{i}]") for i, m in enumerate(raw_models)
    )
    enabled = tuple(m for m in models if m.enabled)
    if not enabled:
        raise ConfigError("config: at least one model with enabled: true is required")

    default_model = str(raw["default_model"]).strip()
    if not default_model:
        raise ConfigError("config: default_model must be a non-empty string")
    # default_model must reference an enabled model.
    if not any(m.slug == default_model and m.enabled for m in models):
        raise ConfigError(
            f"config: default_model {default_model!r} is not in the catalog or has enabled: false"
        )

    labels = raw.get("task_type_labels", list(("code_change", "test", "doc", "refactor", "config")))
    if not isinstance(labels, list) or not all(isinstance(s, str) and s for s in labels):
        raise ConfigError("config: task_type_labels must be a non-empty list of strings")
    levels = raw.get("difficulty_levels", list(("easy", "medium", "hard")))
    if not isinstance(levels, list) or not all(isinstance(s, str) and s for s in levels):
        raise ConfigError("config: difficulty_levels must be a non-empty list of strings")

    threshold_raw = raw.get("subscription_margin_threshold", 0.15)
    try:
        threshold = float(threshold_raw)
    except (TypeError, ValueError) as e:
        raise ConfigError(f"config: subscription_margin_threshold must be numeric: {e}") from e
    if not 0.0 <= threshold <= 1.0:
        raise ConfigError("config: subscription_margin_threshold must be in [0.0, 1.0]")

    axis_threshold_raw = raw.get("axis_match_threshold", 0.4)
    try:
        axis_threshold = float(axis_threshold_raw)
    except (TypeError, ValueError) as e:
        raise ConfigError(f"config: axis_match_threshold must be numeric: {e}") from e
    if not 0.0 <= axis_threshold <= 1.0:
        raise ConfigError("config: axis_match_threshold must be in [0.0, 1.0]")

    tier_levels = raw.get("tier_levels", ["budget", "mid", "frontier"])
    if not isinstance(tier_levels, list) or not tier_levels or not all(isinstance(s, str) and s for s in tier_levels):
        raise ConfigError("config: tier_levels must be a non-empty list of strings")

    # v0.4.0: empirical feedback validation
    min_sample_raw = raw.get("min_empirical_sample", 30)
    try:
        min_empirical_sample = int(min_sample_raw)
    except (TypeError, ValueError) as e:
        raise ConfigError(f"config: min_empirical_sample must be a positive integer: {e}") from e
    if min_empirical_sample < 1:
        raise ConfigError(f"config: min_empirical_sample must be >= 1, got {min_empirical_sample}")

    min_quality_raw = raw.get("min_acceptable_quality", 0.6)
    try:
        min_acceptable_quality = float(min_quality_raw)
    except (TypeError, ValueError) as e:
        raise ConfigError(f"config: min_acceptable_quality must be numeric: {e}") from e
    if not 0.0 <= min_acceptable_quality <= 1.0:
        raise ConfigError(f"config: min_acceptable_quality must be in [0.0, 1.0], got {min_acceptable_quality}")

    # v0.6.0 — add-empirical-decay. None disables decay entirely.
    decay_raw = raw.get("decay_half_life_days", None)
    decay_half_life_days: float | None
    if decay_raw is None:
        decay_half_life_days = None
    else:
        try:
            decay_half_life_days = float(decay_raw)
        except (TypeError, ValueError) as e:
            raise ConfigError(f"config: decay_half_life_days must be numeric or null: {e}") from e
        if decay_half_life_days <= 0:
            raise ConfigError(
                f"config: decay_half_life_days must be > 0 or null, got {decay_half_life_days}"
            )

    jev_model = str(raw.get("jev_model", DEFAULT_JEV_MODEL)).strip() or DEFAULT_JEV_MODEL

    # v0.8.0 — add-jev-pairwise-comparison. Validate range.
    pairwise_raw = raw.get("pairwise_weight", 0.5)
    try:
        pairwise_weight = float(pairwise_raw)
    except (TypeError, ValueError) as e:
        raise ConfigError(f"config: pairwise_weight must be numeric: {e}") from e
    if not 0.0 <= pairwise_weight <= 1.0:
        raise ConfigError(
            f"config: pairwise_weight must be in [0.0, 1.0], got {pairwise_weight}"
        )

    # v0.12.0+: load published quality scores from data/model_benchmarks.yaml.
    # v0.13.0+: also load per-category breakdown for task-aware re-weighting.
    # v0.14.0+: also load aa_score (0-100, AA-equivalent) + confidence.
    # File is optional — if missing, all models have score=None and the
    # published_quality penalty becomes a no-op (legacy behavior).
    quality_scores = _load_published_quality_scores(resolved.parent)
    models = tuple(
        replace(
            m,
            published_quality_score=quality_scores.get(m.slug, {}).get("final"),
            published_quality_aa_score=quality_scores.get(m.slug, {}).get("aa_score"),
            published_quality_confidence=quality_scores.get(m.slug, {}).get("confidence", 0.0),
            published_quality_categories=quality_scores.get(m.slug, {}).get("categories", {}),
            published_quality_coverage=quality_scores.get(m.slug, {}).get("coverage", "0/0"),
        )
        for m in models
    )

    return Config(
        models=models,
        default_model=default_model,
        task_type_labels=tuple(labels),
        difficulty_levels=tuple(levels),
        subscription_margin_threshold=threshold,
        jev_model=jev_model,
        source_path=resolved,
        tier_levels=tuple(tier_levels),
        axis_match_threshold=axis_threshold,
        min_empirical_sample=min_empirical_sample,
        min_acceptable_quality=min_acceptable_quality,
        decay_half_life_days=decay_half_life_days,
        pairwise_weight=pairwise_weight,
        loaded_at="",
    )


def assert_mcp_version_in_range(current: str, *, min_version: tuple[int, ...] | None = None,
                                max_version_exclusive: tuple[int, ...] | None = None) -> None:
    """Raise ConfigError when `current` is outside [min_version, max_version_exclusive)."""
    _min = min_version if min_version is not None else MCP_REQUIRED_MIN
    _max = max_version_exclusive if max_version_exclusive is not None else MCP_REQUIRED_MAX_EXCLUSIVE
    parsed = _parse(current)
    if parsed < _min:
        raise ConfigError(
            f"mcp SDK version {current!r} is below the required minimum "
            f"{'.'.join(str(x) for x in _min)} (per pyproject.toml pin)."
        )
    if parsed >= _max:
        raise ConfigError(
            f"mcp SDK version {current!r} is at or above the next-major pin "
            f"{'.'.join(str(x) for x in _max)} (per pyproject.toml pin)."
        )


def _parse(v: str) -> tuple[int, ...]:
    parts: list[int] = []
    for piece in v.split("."):
        try:
            parts.append(int(piece))
        except ValueError:
            # strip non-numeric suffix like "2.2.0rc1"
            digits = ""
            for c in piece:
                if c.isdigit():
                    digits += c
                else:
                    break
            parts.append(int(digits) if digits else 0)
            break
    return tuple(parts)


def secure_log_dir(logs_dir: Path) -> None:
    """Tighten the logs directory and any existing log files to owner-only.

    Default umask leaves both world-readable; the decision trail leaks
    task titles, model choices, and cost estimates to any local user.
    """
    logs_dir.mkdir(parents=True, exist_ok=True)
    cur = stat.S_IMODE(os.stat(logs_dir).st_mode)
    if cur & 0o077:
        os.chmod(logs_dir, 0o700)
    for child in logs_dir.iterdir():
        if child.is_file():
            cmode = stat.S_IMODE(os.stat(child).st_mode)
            if cmode & 0o077:
                os.chmod(child, 0o600)
