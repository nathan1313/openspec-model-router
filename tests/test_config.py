"""Tests for the config loader (Group 2)."""
from __future__ import annotations

import pytest

from openspec_model_router import config
from openspec_model_router.config import ConfigError


def test_load_config_happy_path(tmp_path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
default_model: alpha
models:
  - provider: direct-a
    slug: alpha
    cost_class: subscription
    cost_per_1k_input_usd: 0.0
    cost_per_1k_output_usd: 0.0
    capability_tags: [code_change]
    enabled: true
  - provider: direct-b
    slug: beta
    cost_class: paid
    cost_per_1k_input_usd: 0.001
    cost_per_1k_output_usd: 0.002
    capability_tags: [test]
    enabled: true
"""
    )
    cfg = config.load_config(cfg_file)
    assert cfg.default_model == "alpha"
    assert len(cfg.models) == 2
    assert cfg.models[0].cost_class == "subscription"


def test_missing_config_raises(tmp_path):
    with pytest.raises(config.ConfigError, match="not found"):
        config.load_config(tmp_path / "nope.yaml")


def test_zero_enabled_models_raises(tmp_path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
default_model: alpha
models:
  - provider: p
    slug: alpha
    cost_class: paid
    cost_per_1k_input_usd: 0.001
    cost_per_1k_output_usd: 0.001
    enabled: false
"""
    )
    with pytest.raises(config.ConfigError, match="at least one model with enabled: true"):
        config.load_config(cfg_file)


def test_default_model_not_in_catalog(tmp_path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
default_model: does-not-exist
models:
  - provider: p
    slug: alpha
    cost_class: paid
    cost_per_1k_input_usd: 0.001
    cost_per_1k_output_usd: 0.001
    enabled: true
"""
    )
    with pytest.raises(config.ConfigError, match="not in the catalog"):
        config.load_config(cfg_file)


def test_default_model_referencing_disabled(tmp_path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
default_model: alpha
models:
  - provider: p
    slug: alpha
    cost_class: paid
    cost_per_1k_input_usd: 0.001
    cost_per_1k_output_usd: 0.001
    enabled: false
  - provider: q
    slug: beta
    cost_class: paid
    cost_per_1k_input_usd: 0.001
    cost_per_1k_output_usd: 0.001
    enabled: true
"""
    )
    with pytest.raises(config.ConfigError, match="enabled: false"):
        config.load_config(cfg_file)


def test_malformed_yaml_raises(tmp_path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("default_model: alpha\nmodels: [unclosed")
    with pytest.raises(config.ConfigError, match="not valid YAML"):
        config.load_config(cfg_file)


def test_subscription_with_openrouter_rejected(tmp_path):
    """Subscription models paired with openrouter are forbidden."""
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
default_model: minlm-x
models:
  - provider: openrouter
    slug: minlm-x
    cost_class: subscription
    cost_per_1k_input_usd: 0.0
    cost_per_1k_output_usd: 0.0
    enabled: true
"""
    )
    with pytest.raises(config.ConfigError, match="subscription model.*openrouter"):
        config.load_config(cfg_file)


def test_claude_provider_rejected(tmp_path):
    """Claude/Anthropic provider hard block."""
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
default_model: alpha
models:
  - provider: anthropic
    slug: alpha
    cost_class: paid
    cost_per_1k_input_usd: 0.001
    cost_per_1k_output_usd: 0.001
    enabled: true
"""
    )
    with pytest.raises(config.ConfigError, match="Claude/Anthropic hard block"):
        config.load_config(cfg_file)


def test_claude_slug_rejected(tmp_path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
default_model: claude-opus-4
models:
  - provider: direct-x
    slug: claude-opus-4
    cost_class: paid
    cost_per_1k_input_usd: 0.001
    cost_per_1k_output_usd: 0.001
    enabled: true
"""
    )
    with pytest.raises(config.ConfigError, match="Claude/Anthropic hard block"):
        config.load_config(cfg_file)


def test_assert_mcp_version_in_range_accepts():
    config.assert_mcp_version_in_range("2.5.0")
    config.assert_mcp_version_in_range("2.2.0")


def test_assert_mcp_version_below_min_raises():
    with pytest.raises(config.ConfigError, match="below the required minimum"):
        config.assert_mcp_version_in_range("2.1.9")


def test_assert_mcp_version_above_max_raises():
    with pytest.raises(config.ConfigError, match="next-major pin"):
        config.assert_mcp_version_in_range("3.0.0")


def test_threshold_must_be_in_range(tmp_path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
default_model: a
subscription_margin_threshold: 1.5
models:
  - provider: p
    slug: a
    cost_class: paid
    cost_per_1k_input_usd: 0.001
    cost_per_1k_output_usd: 0.001
    enabled: true
"""
    )
    with pytest.raises(config.ConfigError, match="subscription_margin_threshold"):
        config.load_config(cfg_file)


def test_resolve_config_path_explicit_wins(tmp_path, monkeypatch):
    """Explicit argument overrides env var and defaults."""
    explicit = tmp_path / "explicit.yaml"
    explicit.write_text("models: []\n")
    monkeypatch.setenv("OPENSPEC_MODEL_ROUTER_CONFIG", "/should/not/be/used.yaml")
    assert config.resolve_config_path(explicit) == explicit


def test_resolve_config_path_env_var_wins_over_xdg(tmp_path, monkeypatch):
    env_cfg = tmp_path / "env-config.yaml"
    env_cfg.write_text("models: []\n")
    xdg_cfg = tmp_path / "xdg" / "openspec-model-router" / "config.yaml"
    xdg_cfg.parent.mkdir(parents=True, exist_ok=True)
    xdg_cfg.write_text("models: []\n")
    monkeypatch.setenv("OPENSPEC_MODEL_ROUTER_CONFIG", str(env_cfg))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    assert config.resolve_config_path() == env_cfg


def test_resolve_config_path_xdg_used_when_existing(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENSPEC_MODEL_ROUTER_CONFIG", raising=False)
    xdg_cfg = tmp_path / "xdg-home" / "openspec-model-router" / "config.yaml"
    xdg_cfg.parent.mkdir(parents=True, exist_ok=True)
    xdg_cfg.write_text("models: []\n")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-home"))
    assert config.resolve_config_path() == xdg_cfg


def test_resolve_log_dir_explicit_wins(tmp_path, monkeypatch):
    explicit = tmp_path / "explicit-logs"
    monkeypatch.setenv("OPENSPEC_MODEL_ROUTER_LOG_DIR", "/should/not/be/used")
    assert config.resolve_log_dir(explicit) == explicit


def test_resolve_log_dir_env_var_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENSPEC_MODEL_ROUTER_LOG_DIR", str(tmp_path / "from-env"))
    assert config.resolve_log_dir() == tmp_path / "from-env"


# --- Capability axes change: schema tests ---


def _write_config(tmp_path, body: str) -> "Path":
    p = tmp_path / "c.yaml"
    p.write_text(body)
    return p


def test_model_default_tier_is_mid(tmp_path):
    """A model without `tier` defaults to 2 (mid)."""
    p = _write_config(tmp_path, """
default_model: a
models:
  - provider: o
    slug: a
    capability_tags: ["code_change"]
    cost_per_1k_input_usd: 0.01
    cost_per_1k_output_usd: 0.01
""")
    cfg = config.load_config(p)
    assert cfg.models[0].tier == 2


def test_explicit_tier_values_accepted(tmp_path):
    """Tier values 1, 2, 3 are all accepted."""
    p = _write_config(tmp_path, """
default_model: a
models:
  - {provider: o, slug: a, tier: 1, capability_tags: ["code_change"]}
  - {provider: o, slug: b, tier: 2, capability_tags: ["code_change"]}
  - {provider: o, slug: c, tier: 3, capability_tags: ["code_change"]}
""")
    cfg = config.load_config(p)
    assert [m.tier for m in cfg.models] == [1, 2, 3]


def test_invalid_tier_rejected(tmp_path):
    """Tier must be 1, 2, or 3."""
    p = _write_config(tmp_path, """
default_model: a
models:
  - {provider: o, slug: a, tier: 4, capability_tags: ["code_change"]}
""")
    with pytest.raises(ConfigError, match="tier"):
        config.load_config(p)


def test_invalid_tier_string_rejected(tmp_path):
    """Tier must be an integer."""
    p = _write_config(tmp_path, """
default_model: a
models:
  - {provider: o, slug: a, tier: "two", capability_tags: ["code_change"]}
""")
    with pytest.raises(ConfigError, match="tier"):
        config.load_config(p)


def test_capability_axes_loaded_when_declared(tmp_path):
    """Capability axes are parsed into the model."""
    p = _write_config(tmp_path, """
default_model: a
models:
  - provider: o
    slug: a
    capability_tags: ["code_change"]
    capability_axes:
      code_generation: 0.9
      reasoning: 0.7
""")
    cfg = config.load_config(p)
    m = cfg.models[0]
    assert dict(m.capability_axes) == {"code_generation": 0.9, "reasoning": 0.7}


def test_capability_axes_defaults_to_empty_dict(tmp_path):
    """Capability axes default to empty when omitted."""
    p = _write_config(tmp_path, """
default_model: a
models:
  - provider: o
    slug: a
    capability_tags: ["code_change"]
""")
    cfg = config.load_config(p)
    assert cfg.models[0].capability_axes == ()


def test_invalid_axis_key_rejected(tmp_path):
    """An axis key not in CANONICAL_AXES triggers a ConfigError."""
    p = _write_config(tmp_path, """
default_model: a
models:
  - provider: o
    slug: a
    capability_tags: ["code_change"]
    capability_axes:
      typo_field: 0.5
""")
    with pytest.raises(ConfigError, match="typo_field"):
        config.load_config(p)


def test_axis_value_out_of_range_rejected(tmp_path):
    """Axis values must be in [0.0, 1.0]."""
    p = _write_config(tmp_path, """
default_model: a
models:
  - provider: o
    slug: a
    capability_tags: ["code_change"]
    capability_axes:
      code_generation: 1.5
""")
    with pytest.raises(ConfigError, match=r"in \[0\.0, 1\.0\]"):
        config.load_config(p)


def test_axis_match_threshold_default_is_0_4(tmp_path):
    """Default axis_match_threshold is 0.4."""
    p = _write_config(tmp_path, """
default_model: a
models:
  - provider: o
    slug: a
    capability_tags: ["code_change"]
""")
    cfg = config.load_config(p)
    assert cfg.axis_match_threshold == 0.4


def test_axis_match_threshold_out_of_range_rejected(tmp_path):
    """Axis match threshold must be in [0.0, 1.0]."""
    p = _write_config(tmp_path, """
default_model: a
axis_match_threshold: 1.5
models:
  - provider: o
    slug: a
    capability_tags: ["code_change"]
""")
    with pytest.raises(ConfigError, match="axis_match_threshold"):
        config.load_config(p)


def test_tier_levels_defaults_to_budget_mid_frontier(tmp_path):
    """Default tier_levels is the canonical 3-item list."""
    p = _write_config(tmp_path, """
default_model: a
models:
  - provider: o
    slug: a
    capability_tags: ["code_change"]
""")
    cfg = config.load_config(p)
    assert cfg.tier_levels == ("budget", "mid", "frontier")

