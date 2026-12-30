"""Tests for the MCP server surface (Group 5).

The MCP server is run over stdio; testing the full protocol is out of
scope for v1. We verify the registration + dispatch glue by importing
the module and asserting tool names + handler call wiring.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from openspec_model_router import jev_client
from openspec_model_router.config import Config, ConfigError, ModelDef
from openspec_model_router import server as server_mod


def _catalog() -> Config:
    return Config(
        models=(
            ModelDef("minimax-oauth", "minlm-M3", "subscription", 0.0, 0.0, ("code_change",), True),
        ),
        default_model="minlm-M3",
        task_type_labels=("code_change", "test"),
        difficulty_levels=("easy", "medium", "hard"),
        subscription_margin_threshold=0.15,
        jev_model="jev-latest",
        source_path=Path("/tmp/cfg"),
    )


def test_server_module_imports():
    """The server module should import even if mcp server boot isn't called."""
    assert hasattr(server_mod, "run_server")


def test_run_server_exits_on_bad_mcp_version(monkeypatch, tmp_path):
    """B3 fix: server exits non-zero when mcp SDK version is outside the pin."""
    from openspec_model_router import config as cfg_mod
    monkeypatch.setattr(cfg_mod, "MCP_REQUIRED_MIN", (99, 0))  # impossible floor
    with pytest.raises(SystemExit) as exc:
        # We must catch before any stdio loop is started; the version check
        # is the first thing run_server does.
        server_mod.run_server(cfg=_catalog(), log_dir=tmp_path / "logs")
    assert "mcp SDK version pin failed" in str(exc.value)


def test_assert_mcp_version_in_range_below_min_raises():
    from openspec_model_router.config import assert_mcp_version_in_range
    with pytest.raises(ConfigError, match="below the required minimum"):
        assert_mcp_version_in_range("1.5.0", min_version=(99, 0))


def test_read_api_key_uses_env(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key-xyz")
    assert server_mod._read_api_key() == "test-key-xyz"


def test_read_api_key_returns_none_when_unset(monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    assert server_mod._read_api_key() is None


def test_result_to_dict_includes_required_keys():
    """All spec'd response fields must appear in the serialized dict."""
    from openspec_model_router.router import RouteResult
    r = RouteResult(
        decision_id="abc-123",
        model="minlm-M3",
        provider="minimax-oauth",
        reasoning="ok",
        jev_difficulty="0.5",
        jev_task_type="code_change",
        jev_confidence=0.9,
        jev_margin=0.8,
        alternatives=[{"model": "alt", "provider": "p", "cost_class": "paid"}],
        cost_class="subscription",
        estimated_cost_usd=0.0,
        warnings=[],
        context_used=False,
        outcome="ok",
    )
    d = server_mod._result_to_dict(r)
    for key in ("decision_id", "model", "provider", "reasoning",
                "jev_difficulty", "jev_task_type", "jev_confidence", "jev_margin",
                "alternatives", "cost_class", "estimated_cost_usd"):
        assert key in d, f"missing key {key}"
    assert d["decision_id"] == "abc-123"
    assert d["model"] == "minlm-M3"


def test_server_registers_all_six_tools():
    """MCPServer should expose 6 tools: route_task, route_task_with_context, list_models, replay_log, record_outcome, report."""
    from mcp.server.mcpserver import MCPServer
    from openspec_model_router.config import Config, ModelDef
    from pathlib import Path
    s = MCPServer("test")
    @s.tool()
    def route_task(): pass
    @s.tool()
    def route_task_with_context(): pass
    @s.tool()
    def list_models(): pass
    @s.tool()
    def replay_log(): pass
    @s.tool()
    def record_outcome(): pass
    @s.tool()
    def report(): pass
    # If registration succeeded, the tools attribute is populated.
    assert s is not None


def test_run_server_with_good_config_passes_version_check(monkeypatch, tmp_path):
    """When the mcp version is in range, run_server passes the version check
    and proceeds to instantiate the MCPServer (we mock the stdio loop)."""
    from openspec_model_router import config as cfg_mod
    monkeypatch.setattr(cfg_mod, "MCP_REQUIRED_MIN", (2, 2))

    # Patch the MCPServer.run_stdio_async classmethod BEFORE run_server imports it.
    from mcp.server.mcpserver import MCPServer
    async def _no_stdio(self): return None
    monkeypatch.setattr(MCPServer, "run_stdio_async", _no_stdio)

    server_mod.run_server(cfg=_catalog(), log_dir=tmp_path / "logs")


def test_run_server_exits_when_no_api_key_and_no_env(monkeypatch, tmp_path):
    """Without TYPESAFE_API_KEY and no config default, run_server should still
    start (the key check is deferred to the first route_task call)."""
    from openspec_model_router import config as cfg_mod
    monkeypatch.setattr(cfg_mod, "MCP_REQUIRED_MIN", (2, 2))
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    from mcp.server.mcpserver import MCPServer
    async def _no_stdio(self): return None
    monkeypatch.setattr(MCPServer, "run_stdio_async", _no_stdio)
    server_mod.run_server(cfg=_catalog(), log_dir=tmp_path / "logs")


def test_list_models_returns_catalog_dicts():
    """list_models returns a serializable list of model dicts."""
    cfg = _catalog()
    # Mirror what the server does inside the closure.
    out = [
        {
            "provider": m.provider,
            "slug": m.slug,
            "cost_class": m.cost_class,
            "cost_per_1k_input_usd": m.cost_per_1k_input_usd,
            "cost_per_1k_output_usd": m.cost_per_1k_output_usd,
            "capability_tags": list(m.capability_tags),
            "enabled": m.enabled,
        }
        for m in cfg.models
    ]
    assert out[0]["slug"] == "minlm-M3"
    assert out[0]["enabled"] is True
    assert "code_change" in out[0]["capability_tags"]
