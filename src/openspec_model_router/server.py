"""MCP server surface.

Registers route_task, route_task_with_context, list_models, replay_log,
and record_outcome using the mcp 2.x MCPServer class. The server runs
over stdio by default; an HTTP transport can be added in v2.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from . import jev_client, log, router
from .config import Config, ConfigError, assert_mcp_version_in_range, secure_log_dir
from .report import aggregate


def run_server(*, cfg: Config, log_dir: Path | None = None) -> None:
    """Boot the MCP server over stdio."""
    # B3 fix: startup version pin check.
    try:
        assert_mcp_version_in_range(jev_client.mcp_version())
    except ConfigError as e:
        raise SystemExit(f"mcp SDK version pin failed: {e}")
    if log_dir is not None:
        secure_log_dir(log_dir)

    try:
        from mcp.server.mcpserver import MCPServer
    except ImportError as e:
        raise SystemExit(
            "mcp SDK not importable. Install with: uv pip install 'mcp>=2.2,<3'\n"
            f"Original error: {e}"
        )

    server = MCPServer("openspec-model-router")

    @server.tool()
    def route_task(
        change_id: str,
        task_id: str,
        task_title: str,
        task_description: str,
        project_context: str | None = None,
        subscription_only: bool = False,
    ) -> dict[str, Any]:
        result = router.route_task(
            change_id=change_id, task_id=task_id,
            task_title=task_title, task_description=task_description,
            catalog=cfg, api_key=_read_api_key(),
            project_context=project_context, log_dir=log_dir,
            subscription_only=subscription_only,
        )
        return _result_to_dict(result)

    @server.tool()
    def route_task_with_context(
        change_id: str,
        task_id: str,
        task_title: str,
        task_description: str,
        context: str,
        subscription_only: bool = False,
    ) -> dict[str, Any]:
        result = router.route_task_with_context(
            change_id=change_id, task_id=task_id,
            task_title=task_title, task_description=task_description,
            context=context, catalog=cfg, api_key=_read_api_key(), log_dir=log_dir,
            subscription_only=subscription_only,
        )
        return _result_to_dict(result)

    @server.tool()
    def list_models() -> list[dict[str, Any]]:
        return [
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

    @server.tool()
    def replay_log(
        change_id: str,
        since_ts: str | None = None,
        limit: int = 100,
        decision_id: str | None = None,
    ) -> list[dict[str, Any]]:
        return log.replay(
            change_id=change_id, since_ts=since_ts, limit=limit,
            decision_id=decision_id, log_dir=log_dir,
        )

    @server.tool()
    def record_outcome(
        change_id: str,
        decision_id: str,
        outcome: str,
        actual_input_tokens: int | None = None,
        actual_output_tokens: int | None = None,
        actual_cost_usd: float | None = None,
        actual_model: str | None = None,
    ) -> dict[str, Any]:
        extra: dict[str, Any] = {}
        if actual_input_tokens is not None:
            extra["actual_input_tokens"] = actual_input_tokens
        if actual_output_tokens is not None:
            extra["actual_output_tokens"] = actual_output_tokens
        if actual_cost_usd is not None:
            extra["actual_cost_usd"] = actual_cost_usd
        if actual_model is not None:
            extra["actual_model"] = actual_model
        return log.record_outcome(
            change_id=change_id, decision_id=decision_id,
            outcome=outcome, log_dir=log_dir, **extra,
        )

    @server.tool()
    def report(change_id: str | None = None, since_ts: str | None = None) -> dict[str, Any]:
        return aggregate(change_id=change_id, since_ts=since_ts, log_dir=log_dir)

    @server.tool()
    def explain_routing(change_id: str, decision_id: str) -> dict[str, Any]:
        # v0.3.0 — add-routing-audit-tool. Audit ONE past decision.
        from .audit import AuditError, audit_to_dict, explain as audit_explain
        try:
            result = audit_explain(
                change_id=change_id, decision_id=decision_id,
                catalog=cfg, log_dir=log_dir,
            )
        except AuditError as e:
            raise ValueError(str(e))
        return audit_to_dict(result)

    @server.tool()
    def bootstrap_axes(
        slugs: list[str] | None = None,
        sources: list[str] | None = None,
        timeout_s: int = 15,
    ) -> list[dict[str, Any]]:
        # v0.5.0 — add-leaderboard-bootstrap. NEVER writes to config.
        # Returns one dict per BootstrapSuggestion with axes + provenance.
        from . import bootstrap as bm
        slugs_resolved: list[str]
        if slugs:
            slugs_resolved = slugs
        else:
            slugs_resolved = [m.slug for m in cfg.models]
        use_or = (sources is None) or ("openrouter" in sources)
        use_hf = (sources is None) or ("huggingface" in sources)
        or_models = []
        hf_index: list[str] = []
        try:
            if use_or:
                or_models = bm.fetch_openrouter_models(timeout_s=float(timeout_s))
        except bm.BootstrapNetworkError as e:
            warnings_or = f"openrouter fetch failed: {e}"
        else:
            warnings_or = ""
        try:
            if use_hf:
                hf_index = bm.fetch_hf_leaderboard_index(timeout_s=float(timeout_s))
        except bm.BootstrapNetworkError as e:
            warnings_hf = f"huggingface index fetch failed: {e}"
        else:
            warnings_hf = ""
        out: list[dict[str, Any]] = []
        for slug in slugs_resolved:
            try:
                s = bm.bootstrap_axes_for_slug(
                    slug,
                    or_models=or_models or None,
                    hf_index=hf_index or None,
                    timeout_s=float(timeout_s),
                )
            except bm.BootstrapError as e:
                out.append({"slug": slug, "error": str(e)})
                continue
            d = s.__dict__.copy()
            if warnings_or and slug == slugs_resolved[0]:
                d.setdefault("notes", []).append(warnings_or)
            if warnings_hf and slug == slugs_resolved[0]:
                d.setdefault("notes", []).append(warnings_hf)
            out.append(d)
        return out

    @server.tool()
    def suggest_axis_updates(
        slug: str | None = None,
        task_type: str | None = None,
        min_sample: int | None = None,
    ) -> list[dict[str, Any]]:
        # v0.9.0 — add-empirical-axis-suggestions. NEVER writes to config.
        # Walks the log + catalog and returns one AxisSuggestion per
        # (slug, task_type) cell with sufficient samples.
        from . import axis_suggest
        kwargs: dict[str, Any] = {"catalog": cfg, "log_dir": log_dir}
        if slug is not None:
            kwargs["only_slug"] = slug
        if min_sample is not None:
            kwargs["min_sample"] = min_sample
        suggestions = axis_suggest.suggest_axis_updates(**kwargs)
        # Filter by task_type post-hoc if requested (axis_suggest doesn't
        # expose it directly, so we apply a filter here for the MCP call).
        out: list[dict[str, Any]] = []
        for s in suggestions:
            if task_type is not None and s.task_type != task_type:
                continue
            out.append(s.to_dict())
        return out

    # Run the stdio loop.
    import asyncio
    asyncio.run(server.run_stdio_async())


def _read_api_key() -> str | None:
    import os
    return os.environ.get("TYPESAFE_API_KEY")


def _result_to_dict(result: router.RouteResult) -> dict[str, Any]:
    return {
        "decision_id": result.decision_id,
        "model": result.model,
        "provider": result.provider,
        "reasoning": result.reasoning,
        "jev_difficulty": result.jev_difficulty,
        "jev_task_type": result.jev_task_type,
        "jev_confidence": result.jev_confidence,
        "jev_margin": result.jev_margin,
        "alternatives": result.alternatives,
        "cost_class": result.cost_class,
        "estimated_cost_usd": result.estimated_cost_usd,
    }


if __name__ == "__main__":
    import sys
    sys.exit(main())  # type: ignore[name-defined]
