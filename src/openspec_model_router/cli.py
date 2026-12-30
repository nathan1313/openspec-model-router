"""CLI entry point for openspec-model-router.

Subcommands:
- serve: start the MCP server (default)
- report: print or emit cost/success-rate aggregates
"""
from __future__ import annotations

import argparse
import sys

from . import jev_client, config as config_mod


def _serve_command(args: argparse.Namespace) -> int:
    """Start the MCP server.

    Loads the config, verifies the mcp SDK version pin, then hands off to
    the FastMCP-style server in `server.py` (registered as `mcp__openspec_router__*`
    tools when the server is connected over stdio).
    """
    from pathlib import Path
    from .server import run_server
    cfg_path = config_mod.resolve_config_path(args.config)
    try:
        cfg = config_mod.load_config(cfg_path)
    except config_mod.ConfigError as e:
        print(f"config error: {e} (looked at {cfg_path})", file=sys.stderr)
        return 2
    try:
        config_mod.assert_mcp_version_in_range(jev_client.mcp_version())
    except config_mod.ConfigError as e:
        print(f"mcp SDK version check failed: {e}", file=sys.stderr)
        return 3
    log_dir = config_mod.resolve_log_dir(args.log_dir)
    config_mod.secure_log_dir(log_dir)
    run_server(cfg=cfg, log_dir=log_dir)
    return 0


def _expand_log_dir(path: str | None):
    from pathlib import Path
    return Path(path).expanduser() if path else None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="openspec-model-router")
    sub = p.add_subparsers(dest="cmd", required=True)
    serve = sub.add_parser("serve", help="start the MCP server (default)")
    serve.add_argument("--config", default=None, help="path to config.yaml (default: ~/.openspec-model-router/config.yaml)")
    serve.add_argument("--log-dir", default=None, help="override log directory")
    serve.set_defaults(func=_serve_command)
    report = sub.add_parser("report", help="print cost/success-rate aggregates")
    report.add_argument("--change-id", default=None)
    report.add_argument("--since", default=None)
    report.add_argument("--log-dir", default=None, help="override log directory (default: ~/.openspec-model-router/logs)")
    report.add_argument("--json", action="store_true")
    report.add_argument("--calibration", action="store_true",
                        help="v0.7.0: also surface Jev calibration drift per confidence bucket")
    report.add_argument("--task-type", default=None,
                        help="v0.7.0: restrict calibration to one task_type")
    report.add_argument("--bucket-boundaries", default=None,
                        help="v0.7.0: comma-separated floats; default 0.0,0.3,0.6,0.9,1.0")
    report.add_argument("--weighted", action="store_true",
                        help="v0.7.1: apply time-decay to per-entry weights (default half-life: 30 days)")
    report.add_argument("--half-life-days", type=float, default=None,
                        help="v0.7.1: time-decay half-life in days (default 30 when --weighted is set)")
    report.add_argument("--pairwise-calibration", action="store_true",
                        help="v0.8.1: include Jev pairwise pick success rate per slug")
    report.set_defaults(func=lambda a: _report_command(a))
    explain = sub.add_parser("explain", help="audit one past routing decision (v0.3.0)")
    explain.add_argument("--change-id", required=True, help="the change_id that contains the decision")
    explain.add_argument("--decision-id", required=True, help="the decision_id to audit")
    explain.add_argument("--config", default=None, help="path to config.yaml (default: ~/.openspec-model-router/config.yaml)")
    explain.add_argument("--log-dir", default=None, help="override log directory")
    explain.add_argument("--json", action="store_true")
    explain.set_defaults(func=lambda a: _explain_command(a))
    boot = sub.add_parser("bootstrap-axes", help="suggest capability_axes from public benchmarks (v0.5.0)")
    boot.add_argument("--slug", default=None, help="a single model slug to bootstrap")
    boot.add_argument("--all", action="store_true", help="bootstrap every model in the config catalog")
    boot.add_argument("--config", default=None, help="path to config.yaml (default: ~/.openspec-model-router/config.yaml)")
    boot.add_argument("--from", dest="sources", default="openrouter,huggingface",
                      help="comma-separated sources (openrouter,huggingface)")
    boot.add_argument("--format", choices=("yaml", "json"), default="yaml")
    boot.add_argument("--timeout", type=float, default=15.0, help="HTTP timeout (seconds)")
    boot.add_argument("--output", default=None, help="write to this path instead of stdout")
    boot.set_defaults(func=lambda a: _bootstrap_command(a))

    # v0.9.0 — empirical axis suggestions from logged outcomes.
    suggest = sub.add_parser(
        "suggest-axes",
        help="suggest capability_axes updates from logged outcomes (v0.9.0)",
    )
    suggest.add_argument("--slug", default=None, help="a single model slug to suggest for")
    suggest.add_argument("--all", action="store_true",
                         help="suggest for every model in the config catalog (default if neither --slug nor --all is set)")
    suggest.add_argument("--config", default=None,
                          help="path to config.yaml (default: ~/.openspec-model-router/config.yaml)")
    suggest.add_argument("--log-dir", default=None, help="override log directory")
    suggest.add_argument("--change-id", default=None, help="restrict to one change_id")
    suggest.add_argument("--format", choices=("yaml", "json"), default="yaml")
    suggest.add_argument("--output", default=None, help="write to this path instead of stdout")
    suggest.add_argument("--min-sample", type=int, default=None,
                         help="min samples per (slug, task_type) to emit a suggestion")
    suggest.set_defaults(func=lambda a: _suggest_axes_command(a))
    return p


def _explain_command(args: argparse.Namespace) -> int:
    from pathlib import Path
    from . import audit
    cfg_path = config_mod.resolve_config_path(args.config)
    try:
        cfg = config_mod.load_config(cfg_path)
    except config_mod.ConfigError as e:
        print(f"config error: {e} (looked at {cfg_path})", file=sys.stderr)
        return 2
    log_dir = config_mod.resolve_log_dir(args.log_dir)
    try:
        result = audit.explain(
            change_id=args.change_id, decision_id=args.decision_id,
            catalog=cfg, log_dir=log_dir,
        )
    except audit.AuditError as e:
        print(f"error: {e}", file=sys.stderr)
        return 4
    if args.json:
        import json as _json
        print(_json.dumps(audit.audit_to_dict(result), indent=2))
    else:
        print(audit.render_audit_text(result))
    return 0


def _bootstrap_command(args: argparse.Namespace) -> int:
    """Print bootstrap suggestion(s) as a YAML or JSON block.

    NEVER writes to config.yaml. The operator reviews the output and
    applies manually.
    """
    from . import bootstrap as bm
    cfg_path = config_mod.resolve_config_path(args.config)
    try:
        cfg = config_mod.load_config(cfg_path)
    except config_mod.ConfigError as e:
        print(f"config error: {e} (looked at {cfg_path})", file=sys.stderr)
        return 2

    # Resolve which slugs to process.
    if args.slug:
        slugs = [args.slug]
    elif args.all or not args.slug:
        slugs = [m.slug for m in cfg.models]
    else:
        slugs = []

    sources = {s.strip() for s in args.sources.split(",") if s.strip()}
    use_or = "openrouter" in sources
    use_hf = "huggingface" in sources

    or_models: list = []
    hf_index: list[str] = []
    if use_or:
        try:
            or_models = bm.fetch_openrouter_models(timeout_s=args.timeout)
        except bm.BootstrapNetworkError as e:
            print(f"openrouter fetch failed: {e}", file=sys.stderr)
            or_models = []
    if use_hf:
        try:
            hf_index = bm.fetch_hf_leaderboard_index(timeout_s=args.timeout)
        except bm.BootstrapNetworkError as e:
            print(f"huggingface index fetch failed: {e}", file=sys.stderr)
            hf_index = []

    suggestions = []
    for slug in slugs:
        try:
            suggestions.append(
                bm.bootstrap_axes_for_slug(
                    slug, or_models=or_models or None,
                    hf_index=hf_index or None,
                    timeout_s=args.timeout,
                )
            )
        except bm.BootstrapError as e:
            print(f"# error bootstrapping {slug}: {e}", file=sys.stderr)

    if args.format == "json":
        import json as _json
        out_text = _json.dumps(
            [s.__dict__ for s in suggestions], indent=2,
        )
    else:
        lines = [
            "# openspec-model-router bootstrap-axes (v0.5.0) — review and paste below into capability_axes:",
            "# NEVER written to config.yaml automatically.",
            "",
        ]
        for s in suggestions:
            lines.append(s.to_yaml_block())
        if any(s.notes for s in suggestions):
            lines.append("")
            lines.append("# Notes:")
            for s in suggestions:
                for n in s.notes:
                    lines.append(f"#   {s.slug}: {n}")
        out_text = "\n".join(lines)

    if args.output:
        from pathlib import Path
        Path(args.output).write_text(out_text + "\n")
        print(f"# wrote {len(suggestions)} suggestion(s) to {args.output}", file=sys.stderr)
    else:
        print(out_text)
    return 0


def _suggest_axes_command(args: argparse.Namespace) -> int:
    """Print empirical axis suggestions as a YAML or JSON block.

    NEVER writes to config.yaml. Operator reviews and pastes.
    Mirrors the v0.5.0 bootstrap pattern.
    """
    from . import axis_suggest
    cfg_path = config_mod.resolve_config_path(args.config)
    try:
        cfg = config_mod.load_config(cfg_path)
    except config_mod.ConfigError as e:
        print(f"config error: {e} (looked at {cfg_path})", file=sys.stderr)
        return 2

    only_slug = args.slug if args.slug else None
    log_dir = config_mod.resolve_log_dir(args.log_dir)
    kwargs = dict(
        catalog=cfg,
        change_id=args.change_id,
        log_dir=log_dir,
    )
    if args.min_sample is not None:
        kwargs["min_sample"] = args.min_sample
    if only_slug is not None:
        kwargs["only_slug"] = only_slug
    suggestions = axis_suggest.suggest_axis_updates(**kwargs)

    if args.format == "json":
        out_text = axis_suggest.render_suggestions_json(suggestions)
    else:
        out_text = axis_suggest.render_suggestions_yaml(suggestions)

    if args.output:
        from pathlib import Path
        Path(args.output).write_text(out_text)
        print(f"# wrote {len(suggestions)} suggestion(s) to {args.output}", file=sys.stderr)
    else:
        print(out_text)
    return 0


def _report_command(args: argparse.Namespace) -> int:
    from pathlib import Path
    import json as _json
    from . import report as report_mod

    log_dir = config_mod.resolve_log_dir(args.log_dir)
    agg = report_mod.aggregate(change_id=args.change_id, since_ts=args.since, log_dir=log_dir)

    boundaries = None
    if getattr(args, "bucket_boundaries", None):
        try:
            boundaries = tuple(float(x) for x in args.bucket_boundaries.split(","))
        except ValueError as e:
            print(f"--bucket-boundaries: invalid float: {e}", file=sys.stderr)
            return 2
        if len(boundaries) < 2 or boundaries[0] != 0.0 or boundaries[-1] != 1.0:
            print(
                f"--bucket-boundaries: must start at 0.0 and end at 1.0 (got {boundaries})",
                file=sys.stderr,
            )
            return 2
        if any(boundaries[i] >= boundaries[i + 1] for i in range(len(boundaries) - 1)):
            print(
                f"--bucket-boundaries: must be strictly increasing (got {boundaries})",
                file=sys.stderr,
            )
            return 2

    decay_half_life_days: float | None = None
    calibration = None
    pairwise: list = []
    if getattr(args, "calibration", False):
        decay_half_life_days = getattr(args, "half_life_days", None)
        if decay_half_life_days is None and getattr(args, "weighted", False):
            decay_half_life_days = 30.0
        calibration = report_mod.aggregate_calibration(
            change_id=args.change_id,
            since_ts=args.since,
            log_dir=log_dir,
            task_type=getattr(args, "task_type", None),
            bucket_boundaries=boundaries,
            decay_half_life_days=decay_half_life_days,
        )

    if getattr(args, "pairwise_calibration", False):
        pairwise = report_mod.aggregate_pairwise_calibration(
            change_id=args.change_id,
            since_ts=args.since,
            log_dir=log_dir,
            task_type=getattr(args, "task_type", None),
        )

    if args.json:
        payload: dict = {"per_model": agg}
        if calibration is not None:
            from dataclasses import asdict
            payload["calibration"] = {
                tt: [asdict(c) for c in cells]
                for tt, cells in calibration.items()
            }
            payload["drift_warnings"] = [
                f"{tt} bucket [{c.bucket_lo:.1f},{c.bucket_hi:.1f}] "
                f"n={c.n} drift={c.drift:+.2f}"
                for tt, cells in calibration.items()
                for c in cells if c.flagged
            ]
            if decay_half_life_days is not None:
                payload["decay_half_life_days"] = decay_half_life_days
        if getattr(args, "pairwise_calibration", False):
            from dataclasses import asdict as _asdict
            payload["pairwise_calibration"] = [_asdict(c) for c in pairwise]
            payload["pairwise_calibration_warnings"] = [
                f"Jev pairwise pick {c.winner_slug!r} has {c.success_rate:.0%} success "
                f"rate over {c.n} picks; consider lowering pairwise_weight or rephrasing "
                f"the pairwise question"
                for c in pairwise if c.flagged
            ]
        print(_json.dumps(payload, indent=2))
    else:
        out = report_mod.render_text(agg)
        if calibration is not None:
            out += "\n\n" + report_mod.render_calibration_text(
                calibration,
                decay_half_life_days=decay_half_life_days,
            )
        if getattr(args, "pairwise_calibration", False):
            out += "\n\n" + report_mod.render_pairwise_calibration_text(pairwise)
        print(out)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
