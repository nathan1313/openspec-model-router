"""Validate that data/model_benchmarks.yaml and config.yaml are in sync.

Checks (run on every router startup, easy to run manually):

1. Both YAMLs conform to their JSON schemas (catches structural errors:
   missing required fields, wrong types, typos in field names).
2. Every model in config.yaml has an entry in model_benchmarks.yaml.
3. Tiers match between the two YAMLs.
4. Every model in model_benchmarks.yaml has a corresponding entry
   in config.yaml (warning, not error — bench data may exist for
   models you haven't enabled yet).

Usage:
    python scripts/validate.py
    python scripts/validate.py --config /path/to/config.yaml
    python scripts/validate.py --skip-schema  # skip JSON schema check

Exit codes:
    0 — all checks pass
    1 — at least one ERROR (router will misbehave)
    2 — at least one WARNING (worth investigating)

This is also wired into the git pre-commit hook (.git/hooks/pre-commit),
so any commit that breaks a check is blocked.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BENCHMARKS = REPO_ROOT / "data" / "model_benchmarks.yaml"
DEFAULT_CONFIG = Path.home() / ".openspec-model-router" / "config.yaml"


def validate_schemas(benchmarks_path: Path, config_path: Path) -> int:
    """Validate both YAMLs against their JSON schemas.

    Returns 0 on success, 1 on schema violation.
    Silently no-ops if jsonschema isn't installed or schemas aren't present.
    """
    try:
        import yaml
        import jsonschema
    except ImportError:
        return 0

    bench_schema_path = REPO_ROOT / "data" / "model_benchmarks.schema.json"
    cfg_schema_path = REPO_ROOT / "data" / "config.schema.json"

    if not bench_schema_path.exists() or not cfg_schema_path.exists():
        return 0

    bench_schema = json.loads(bench_schema_path.read_text())
    cfg_schema = json.loads(cfg_schema_path.read_text())

    rc = 0
    if benchmarks_path.exists():
        bench = yaml.safe_load(benchmarks_path.read_text()) or {}
        try:
            jsonschema.validate(bench, bench_schema)
            print(f"✓ {benchmarks_path.name}: schema valid")
        except jsonschema.ValidationError as e:
            print(f"❌ {benchmarks_path.name}: schema validation FAILED")
            print(f"   {e.message} (path: {'/'.join(str(p) for p in e.absolute_path)})")
            rc = 1
    if config_path.exists():
        c = yaml.safe_load(config_path.read_text()) or {}
        try:
            jsonschema.validate(c, cfg_schema)
            print(f"✓ {config_path.name}: schema valid")
        except jsonschema.ValidationError as e:
            print(f"❌ {config_path.name}: schema validation FAILED")
            print(f"   {e.message} (path: {'/'.join(str(p) for p in e.absolute_path)})")
            rc = 1
    return rc


def validate(benchmarks_path: Path, config_path: Path) -> int:
    """Run cross-file consistency checks. Returns 0=pass, 1=error, 2=warning."""
    import yaml
    errors: list[str] = []
    warnings: list[str] = []

    # Load both YAMLs
    if benchmarks_path.exists():
        bcfg = yaml.safe_load(benchmarks_path.read_text()) or {}
        bench_models = bcfg.get("models", {}) or {}
    else:
        errors.append(f"Missing {benchmarks_path}")
        bench_models = {}

    if config_path.exists():
        ccfg = yaml.safe_load(config_path.read_text()) or {}
        config_models = ccfg.get("models", []) or []
    else:
        errors.append(f"Missing {config_path}")
        config_models = []

    # Index config by slug
    by_slug = {m.get("slug"): m for m in config_models if m.get("slug")}

    # Check 1+2: every config model must be in benchmarks with matching tier
    for slug, cm in by_slug.items():
        if not cm.get("enabled", True):
            continue  # disabled models don't matter
        if slug not in bench_models:
            errors.append(
                f"{slug}: in config.yaml but NOT in model_benchmarks.yaml — "
                f"router will skip published_quality_penalty for this model"
            )
            continue
        bm = bench_models[slug]
        b_tier = bm.get("tier")
        c_tier = cm.get("tier")
        if b_tier is not None and c_tier is not None and b_tier != c_tier:
            errors.append(
                f"{slug}: tier mismatch — benchmarks={b_tier}, config={c_tier}"
            )
        # Check quality data presence
        if bm.get("aa_intelligence_index") is None and not any(
            k.startswith(("aa_", "scicode", "swe_", "hle", "lmarena_", "crit_", "gdp_"))
            for k in bm.keys()
        ):
            warnings.append(
                f"{slug}: no aa_intelligence_index AND no per-component data — "
                f"router has no quality signal for this model"
            )

    # Check 3: benchmarks models not in config (warning only)
    for slug in bench_models:
        if slug not in by_slug:
            warnings.append(
                f"{slug}: in model_benchmarks.yaml but NOT in config.yaml — "
                f"if intentional (e.g. archived), ignore; otherwise add to config.yaml"
            )

    # Print results
    if errors:
        print(f"❌ {len(errors)} ERRORS", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
    if warnings:
        print(f"⚠️  {len(warnings)} WARNINGS")
        for w in warnings:
            print(f"  - {w}")

    if not errors and not warnings:
        print("✓ All checks passed.")
        return 0
    if errors:
        return 1
    return 2  # warnings only


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--benchmarks", type=Path, default=DEFAULT_BENCHMARKS,
                    help=f"Path to model_benchmarks.yaml (default {DEFAULT_BENCHMARKS})")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                    help=f"Path to config.yaml (default {DEFAULT_CONFIG})")
    ap.add_argument("--skip-schema", action="store_true",
                    help="Skip JSON schema validation (just run consistency checks)")
    args = ap.parse_args()

    # Schema validation first (catches structural errors before semantic ones).
    if not args.skip_schema:
        rc = validate_schemas(args.benchmarks, args.config)
        if rc != 0:
            return rc

    return validate(args.benchmarks, args.config)


if __name__ == "__main__":
    sys.exit(main())
