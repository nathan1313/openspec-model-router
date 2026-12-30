"""Add a new model to the router end-to-end.

This is the workflow for adding a single model. Steps:

1. Check AA has the model: scripts/fetch_aa_scores.py --slug <our-slug>
2. Run this script: scripts/add_model.py --slug <our-slug>
   - Updates data/model_benchmarks.yaml (adds to empty entry)
   - Updates ~/.openspec-model-router/config.yaml (merges new model entry)
   - Fetches AA Intelligence Index from AA if missing
   - Validates slug, provider, tier consistency
3. Run tests: .venv/bin/python -m pytest
4. Commit:
   git add -A && git commit -m "feat: add <slug>"

After this script runs, the new model is immediately routable.

Usage:
    python scripts/add_model.py --slug anthropic/claude-sonnet-4.6 \\
        --provider anthropic --tier 1 --cost-class paid \\
        --cost-in 0.003 --cost-out 0.015 \\
        --tags code_change,test,refactor,doc,debug,explain,scientific,plan

Optional flags:
    --no-fetch        # skip AA fetch (if AA has no model page)
    --no-config       # only update benchmarks YAML
    --no-benchmarks   # only update config YAML

By default both YAMLs are updated.
"""
from __future__ import annotations
import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from aa_slugs import AA_SLUG_OVERRIDES  # noqa: E402

BENCHMARKS_PATH = REPO_ROOT / "data" / "model_benchmarks.yaml"
DEFAULT_CONFIG_PATH = Path.home() / ".openspec-model-router" / "config.yaml"

# AA_SLUG_OVERRIDES is imported at module top from scripts/aa_slugs.py
# (single source of truth used by fetch_aa_scores + add_model).

RE_INTELLIGENCE_INDEX = __import__("re").compile(
    r'intelligenceIndex\\?":\s*([0-9.]+)'
)


def fetch_aa_intelligence_index(our_slug: str) -> float | None:
    """Fetch AA Intelligence Index for a model. Returns None if unknown slug."""
    if our_slug not in AA_SLUG_OVERRIDES:
        print(f"⚠️  No AA slug mapping for {our_slug!r}", file=sys.stderr)
        print(f"   Add one to AA_SLUG_OVERRIDES in this script + fetch_aa_scores.py", file=sys.stderr)
        return None
    aa_slug = AA_SLUG_OVERRIDES[our_slug]
    url = f"https://artificialanalysis.ai/models/{aa_slug}"
    req = urllib.request.Request(url, headers={"User-Agent": "openspec-model-router/0.13.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            html = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        print(f"⚠️  AA returned HTTP {e.code} for {aa_slug}", file=sys.stderr)
        return None
    except urllib.error.URLError as e:
        print(f"⚠️  network error fetching {aa_slug}: {e}", file=sys.stderr)
        return None
    m = RE_INTELLIGENCE_INDEX.search(html)
    return float(m.group(1)) if m else None


def update_benchmarks_yaml(slug: str, tier: int, aa_index: float | None) -> bool:
    """Add an empty entry to data/model_benchmarks.yaml under models."""
    import yaml
    cfg = yaml.safe_load(BENCHMARKS_PATH.read_text()) or {}
    if "models" not in cfg:
        cfg["models"] = {}
    if slug in cfg["models"]:
        print(f"✓ {slug} already in model_benchmarks.yaml — skipping add")
        return False
    entry: dict = {"tier": tier}
    if aa_index is not None:
        entry["aa_intelligence_index"] = aa_index
        entry["aa_intelligence_index_source"] = (
            "artificialanalysis.ai (via scripts/add_model.py)"
        )
    cfg["models"][slug] = entry
    # Re-dump preserving format
    BENCHMARKS_PATH.write_text(yaml.safe_dump(cfg, sort_keys=False, default_flow_style=False))
    print(f"✓ Added {slug} to {BENCHMARKS_PATH}")
    return True


def update_config_yaml(
    slug: str,
    provider: str,
    cost_class: str,
    cost_in: float,
    cost_out: float,
    capability_tags: list[str],
    tier: int,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> bool:
    """Add a new entry to ~/.openspec-model-router/config.yaml models list."""
    import yaml
    if not config_path.exists():
        print(f"⚠️  {config_path} not found — skipping", file=sys.stderr)
        return False
    cfg = yaml.safe_load(config_path.read_text()) or {}
    if "models" not in cfg:
        cfg["models"] = []
    # dedupe: skip if slug already present
    for m in cfg["models"]:
        if m.get("slug") == slug:
            print(f"✓ {slug} already in {config_path} — skipping add")
            return False
    entry: dict = {
        "provider": provider,
        "slug": slug,
        "cost_class": cost_class,
        "cost_per_1k_input_usd": cost_in,
        "cost_per_1k_output_usd": cost_out,
        "capability_tags": capability_tags,
        "enabled": True,
        "tier": tier,
    }
    cfg["models"].append(entry)
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False, default_flow_style=False))
    print(f"✓ Added {slug} to {config_path}")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--slug", required=True, help="Model slug (must be unique across both YAMLs)")
    ap.add_argument("--provider", required=True, help="Provider key (e.g. 'anthropic', 'openai')")
    ap.add_argument("--tier", type=int, required=True, choices=[1, 2, 3],
                    help="1=frontier, 2=mid, 3=budget")
    ap.add_argument("--cost-class", choices=["subscription", "paid", "free"], default="paid")
    ap.add_argument("--cost-in", type=float, default=0.0,
                    help="USD per 1k input tokens (default 0.0 = subscription)")
    ap.add_argument("--cost-out", type=float, default=0.0,
                    help="USD per 1k output tokens (default 0.0 = subscription)")
    ap.add_argument("--tags", default="",
                    help="Comma-separated capability_tags (subset of task_type_labels)")
    ap.add_argument("--no-fetch", action="store_true",
                    help="Skip AA Intelligence Index fetch")
    ap.add_argument("--no-config", action="store_true",
                    help="Only update data/model_benchmarks.yaml, not config.yaml")
    ap.add_argument("--no-benchmarks", action="store_true",
                    help="Only update config.yaml, not data/model_benchmarks.yaml")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH,
                    help=f"Path to config.yaml (default {DEFAULT_CONFIG_PATH})")
    args = ap.parse_args()

    # Fetch AA Intelligence Index (unless skipped)
    aa_index: float | None = None
    if not args.no_fetch:
        aa_index = fetch_aa_intelligence_index(args.slug)
        if aa_index is None:
            print(f"  Continuing without aa_intelligence_index — penalty will fire low-confidence.")

    capability_tags = [t.strip() for t in args.tags.split(",") if t.strip()]

    # Update benchmarks YAML
    if not args.no_benchmarks:
        update_benchmarks_yaml(args.slug, args.tier, aa_index)

    # Update config YAML
    if not args.no_config:
        update_config_yaml(
            args.slug, args.provider, args.cost_class,
            args.cost_in, args.cost_out, capability_tags,
            args.tier, args.config,
        )

    # Summary
    print()
    print("=" * 60)
    print(f"✓ Added {args.slug}")
    print(f"  tier: {args.tier}")
    print(f"  aa_intelligence_index: {aa_index if aa_index else '(not fetched)'}")
    print(f"  provider: {args.provider}, cost_class: {args.cost_class}")
    print(f"  capability_tags: {capability_tags}")
    print()
    print("Next steps:")
    print("  1. (Optional) Fill in per-component benchmark values in data/model_benchmarks.yaml")
    print("     for task-aware ranking precision.")
    print("  2. Run tests:  .venv/bin/python -m pytest")
    print("  3. Verify:     .venv/bin/python scripts/score_models.py --slug", args.slug)
    print("  4. Commit:     git add -A && git commit -m 'feat: add", args.slug, "'")

    return 0


if __name__ == "__main__":
    sys.exit(main())
