"""Fetch live Artificial Analysis (AA) Intelligence Index scores.

Pulls each model's headline AA Intelligence Index from
https://artificialanalysis.ai/models/<slug>. The Intelligence Index is
AA's official composite — versioned (currently v4.3.2) and weighted
over 10 evaluations. This is the same number AA publishes on its model
pages and leaderboards.

What this script does NOT do (yet):
- It does NOT extract per-component scores (Terminal-Bench, AA-Briefcase,
  etc.). AA exposes the composite as the headline number; the components
  live in interactive charts, not stable URLs.
- It does NOT handle Coding Index or Agentic Index — those are different
  composites on different pages. Run separately if you need them.

Slug mapping:
    Our YAML slugs (e.g. "openai/gpt-5.4-mini") are provider/slug form.
    AA uses bare slugs (e.g. "gpt-5-mini"). The AA_SLUG_OVERRIDES dict
    below maps our slugs → AA's URL slugs. Add entries as you add models.

Usage:
    python scripts/fetch_aa_scores.py                # show current vs YAML
    python scripts/fetch_aa_scores.py --json         # machine-readable
    python scripts/fetch_aa_scores.py --apply        # update YAML in place
    python scripts/fetch_aa_scores.py --slug kimi-k3 # one model only

Why this exists: a paper like AA Intelligence Index has a published
methodology anyone can verify. We use it as the canonical "AA overall"
score alongside our 12-source composite. When AA's numbers shift (they
re-evaluate after launch), this script picks up the change in seconds.
"""
from __future__ import annotations
import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from aa_slugs import AA_SLUG_OVERRIDES  # noqa: E402

BENCHMARKS_PATH = REPO_ROOT / "data" / "model_benchmarks.yaml"

AA_BASE_URL = "https://artificialanalysis.ai"
DEFAULT_TIMEOUT: float = 30.0

# AA_SLUG_OVERRIDES is imported at module top from scripts/aa_slugs.py
# (single source of truth used by fetch_aa_scores + add_model).

# Regexes for extracting JSON-embedded values from the AA model page.
# AA escapes JSON quotes in HTML, so we look for `\\":` patterns.
# We capture the FIRST occurrence of each — the page embeds many benchmark
# runs, but the headline Intelligence Index is always the first one shown.
RE_INTELLIGENCE_INDEX = re.compile(r'intelligenceIndex\\?":\s*([0-9.]+)')


class AAError(Exception):
    """Raised when AA fetch fails for a model."""


def fetch_intelligence_index(aa_slug: str, *, timeout: float = DEFAULT_TIMEOUT) -> float:
    """Fetch the headline AA Intelligence Index for one model.

    Returns the score as a float in 0-100 (AA publishes 0-100).
    Raises AAError on HTTP / parse failure.
    """
    url = f"{AA_BASE_URL}/models/{aa_slug}"
    req = urllib.request.Request(url, headers={
        "User-Agent": "openspec-model-router/1.0 (AA score fetcher)",
        "Accept": "text/html",
    })
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            html = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        raise AAError(f"HTTP {e.code} for {aa_slug}") from e
    except urllib.error.URLError as e:
        raise AAError(f"network error for {aa_slug}: {e}") from e

    m = RE_INTELLIGENCE_INDEX.search(html)
    if not m:
        raise AAError(f"intelligenceIndex not found in {aa_slug} page")
    return float(m.group(1))


def load_yamlslugs(path: Path = BENCHMARKS_PATH) -> list[str]:
    """Return our YAML slugs (preserves order)."""
    try:
        import yaml
    except ImportError:
        sys.exit("PyYAML not installed. Run: uv pip install pyyaml")
    with open(path) as f:
        cfg = yaml.safe_load(f)
    return list(cfg.get("models", {}).keys())


def fetch_all(slugs: list[str] | None = None) -> dict[str, dict]:
    """Fetch AA Intelligence Index for all configured models.

    Returns dict[our_slug → {aa_slug, intelligence_index, error}].
    """
    if slugs is None:
        slugs = load_yamlslugs()
    results: dict[str, dict] = {}
    for s in slugs:
        aa_slug = AA_SLUG_OVERRIDES.get(s, s)
        rec: dict = {"aa_slug": aa_slug}
        try:
            rec["intelligence_index"] = fetch_intelligence_index(aa_slug)
        except AAError as e:
            rec["error"] = str(e)
        results[s] = rec
    return results


def diff_against_yaml(
    results: dict[str, dict],
    path: Path = BENCHMARKS_PATH,
) -> dict[str, dict]:
    """Compare fetched AA Intelligence Index to what's currently in YAML.

    Note: the YAML stores 10 component scores (aa_briefcase_elo, etc.)
    NOT the AA Intelligence Index overall. We compute the YAML composite
    (0-100 scale) for comparison, and also report whatever raw value
    is in `aa_intelligence_index` if it exists.

    Returns dict[our_slug → {yaml_composite, aa_published, delta, note}].
    """
    try:
        import yaml
    except ImportError:
        sys.exit("PyYAML not installed.")
    with open(path) as f:
        cfg = yaml.safe_load(f)
    weights = cfg.get("weights", {})
    models = cfg.get("models", {})

    # Lazy import score_models for composite computation
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    try:
        import score_models
    except ImportError as e:
        sys.exit(f"cannot import score_models: {e}")

    out: dict[str, dict] = {}
    for slug, rec in results.items():
        model_entry = models.get(slug, {})
        # Compute our YAML composite (in 0-1) and scale to 0-100 to compare with AA
        yaml_composite_0_1: float | None = None
        try:
            yaml_composite_0_1, _ = score_models.composite_score(model_entry, weights)
        except Exception:
            yaml_composite_0_1 = None
        yaml_value_0_100 = yaml_composite_0_1 * 100 if yaml_composite_0_1 is not None else None
        # AA's overall published number (if we have it in YAML)
        aa_stored = model_entry.get("aa_intelligence_index")

        if "intelligence_index" not in rec:
            out[slug] = {
                "yaml_composite_0_100": round(yaml_value_0_100, 1) if yaml_value_0_100 is not None else None,
                "aa_intelligence_index_stored": aa_stored,
                "aa_fetched": None,
                "note": rec.get("error", "fetch failed"),
            }
            continue
        fetched = rec["intelligence_index"]
        # Compare AA's published to our composite (same scale: 0-100)
        delta = (fetched - yaml_value_0_100) if yaml_value_0_100 is not None else None
        if delta is None:
            note = "fetched ok; cannot compare (yaml composite missing)"
        elif abs(delta) < 5:
            note = f"agreement (Δ={delta:+.1f})"
        elif delta > 0:
            note = f"our composite is LOWER than AA by {delta:.1f}"
        else:
            note = f"our composite is HIGHER than AA by {-delta:.1f}"
        out[slug] = {
            "yaml_composite_0_100": round(yaml_value_0_100, 1) if yaml_value_0_100 is not None else None,
            "aa_intelligence_index_stored": aa_stored,
            "aa_fetched": round(fetched, 1),
            "delta_vs_yaml": round(delta, 1) if delta is not None else None,
            "note": note,
        }
    return out


def apply_to_yaml(
    updates: dict[str, float],
    path: Path = BENCHMARKS_PATH,
) -> None:
    """Write fetched values into the YAML, preserving everything else.

    Only updates `aa_intelligence_index` for each model — leaves all
    other fields (per-component scores, capability_tags, etc.) untouched.
    Adds `aa_intelligence_index_source: "artificialanalysis.ai (fetched)"`
    if the field doesn't already exist.
    """
    try:
        import yaml
    except ImportError:
        sys.exit("PyYAML not installed.")
    with open(path) as f:
        cfg = yaml.safe_load(f)
    models = cfg.get("models", {})
    for slug, value in updates.items():
        if slug not in models:
            print(f"  skip {slug}: not in YAML", file=sys.stderr)
            continue
        models[slug]["aa_intelligence_index"] = round(value, 1)
        if "aa_intelligence_index_source" not in models[slug]:
            models[slug]["aa_intelligence_index_source"] = "artificialanalysis.ai (fetched)"
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False)
    print(f"Updated {path}", file=sys.stderr)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--slug", help="Fetch one model only (our YAML slug)")
    ap.add_argument("--json", action="store_true", help="Machine-readable JSON output")
    ap.add_argument("--apply", action="store_true",
                    help="Write fetched values back into the YAML")
    ap.add_argument("--benchmarks", type=Path, default=BENCHMARKS_PATH,
                    help="Path to model_benchmarks.yaml")
    ap.add_argument("--diff", action="store_true",
                    help="Default behavior: fetch AA Intelligence Index per model, "
                         "compare to YAML value, report drift.")
    args = ap.parse_args()
    # No args = default to diff (the most common operator workflow).

    if args.slug:
        if args.slug not in AA_SLUG_OVERRIDES:
            print(f"Unknown slug {args.slug!r}. Add it to AA_SLUG_OVERRIDES first.",
                  file=sys.stderr)
            return 1
        try:
            score = fetch_intelligence_index(AA_SLUG_OVERRIDES[args.slug])
        except AAError as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1
        print(f"{args.slug} (AA slug={AA_SLUG_OVERRIDES[args.slug]}): {score}")
        return 0

    print(f"Fetching AA Intelligence Index from {AA_BASE_URL}...", file=sys.stderr)
    slugs = load_yamlslugs(args.benchmarks)
    results = fetch_all(slugs)
    diff = diff_against_yaml(results, args.benchmarks)

    if args.json:
        print(json.dumps({"results": results, "diff": diff}, indent=2))
        return 0

    print()
    print(f"{'slug':30s}  {'yaml_comp':>10s}  {'aa_pub':>8s}  {'delta':>7s}  note")
    print("-" * 80)
    for slug, d in diff.items():
        yc = f"{d['yaml_composite_0_100']:.1f}" if d['yaml_composite_0_100'] is not None else "—"
        af = f"{d['aa_fetched']:.1f}" if d['aa_fetched'] is not None else "—"
        delta = f"{d['delta_vs_yaml']:+.1f}" if d.get('delta_vs_yaml') is not None else "—"
        print(f"{slug:30s}  {yc:>10s}  {af:>8s}  {delta:>7s}  {d['note']}")

    print()
    print("yaml_comp = our 12-source composite, scaled to 0-100 (post-shrinkage)")
    print("aa_pub    = AA's published Intelligence Index from artificialanalysis.ai")
    print("delta     = aa_pub - yaml_comp; |delta| < 5 is good agreement")
    print()
    print("Use --apply to write the fetched AA scores into the YAML.",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
