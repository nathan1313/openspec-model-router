"""Score models from data/model_benchmarks.yaml using weighted composite + coverage shrinkage.

Usage:
    python scripts/score_models.py                    # rank all models
    python scripts/score_models.py --slug kimi-k3     # show details for one
    python scripts/score_models.py --check-sources    # source population report
    python scripts/score_models.py --json             # machine-readable output

Composite scoring algorithm:
  1. For each model, collect available scores from each of the 12
     gold-standard sources (10 AA Intelligence Index v4.3.2
     components + SWE-bench Verified + LMArena Elo).
  2. Compute raw_composite = weighted average over AVAILABLE sources only.
  3. Compute confidence = n_avail / n_sources (linear, not sqrt).
  4. If confidence < 0.4, halve it (penalty for very sparse data).
  5. coverage_factor = min(1.0, confidence).
  6. final = raw_composite * coverage_factor + neutral * (1 - coverage_factor)

Why linear shrinkage (not sqrt): sqrt was too lenient. A model with
35% coverage got 59% confidence, letting it outrank a model with 70%
coverage. Linear shrinkage + 0.5x penalty below 40% ensures that
well-measured models outrank sparsely-measured ones.

This is intentionally simple — the goal is to give the router a
trustable "published quality" axis backed by multi-source consensus,
not to build a leaderboard.
"""

from __future__ import annotations
import argparse
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS_PATH = REPO_ROOT / "data" / "model_benchmarks.yaml"

NEUTRAL = 0.5  # Composite pulled toward this when coverage is low (legacy [0.5, 1.0] scale)
# Elo normalization: maps scores to [0, 1].
# AA-Briefcase / GDPval-AA use Elo where weak models score ~800-1100
# (below LMArena's 1200 floor). LMArena uses ~1100-1700.
# Use one normalized range that handles both: [ELO_LO, ELO_HI].
ELO_LO, ELO_HI = 800, 1700

SOURCE_FIELDS = {
    # Source name in YAML        → (raw field names to look up; first present wins)
    # GOLD STANDARD: 12 sources, all AA Intelligence Index v4.3.2
    # components + SWE-bench Verified + LMArena Elo.

    # AA Intelligence Index v4.3.2 components (10):
    "aa_briefcase_elo":    ("aa_briefcase_elo",),       # agentic knowledge work
    "gdpval_aa_elo":       ("gdpval_aa_elo",),          # office productivity
    "automation_bench_aa": ("automation_bench_aa",),    # automated workflows
    "terminal_bench_4":    ("terminal_bench_4", "terminal_bench"),  # terminal/CLI
    "scicode":             ("scicode",),                # scientific code
    "aa_lcr":              ("aa_lcr",),                 # long-context retrieval
    "aa_omniscience":      ("aa_omniscience",),         # knowledge/reasoning
    "hle":                 ("hle",),                    # Humanity's Last Exam
    "gdp_pdf":             ("gdp_pdf",),                # document understanding
    "crit_pt":             ("crit_pt",),                # research-level physics

    # Industry-standard additions (2):
    "swe_bench_verified":  ("swe_bench_verified", "vals_swe_verified"),  # code standard
    "lmarena_elo":         ("lmarena_elo",),            # human preference
}

# n_sources is read from the YAML at load time. This default is the
# fallback if the YAML doesn't specify it (for backward compat).
DEFAULT_N_SOURCES = 12

# AA Intelligence Index v4.3.2 category mapping. AA groups their 10
# components into 4 categories: Agents 30%, Coding 20%, General 30%,
# Scientific Reasoning 20%. SWE-bench Verified and LMArena Elo are
# our additions — assigned to Coding and General respectively.
# These are the canonical groupings AA uses (see artificialanalysis.ai/methodology).
CATEGORY_OF_SOURCE: dict[str, str] = {
    # Agents (5 sources)
    "aa_briefcase_elo":    "agents",
    "gdpval_aa_elo":       "agents",
    "automation_bench_aa": "agents",
    "terminal_bench_4":    "agents",
    "aa_lcr":              "agents",
    # Coding (1 source — SWE-bench Verified is the industry standard)
    "swe_bench_verified":  "coding",
    # General (3 sources)
    "aa_omniscience":      "general",
    "hle":                 "general",
    "lmarena_elo":         "general",
    # Scientific Reasoning (3 sources)
    "scicode":             "scientific",
    "crit_pt":             "scientific",
    "gdp_pdf":             "scientific",
}

# Task-type → category-weight profile. AA's default is the equal-weight
# 30/20/30/20 split. For a given task_type we shift emphasis:
#   code-related tasks (code_change, test, refactor, config) → more weight on Coding
#   doc tasks → more weight on General
#   scientific reasoning tasks → more on Scientific
#   debug/plan → balanced with Agents lean (multi-step reasoning)
#   explain → General-heavy (clarity + reasoning)
# The base split is also exposed as 'balanced' (AA's default 30/20/30/20).
#
# When YAML provides `task_weights`, those override these defaults.
DEFAULT_TASK_WEIGHTS: dict[str, dict[str, float]] = {
    # AA-canonical balanced profile (used when task_type is unknown)
    "balanced":   {"agents": 0.30, "coding": 0.20, "general": 0.30, "scientific": 0.20},
    # Code-related tasks — heavy Coding, modest Agents
    "code_change": {"agents": 0.20, "coding": 0.50, "general": 0.20, "scientific": 0.10},
    "refactor":    {"agents": 0.20, "coding": 0.50, "general": 0.20, "scientific": 0.10},
    "test":        {"agents": 0.25, "coding": 0.40, "general": 0.25, "scientific": 0.10},
    "config":      {"agents": 0.30, "coding": 0.35, "general": 0.25, "scientific": 0.10},
    # Documentation — General-focused (knowledge/reasoning + human preference)
    "doc":         {"agents": 0.15, "coding": 0.10, "general": 0.60, "scientific": 0.15},
    # Debugging — Agents-heavy (multi-step reasoning + tool use)
    "debug":       {"agents": 0.45, "coding": 0.30, "general": 0.20, "scientific": 0.05},
    # Code explanation — General-heavy (clarity + reasoning), some coding
    "explain":     {"agents": 0.15, "coding": 0.25, "general": 0.50, "scientific": 0.10},
    # Scientific/Research — Scientific-heavy (research reasoning + knowledge)
    "scientific":  {"agents": 0.10, "coding": 0.10, "general": 0.30, "scientific": 0.50},
    # Architectural planning — balanced with slight Agents lean
    "plan":        {"agents": 0.40, "coding": 0.20, "general": 0.30, "scientific": 0.10},
}


def normalize_elo(elo: float) -> float:
    """Map Elo [ELO_LO, ELO_HI] → [0.0, 1.0]."""
    if elo is None:
        return None
    return max(0.0, min(1.0, (elo - ELO_LO) / (ELO_HI - ELO_LO)))


def get_score(model: dict, source_key: str) -> float | None:
    """Look up the score for a model on a given source. Returns normalized 0-1 or None.

    Normalization rules (12 gold-standard sources):
      - Elo-based (3): lmarena_elo, aa_briefcase_elo, gdpval_aa_elo
        → normalize_elo() from [ELO_LO=800, ELO_HI=1700] to [0, 1]
      - Percentage 0-100 (8): aa_intelligence_index not used; AA components:
        terminal_bench_4, scicode, aa_lcr, aa_omniscience, hle, gdp_pdf,
        crit_pt, automation_bench_aa
        → divide by 100
      - Already 0-1 (1): swe_bench_verified
    """
    fields = SOURCE_FIELDS[source_key]
    for field in fields:
        if model.get(field) is not None:
            val = model[field]
            if source_key in ("lmarena_elo", "aa_briefcase_elo", "gdpval_aa_elo"):
                return normalize_elo(val)
            if source_key in ("automation_bench_aa", "terminal_bench_4", "scicode",
                             "aa_lcr", "aa_omniscience", "hle", "gdp_pdf", "crit_pt"):
                # Stored as 0-100 in YAML; normalize to 0-1.
                return float(val) / 100.0
            # swe_bench_verified: already 0-1
            return float(val)
    return None


def load_models(path: Path = BENCHMARKS_PATH) -> tuple[dict, dict, int]:
    """Load YAML config. Returns (weights_dict, models_dict, n_sources)."""
    try:
        import yaml
    except ImportError:
        sys.exit("PyYAML not installed. Run: uv pip install pyyaml")
    with open(path) as f:
        cfg = yaml.safe_load(f)
    n_sources = cfg.get("n_sources", len(SOURCE_FIELDS))
    return cfg.get("weights", {}), cfg.get("models", {}), n_sources


def composite_score(model: dict, weights: dict, n_sources: int | None = None) -> tuple[float, dict]:
    """Compute composite quality score for one model.

    v0.14.0+: if `aa_intelligence_index` is set on the model (the canonical
    AA published number, fetched via scripts/fetch_aa_scores.py), use it
    as the global aa_score instead of recomputing from 12 components.
    The 12-component composite is still computed for the per-category
    breakdown (task-aware scoring).

    Returns (legacy_final, breakdown) where:
      - legacy_final: float in [0.5, 1.0]. The original weighted-average-
        pulled-toward-0.5 formula. Kept for backward compatibility with
        tests that expect [0.5, 1.0].
      - aa_score: float in [0, 100]. The unscaled weighted average × 100,
        matches Artificial Analysis Intelligence Index scale. **Use this
        for router decisions** — `legacy_final` ≠ AA's published numbers.
      - confidence: float in [0, 1]. Linear n_avail / n_sources, halved
        if <40%. Independent of aa_score; tells the router how much to
        trust the number.
      - category_composites_aa: dict[category → 0-100]. Per-category
        composites on AA's scale, used for task-aware re-weighting.

    Why both legacy_final and aa_score: legacy_final was designed before
    we cross-checked against AA's published numbers. The fetcher
    (scripts/fetch_aa_scores.py) revealed our [0.5, 1.0] scale doesn't
    match AA's [0-100] scale — our 0.50 = AA ~25, but AA's 0.50 = AA 50.
    New code should use aa_score + AA's threshold (~30 for mid-tier cut).
    """
    if n_sources is None:
        n_sources = DEFAULT_N_SOURCES
    breakdown = {}
    sources = {}
    for source_key in SOURCE_FIELDS:
        score = get_score(model, source_key)
        if score is not None:
            sources[source_key] = score
            breakdown[source_key] = score

    # v0.14.0+: check the AA-published headline FIRST. If the operator
    # fetched AA's published Intelligence Index for this model (the
    # canonical signal at the top of data/model_benchmarks.yaml), prefer
    # it as the aa_score regardless of per-component coverage. Per-component
    # scores are still consulted for the legacy composite and task-aware
    # category breakdown, but absence of those sources no longer makes
    # the headline invisible.
    yaml_aa: float | None = None
    raw = model.get("aa_intelligence_index")
    if raw is not None:
        try:
            yaml_aa = float(raw)
        except (TypeError, ValueError):
            yaml_aa = None

    if not sources:
        # No per-component data. The legacy composite is genuinely unknown,
        # so legacy_final stays at neutral (0.5). The AA headline, if
        # present, IS the signal — surface it as aa_score with a small
        # non-zero confidence so the policy's existing threshold check
        # (PUBLISHED_QUALITY_AA_THRESHOLD in policy.py line 172) becomes
        # the decisive signal rather than stacking a "no confidence"
        # penalty on top of the threshold penalty.
        #
        # confidence = 0.5 / n_sources is intentionally below the 0.4
        # floor used in src/openspec_model_router/policy.py:230 — that
        # means the policy still applies the +1 low-confidence penalty,
        # mirroring a well-measured model whose AA happens to fall below
        # the threshold. Without `aa_intelligence_index`, we fall through
        # to the legacy `confidence: 0.0` (no-data contract preserved).
        #
        # Mirrors the loader in src/openspec_model_router/config.py
        # (_load_published_quality_scores), which already takes the same
        # YAML field. Without this confidence value the CLI would lie
        # about a model the live router actually scores from the YAML.
        empty_cats_aa = {c: 0.0 for c in CATEGORY_OF_SOURCE.values()}
        if yaml_aa is not None:
            aa_score = yaml_aa
            # Round to 4 dp to keep CLI tables readable but avoid
            # float-dust differences across runs.
            headline_confidence = round(0.5 / n_sources, 4)
        else:
            aa_score = 0.0
            headline_confidence = 0.0
        return NEUTRAL, {
            "reason": "no_data",
            "coverage": f"0/{n_sources}",
            "aa_score": aa_score,
            "confidence": headline_confidence,
            "category_composites_aa": empty_cats_aa,
            "aa_source": "yaml_headline_only" if yaml_aa is not None else None,
        }

    # Raw composite: weighted average over available sources only.
    total_w = sum(weights.get(k, 0) for k in sources)
    if total_w == 0:
        empty_cats_aa = {c: 0.0 for c in CATEGORY_OF_SOURCE.values()}
        return NEUTRAL, {
            "reason": "no_weights",
            "coverage": f"0/{n_sources}",
            "aa_score": 0.0,
            "confidence": 0.0,
            "category_composites_aa": empty_cats_aa,
            **breakdown,
        }

    raw_composite = sum(v * weights.get(k, 0) / total_w for k, v in sources.items())  # [0, 1]
    # v0.14.0+: prefer the AA-published number if it's set on the model.
    # The 12-component composite is calibrated against AA, but our
    # per-component data is sometimes off — AA's headline is the
    # authoritative signal. yaml_aa was resolved above (single source
    # of truth for both this path and the no-data early-return).
    if yaml_aa is not None:
        aa_score = yaml_aa
    else:
        aa_score = raw_composite * 100.0  # [0, 100] — matches AA Intelligence Index
    n_avail = len(sources)
    # Confidence = n_avail / n_sources, linear (not sqrt).
    # Linear confidence + floor penalty gives stronger shrinkage than sqrt.
    confidence = n_avail / n_sources if n_sources else 0
    if confidence < 0.4:
        confidence *= 0.5  # halve confidence for sparse data
    coverage_factor = min(1.0, confidence)
    # Legacy formula (kept for backward compat with tests + CLI display).
    # The actual quality decision uses aa_score + a separate confidence
    # signal (see PUBLISHED_QUALITY_* in policy.py).
    legacy_final = raw_composite * coverage_factor + NEUTRAL * (1 - coverage_factor)

    # Per-category composites on AA scale (0-100).
    category_composites_aa = compute_category_composites_aa(sources, weights)

    breakdown["raw_composite"] = raw_composite
    breakdown["aa_score"] = aa_score
    breakdown["confidence"] = confidence
    breakdown["coverage"] = f"{n_avail}/{n_sources}"
    breakdown["coverage_factor"] = coverage_factor
    breakdown["final"] = legacy_final  # backward-compat alias
    breakdown["category_composites_aa"] = category_composites_aa
    return legacy_final, breakdown


def compute_category_composites_aa(
    sources: dict[str, float],
    weights: dict,
) -> dict[str, float]:
    """Compute one composite per AA category on AA's 0-100 scale.

    Unlike the global composite, per-category values are NOT shrunk
    toward 0.5 — they're the raw weighted average within the category,
    multiplied by 100. A model with 0 sources in a category returns 0.0
    (clearly "no data" rather than "average").

    Returns dict[category_name → aa_score_in_[0..100]].
    """
    by_cat: dict[str, dict[str, float]] = {
        "agents": {}, "coding": {}, "general": {}, "scientific": {},
    }
    for src_key, score in sources.items():
        cat = CATEGORY_OF_SOURCE.get(src_key)
        if cat:
            by_cat[cat][src_key] = score

    composites: dict[str, float] = {}
    for cat, cat_sources in by_cat.items():
        if not cat_sources:
            composites[cat] = 0.0  # explicit "no data"
            continue
        total_w = sum(weights.get(k, 0) for k in cat_sources)
        if total_w == 0:
            composites[cat] = 0.0
            continue
        raw = sum(v * weights.get(k, 0) / total_w for k, v in cat_sources.items())
        composites[cat] = raw * 100.0  # AA scale
    return composites


def task_aware_score(
    category_composites: dict[str, float],
    task_weights: dict[str, float],
    *,
    missing_default: float = 0.0,
) -> float:
    """Re-weight per-category composites for a specific task type.

    `task_weights` maps category name → weight (must sum to 1.0).
    Returns the weighted composite.

    `missing_default` is the value substituted for categories that have
    no data. Defaults to 0.0 (AA-scale, "no data"). Pass NEUTRAL=0.5
    for the legacy [0.5, 1.0] scale where missing data meant "average".
    """
    if not task_weights:
        return missing_default
    total_w = sum(task_weights.values())
    if total_w <= 0:
        return missing_default
    return sum(
        category_composites.get(cat, missing_default) * (w / total_w)
        for cat, w in task_weights.items()
    )


def get_task_weights(task_type: str, yaml_overrides: dict | None = None) -> dict[str, float]:
    """Resolve task_type → category weights.

    Order of precedence:
      1. yaml_overrides[task_type] if provided
      2. DEFAULT_TASK_WEIGHTS[task_type] if known
      3. DEFAULT_TASK_WEIGHTS["balanced"] as fallback (AA's 30/20/30/20)
    """
    if yaml_overrides and task_type in yaml_overrides:
        return yaml_overrides[task_type]
    if task_type in DEFAULT_TASK_WEIGHTS:
        return DEFAULT_TASK_WEIGHTS[task_type]
    return DEFAULT_TASK_WEIGHTS["balanced"]


def rank_models(weights: dict, models: dict, n_sources: int | None = None) -> list[tuple[str, float, dict]]:
    """Return [(slug, final_score, breakdown), ...] sorted by final_score descending."""
    scored = []
    for slug, m in models.items():
        final, breakdown = composite_score(m, weights, n_sources)
        scored.append((slug, final, breakdown))
    scored.sort(key=lambda x: -x[1])
    return scored


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--slug", help="Show detailed breakdown for one model")
    ap.add_argument("--json", action="store_true", help="Machine-readable JSON output")
    ap.add_argument("--benchmarks", type=Path, default=BENCHMARKS_PATH, help="Path to model_benchmarks.yaml")
    ap.add_argument("--check-sources", action="store_true",
                    help="Show source population (how many models have each source)")
    ap.add_argument("--task-type", type=str, default=None,
                    help="Show task-aware ranking for a task type "
                         "(e.g. code_change, refactor, test, doc). "
                         "Uses DEFAULT_TASK_WEIGHTS to reweight the 4 "
                         "AA categories (agents/coding/general/scientific).")
    args = ap.parse_args()

    weights, models, n_sources = load_models(args.benchmarks)

    if args.check_sources:
        # Population report: helps decide if a source is "niche" or "core".
        from collections import Counter
        pop = Counter()
        for m in models.values():
            for sk in SOURCE_FIELDS:
                if get_score(m, sk) is not None:
                    pop[sk] += 1
        n_models = len(models)
        print(f"Source population across {n_models} models:")
        print(f"  {'source':25s}  {'models':>7s}  {'pct':>6s}  {'weight':>7s}")
        for sk in SOURCE_FIELDS:
            count = pop[sk]
            pct = 100 * count / n_models if n_models else 0
            w = weights.get(sk, 0)
            print(f"  {sk:25s}  {count:>3d}/{n_models:<3d}  {pct:>5.1f}%  {w:>7.3f}")
        core = sum(1 for c in pop.values() if c >= 3)
        print(f"\n{n_sources} core sources (≥3 models each): {core}")
        return 0

    ranked = rank_models(weights, models, n_sources)

    if args.task_type:
        # Re-rank using task-aware weighting.
        task_w = get_task_weights(args.task_type)
        print("=" * 78)
        print(f"Task-aware ranking for task_type={args.task_type!r}")
        print(f"  category weights: {task_w}")
        print(f"  {'rank':>4s}  {'slug':30s}  {'task_score':>10s}  {'aa_score':>8s}  notes")
        print("-" * 85)
        # Re-rank using AA-scale category composites.
        rescored = []
        for slug, _final, breakdown in ranked:
            cat_aa = breakdown.get("category_composites_aa", {})
            task_s = task_aware_score(cat_aa, task_w)
            aa_s = breakdown.get("aa_score", 0.0)
            rescored.append((slug, task_s, aa_s, breakdown))
        rescored.sort(key=lambda x: -x[1])
        for i, (slug, task_s, aa_s, _bd) in enumerate(rescored, 1):
            notes = (models[slug].get("notes") or "").strip().split("\n")[0][:35]
            print(f"{i:>4d}  {slug:30s}  {task_s:>10.2f}  {aa_s:>8.2f}  {notes}")
        print("\n  (task_score on AA scale 0-100; aa_score = unscaled global composite × 100)")
        return 0

    if args.slug:
        if args.slug not in models:
            print(f"Unknown slug: {args.slug}", file=sys.stderr)
            print(f"Available: {sorted(models.keys())}", file=sys.stderr)
            return 1
        final, breakdown = composite_score(models[args.slug], weights)
        if args.json:
            print(json.dumps({"slug": args.slug, "final": final, "breakdown": breakdown}, indent=2))
        else:
            print(f"=== {args.slug} ===")
            print(f"  legacy_final:   {final:.3f}  (kept for backward compat)")
            print(f"  aa_score:       {breakdown.get('aa_score', 0):.2f}  (0-100, AA-equivalent)")
            print(f"  confidence:     {breakdown.get('confidence', 0):.3f}  (linear, 0.5x if <40%)")
            print(f"  coverage:       {breakdown.get('coverage', '?')}")
            cats = breakdown.get("category_composites_aa", {})
            print(f"  cats_aa:        agents={cats.get('agents',0):.1f} coding={cats.get('coding',0):.1f} "
                  f"general={cats.get('general',0):.1f} scientific={cats.get('scientific',0):.1f}")
        return 0

    if args.json:
        print(json.dumps([
            {"slug": slug, "final": final, "breakdown": breakdown, "tier": models[slug].get("tier")}
            for slug, final, breakdown in ranked
        ], indent=2))
        return 0

    print("=" * 78)
    print(f"{'rank':>4s}  {'slug':30s}  {'aa':>5s}  {'conf':>5s}  {'cov':>6s}  {'tier':>4s}  notes")
    print("-" * 78)
    for i, (slug, final, breakdown) in enumerate(ranked, 1):
        aa_s = breakdown.get("aa_score", 0)
        conf = breakdown.get("confidence", 0)
        cov = breakdown.get("coverage", "?")
        tier = models[slug].get("tier", "?")
        notes = (models[slug].get("notes") or "").strip().split("\n")[0][:35]
        aa_str = f"{aa_s:.1f}" if isinstance(aa_s, (int, float)) else "  N/A"
        conf_str = f"{conf:.2f}" if isinstance(conf, (int, float)) else "  N/A"
        print(f"{i:>4d}  {slug:30s}  {aa_str:>5s}  {conf_str:>5s}  {cov:>6s}  {tier:>4d}  {notes}")
    print()
    print("Scoring (v0.14.0+):")
    print(f"  aa_score = AA Intelligence Index from YAML if set;")
    print(f"             otherwise weighted average over 12 sources × 100.")
    print(f"  Per-category composites still computed from 12 sources (for task-aware ranking).")
    print(f"  Confidence = min(1, coverage / {n_sources}) linear, halved if <40%.")
    print(f"  Threshold (PUBLISHED_QUALITY_AA_THRESHOLD = 30): below mid-tier → +1 rank penalty.")
    print(f"  Use --task-type <name> to re-rank by category weights.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
