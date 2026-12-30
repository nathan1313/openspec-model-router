# scripts/

Operator-facing utilities for the openspec-model-router project.

## Quick reference

```bash
# Validate both YAMLs are in sync (run before pushing):
.venv/bin/python scripts/validate.py

# (Once, after clone) Install the pre-commit hook that runs validate.py + pytest:
python scripts/install_hooks.py

# Score all models (matches AA's published numbers when aa_intelligence_index is set):
.venv/bin/python scripts/score_models.py
.venv/bin/python scripts/score_models.py --slug kimi-k3        # detailed breakdown
.venv/bin/python scripts/score_models.py --task-type scientific  # re-rank by task
.venv/bin/python scripts/score_models.py --check-sources         # source population
.venv/bin/python scripts/score_models.py --json                 # machine-readable

# Refresh AA Intelligence Index per model (run monthly):
.venv/bin/python scripts/fetch_aa_scores.py                # show drift vs YAML
.venv/bin/python scripts/fetch_aa_scores.py --apply       # write back to YAML
.venv/bin/python scripts/fetch_aa_scores.py --slug kimi-k3  # one model

# Add a new model:
.venv/bin/python scripts/add_model.py \
    --slug anthropic/claude-sonnet-4.6 \
    --provider anthropic --tier 1 --cost-class paid \
    --cost-in 0.003 --cost-out 0.015 \
    --tags code_change,test,refactor,doc,debug,explain,scientific,plan
```

## score_models.py

Reads `data/model_benchmarks.yaml` and computes a composite quality
score for each model. This is the score the router uses as the
"published quality" axis (v0.12.0+).

### Commands

```bash
scripts/score_models.py                  # rank all models
scripts/score_models.py --slug kimi-k3   # detailed breakdown for one
scripts/score_models.py --check-sources  # source population report
scripts/score_models.py --json           # machine-readable output
scripts/score_models.py --task-type code_change  # re-rank by task type
scripts/fetch_aa_scores.py               # pull live AA Intelligence Index
scripts/fetch_aa_scores.py --apply       # write back to YAML
```

### Task-aware scoring (v0.13.0+)

The router uses Jev to classify each task (`code_change`, `test`,
`refactor`, `doc`, `config`) and re-weights the 4 AA categories:

| Category | Weight profile (task_type) | What it measures |
|---|---|---|
| **agents** (5 sources: AA-Briefcase, GDPval-AA, AutomationBench-AA, Terminal-Bench 4.0, AA-LCR) | heavy for code_change/refactor | agentic knowledge work, terminal/CLI, office productivity |
| **coding** (1 source: SWE-bench Verified) | heavy for code_change/refactor/test | code-fix evaluation |
| **general** (3 sources: AA-Omniscience, HLE, LMArena Elo) | heavy for doc | reasoning, knowledge, human preference |
| **scientific** (3 sources: SciCode, CritPt, GDP.pdf) | heavy for scientific reasoning | research-level physics, scientific code |

Default per-task-type weights:

```python
DEFAULT_TASK_WEIGHTS = {
    "balanced":   {"agents": 0.30, "coding": 0.20, "general": 0.30, "scientific": 0.20},
    "code_change": {"agents": 0.20, "coding": 0.50, "general": 0.20, "scientific": 0.10},
    "refactor":    {"agents": 0.20, "coding": 0.50, "general": 0.20, "scientific": 0.10},
    "test":        {"agents": 0.25, "coding": 0.40, "general": 0.25, "scientific": 0.10},
    "config":      {"agents": 0.30, "coding": 0.35, "general": 0.25, "scientific": 0.10},
    "doc":         {"agents": 0.15, "coding": 0.10, "general": 0.60, "scientific": 0.15},
    # v0.13.0+ extended task types
    "debug":       {"agents": 0.45, "coding": 0.30, "general": 0.20, "scientific": 0.05},
    "explain":     {"agents": 0.15, "coding": 0.25, "general": 0.50, "scientific": 0.10},
    "scientific":  {"agents": 0.10, "coding": 0.10, "general": 0.30, "scientific": 0.50},
    "plan":        {"agents": 0.40, "coding": 0.20, "general": 0.30, "scientific": 0.10},
}
```

Add a new task type by appending an entry to `DEFAULT_TASK_WEIGHTS`
in `scripts/score_models.py`. To override defaults via YAML instead,
add a `task_weights:` section to `data/model_benchmarks.yaml`:

```yaml
task_weights:
  scientific: {agents: 0.10, coding: 0.10, general: 0.20, scientific: 0.60}
  my_custom_task: {agents: 0.25, coding: 0.25, general: 0.25, scientific: 0.25}
```

### How scoring works

For each model, the script collects available scores from 12 public
gold-standard sources:

1. **AA Intelligence Index v4.3.2 components** (10 — Agents 30%,
   Coding 20%, General 30%, Scientific 20%):
   - Agents: AA-Briefcase Elo, GDPval-AA Elo, AutomationBench-AA,
     Terminal-Bench 4.0, AA-LCR v1.1
   - General: AA-Omniscience, HLE, (GPQA also historically)
   - Scientific: SciCode, CritPt, GDP.pdf
2. **Industry-standard additions** (2):
   - SWE-bench Verified (Coding — de facto code benchmark)
   - LMArena Elo (General — de facto human preference)

Composite = weighted average over **available** sources, then
shrunk toward 0.5 by `min(1, n_avail / n_sources)` (linear, with a
0.5× penalty if coverage < 40%). Models with sparse data get pulled
**strongly** toward neutral; well-measured models keep their raw
score. Each category also gets its own per-category composite so the
router can re-weight for task_type.

Why linear (not sqrt): sqrt was too lenient. A model with 35%
coverage got 59% confidence, letting it outrank a model with 70%
coverage. Linear shrinkage + 0.5× penalty below 40% ensures that
**well-measured models outrank sparsely-measured ones**.

### Adding a new model

Edit `data/model_benchmarks.yaml` and append a new entry under
`models:`. Use this template:

```yaml
new-model-slug:
  tier: 2  # 1=frontier, 2=mid, 3=budget
  # AA Intelligence Index v4.3.2 components (10):
  aa_briefcase_elo: <800-1700>          # Elo
  gdpval_aa_elo: <800-1700>             # Elo
  automation_bench_aa: <0-100>          # percentage
  terminal_bench_4: <0-100>             # percentage (TB 2.1 acceptable as proxy)
  scicode: <0-100>                      # percentage
  aa_lcr: <0-100>                       # percentage
  aa_omniscience: <0-100>               # percentage
  hle: <0-100>                          # percentage
  gdp_pdf: <0-100>                      # percentage
  crit_pt: <0-100>                      # percentage
  # Industry-standard additions:
  swe_bench_verified: <0-1>             # ratio
  lmarena_elo: <800-1700>               # Elo
  # Source attribution (so future edits can re-verify)
  swe_bench_verified_source: "<URL>"
  # ...
  last_updated: YYYY-MM-DD
  notes: |
    One-paragraph description.
```

Each field is optional — only fill in sources for which you have a
current public number. Sources with `None` are skipped during
scoring.

Then run `scripts/score_models.py --check-sources` to see the
updated source population. If a new source has ≥3 models, consider
adding it to `n_sources:` in the YAML.

### Adding a new source

1. **Add the field to `SOURCE_FIELDS`** in `scripts/score_models.py`.
   Decide on normalization:
   - **0-100 percentage** → add to the `if source_key in (...)` block
     in `get_score()` (it'll divide by 100).
   - **Elo** → add to the `normalize_elo()` set (it'll normalize
     from [ELO_LO=800, ELO_HI=1700] to [0, 1]).
   - **0-1 already** → no special handling needed.

2. **Add a weight** in `data/model_benchmarks.yaml` under `weights:`.
   Make sure total weights still sum to 1.0.

3. **Fill in data** for existing models (search leaderboards for
   current numbers + source URLs).

4. **Update `n_sources:`** if the new source has data for ≥3 models.

5. Run `scripts/score_models.py` and `pytest` to verify.

### Refreshing scores

`data/model_benchmarks.yaml` is hand-curated. Refresh when a public
leaderboard updates:

1. Web-search each model on leaderboards
2. Update the YAML with new numbers + `last_updated` date
3. Add a `*_source` note documenting where each number came from
4. Run `scripts/score_models.py --check-sources` to verify
5. Run `pytest` to verify tests still pass
6. Commit

## fetch_aa_scores.py (v0.13.0+)

Pulls the headline AA Intelligence Index from
`https://artificialanalysis.ai/models/<slug>` for every model in
`data/model_benchmarks.yaml`. Use this to:

- **Cross-check** our 12-source composite against AA's published
  Intelligence Index (same model, different methodology — should agree
  within ±5 points on the 0-100 scale).
- **Detect drift** — AA re-evaluates models after launch. Their
  headline number can shift by 10+ points, which the composite may
  miss if our per-component scores lag.
- **Bootstrap** new models — when adding a model, run the fetcher
  once to seed `aa_intelligence_index` then backfill the 12 components.

### Usage

```bash
scripts/fetch_aa_scores.py               # diff against YAML, no writes
scripts/fetch_aa_scores.py --slug kimi-k3   # one model only
scripts/fetch_aa_scores.py --json        # machine-readable
scripts/fetch_aa_scores.py --apply       # write back to YAML
```

### Slug mapping

AA uses bare model slugs (`kimi-k3`, `gpt-5-mini`), not provider-prefixed
slugs (`openai/gpt-5.4-mini`). The `AA_SLUG_OVERRIDES` dict at the
top of `scripts/fetch_aa_scores.py` maps our YAML slugs → AA's URL
slugs. **Add new entries there when you add new models.**

### What it does NOT do

- Does NOT fetch per-component scores (Terminal-Bench, AA-Briefcase
  Elo, etc.). AA exposes the composite as the headline number on the
  public page; the components live in interactive charts.
- Does NOT fetch Coding Index or Agentic Index. Those are different
  AA composites on different pages — handle separately if you need them.
- Does NOT add the score to the YAML unless `--apply` is passed.

### Cross-check (current data, 2026-09-26)

```
slug                             yaml_comp    aa_pub    delta  note
--------------------------------------------------------------------------------
kimi-k3                               60.2      43.6    -16.6  our composite is HIGHER than AA by 16.6
minlm-M3                              45.4      29.2    -16.2  our composite is HIGHER than AA by 16.2
minlm-M2.7                            56.8      22.8    -34.1  our composite is HIGHER than AA by 34.1
minlm-M2.7-highspeed                  56.8      22.8    -34.1  our composite is HIGHER than AA by 34.1
openai/gpt-5.4-mini                   49.6      16.8    -32.8  our composite is HIGHER than AA by 32.8
deepseek/deepseek-v4-flash            49.7      34.3    -15.3  our composite is HIGHER than AA by 15.3
```

The systematic bias (+15 to +34 points) is real: our composite
normalizes to [0.5, 1.0] (post-shrinkage), which maps to [50, 100]
when scaled to AA's 0-100 scale. AA's actual scores are 16-44. So
our `published_quality_score` of 0.50 ≈ AA score 16, while AA's
0.50 ≈ AA score 50. **The penalty threshold (0.5) does not map
cleanly to AA's published scale.** Open issue: rescale the
router's published_quality_score to AA's 0-100 scale or change
the threshold semantics.

### Adding a new model (end-to-end)

After cloning the repo, run once to install the validation hook:

```bash
python scripts/install_hooks.py   # idempotent
```

Then add models with:

```bash
.venv/bin/python scripts/add_model.py \
    --slug anthropic/claude-sonnet-4.6 \
    --provider anthropic --tier 1 --cost-class paid \
    --cost-in 0.003 --cost-out 0.015 \
    --tags code_change,test,refactor,doc,debug,explain,scientific,plan
```

Optional flags:
- `--no-fetch` — skip AA fetch (for models not on AA yet)
- `--no-config` — only update benchmarks YAML
- `--no-benchmarks` — only update config YAML
- `--config PATH` — point at a non-default config

Then refine per-component data in `data/model_benchmarks.yaml` for
task-aware ranking precision (1-2 of the 12 components is enough; the
router uses what's available).

### Before adding: check AA slug mapping

`scripts/add_model.py` and `scripts/fetch_aa_scores.py` both import
from `scripts/aa_slugs.py` (single source of truth). To add a new
mapping, edit that one file. If your slug isn't there:
1. Visit `https://artificialanalysis.ai/models/<slug>` in your browser
2. If 404, try variations: remove provider prefix, drop version numbers
3. Add the mapping to `scripts/aa_slugs.py` (both CLIs pick it up)

## Validating

Run before every commit and after editing either YAML:

```bash
.venv/bin/python scripts/validate.py
```

Three things are checked:

1. **ERROR** — every model in `config.yaml` is in `model_benchmarks.yaml`
   with a matching tier. Otherwise the router silently falls back to
   `published_quality_aa_score=None` for the missing model, which means
   no published_quality_penalty applies.
2. **ERROR** — tier consistency between the two YAMLs.
3. **WARNING** — `model_benchmarks.yaml` entries with no `aa_intelligence_index`
   and no per-component data (router has no quality signal for that
   model).
4. **WARNING** — `model_benchmarks.yaml` entries not in `config.yaml`
   (could be intentional archive entries; worth a glance).

Exit codes: `0`=pass, `1`=error, `2`=warning only.

## Cross-check against AA (v0.14.0)

`scripts/fetch_aa_scores.py` fetches AA's published Intelligence Index for
each model and writes it into the YAML as `aa_intelligence_index`. The
router uses this as the primary signal (over the 12-source composite).
This means the router's `published_quality_aa_score` is exactly what
AA publishes — no calibration drift.

**Run before committing benchmark updates**:
```bash
.venv/bin/python scripts/fetch_aa_scores.py --apply
```

This populates the `aa_intelligence_index` field per model. Re-run
monthly to keep the values current as AA updates its composite.

**Why two sources of truth?** The 12-source composite gives us
per-category breakdown (agents/coding/general/scientific) which enables
task-aware ranking. AA Intelligence Index is the gold-standard global
score (threshold 30 = mid-tier cut) but doesn't break down by category.
So we use both: AA for the threshold/penalty, composite for the
per-category ordering.

If you don't have `aa_intelligence_index` set on a model, the router
falls back to the 12-source composite (still useful, just less
calibrated).

## Adding a new task type

The 9 built-in task types are in `DEFAULT_TASK_WEIGHTS` in
`scripts/score_models.py`:

| Task type | agents | coding | general | scientific |
|---|---|---|---|---|
| `balanced` | 0.30 | 0.20 | 0.30 | 0.20 |
| `code_change` | 0.20 | 0.50 | 0.20 | 0.10 |
| `test` | 0.20 | 0.50 | 0.20 | 0.10 |
| `refactor` | 0.20 | 0.50 | 0.20 | 0.10 |
| `config` | 0.20 | 0.50 | 0.20 | 0.10 |
| `doc` | 0.20 | 0.10 | 0.50 | 0.20 |
| `debug` | 0.30 | 0.15 | 0.50 | 0.05 |
| `explain` | 0.05 | 0.25 | 0.60 | 0.10 |
| `scientific` | 0.05 | 0.15 | 0.20 | 0.60 |
| `plan` | 0.40 | 0.20 | 0.30 | 0.10 |

To add a new task type:
1. Add a row to `DEFAULT_TASK_WEIGHTS`
2. Add the label to `task_type_labels` in your config YAML
3. Tag your models (`capability_tags` in config) for the new type
4. Run `scripts/score_models.py --task-type your_new_type` to verify
