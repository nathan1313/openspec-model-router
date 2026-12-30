# openspec-model-router

**Per-task LLM model routing for OpenSpec-driven development — with the operator always in the loop.**

Routes each `tasks.md` entry to the right model from your catalog using TypeSafe Jev
classification and a deterministic multi-layer ranking engine, then *learns from outcomes*
across closed feedback loops. Decisions are idempotent and auditable, capability axes are
operator-curated, and the router **never auto-writes your config**.

```
v0.13.0  •  341 tests passing  •  9 MCP tools  •  5 CLI subcommands
```

## Why this exists

You have a catalog of models: some are subscription-backed (zero marginal cost at the point
of use, e.g. `kimi-k3`, `minlm-M3`) and some are paid per token (e.g. `gpt-5.4-mini`). You
have an OpenSpec change with dozens of tasks ranging from one-line config tweaks to complex
refactors. You want each task routed to the cheapest model that can reliably handle it —
without babysitting or blindly running a single frontier model on every line item.

Most routers classify once and forget. This router:

- Classifies **difficulty**, **task type**, and **required capability tier** per task via TypeSafe Jev
- Ranks candidates deterministically across capability tags, rerun history, symmetric tier filtering, capability-axis matching, published benchmark quality (task-type weighted), empirical Wilson lower bounds, and live 5-hour subscription quota utilization
- Optionally invokes **Jev pairwise comparison** across the top-3 candidates when Jev's confidence outweighs the heuristic
- Logs every decision to append-only JSONL with a UUIDv4 `decision_id` and replays by ID on retry (zero wasted Jev calls)
- Closes **five feedback loops** (bootstrap → report → audit → calibration → axis suggestions) while keeping the operator as the sole authority on `config.yaml`

## Architecture & feedback loops

```
operator config (capability_axes + model catalog)
        │
        ├── ① bootstrap-axes      one-shot public benchmarks → suggested axes
        │
        ▼
Jev classification call           difficulty + task_type + required_tier (+ pairwise)
        │
        ▼
rank_models (deterministic)       capability tags → rerun penalty → tier filter
   + axes match                   cosine-lite match against 8 canonical axes
   + published quality            task-weighted benchmark composite + AA Index
   + empirical penalty            time-decayed Wilson lower bound on prior outcomes
   + utilization gate             live 5h rolling quota checks for subscription models
   + pairwise override            weighted Jev top-3 pick when confident
        │
        ▼
route_task → JSONL decision       append-only, decision_id UUIDv4, atomic 0600 write
        │
        ▼
record_outcome                    success / failed / success-after-retry (idempotent)
        │
        ├── ② report              per-model cost + success aggregates
        ├── ③ explain             reconstruct any past decision (no Jev call)
        ├── ④ calibration         Jev confidence drift + time-decay + pairwise accuracy
        │
        ▼
⑤ suggest-axes                    ±0.05 / ±0.10 empirical deltas → operator reviews
        │
        ▼
   (loop closes — config.yaml is never auto-modified)
```

## Install

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/) (or `pip`).

```bash
# Clone and install locally as a CLI tool
git clone <repo-url> openspec-model-router
cd openspec-model-router
uv tool install .

# Or install into a local virtualenv for development
uv sync --extra dev
```

With `uv tool install .`, the `openspec-model-router` launcher is placed on your `PATH`
(typically `~/.local/bin/openspec-model-router`).

## Configure

```bash
mkdir -p ~/.config/openspec-model-router ~/.local/share/openspec-model-router/logs
cp examples/config.yaml ~/.config/openspec-model-router/config.yaml
chmod 600 ~/.config/openspec-model-router/config.yaml
```

See [examples/config.yaml](examples/config.yaml) for a full annotated catalog covering
subscription models, paid fallback models, tiers (`1=frontier`, `2=mid`, `3=budget`),
8 canonical `capability_axes`, and task-type labels.

Config path resolution (first match wins):

| Path | Override env var |
|---|---|
| Explicit `--config` flag | — |
| `$OPENSPEC_MODEL_ROUTER_CONFIG` | `OPENSPEC_MODEL_ROUTER_CONFIG` |
| `$XDG_CONFIG_HOME/openspec-model-router/config.yaml` | `XDG_CONFIG_HOME` |
| `~/.openspec-model-router/config.yaml` (legacy fallback) | — |

**Load-time safety rules:**
- Subscription models (`cost_class: subscription`) must use a direct provider (e.g.
  `minimax-oauth`, `kimi-coding`, `moonshot-kimi`) — never `openrouter`.
- Blocked providers/slugs declared in the route guard are rejected at startup rather than
  silently misrouted.
- `default_model` must reference an `enabled: true` model in `models`.

## Usage

```bash
# Start the MCP server over stdio
openspec-model-router serve

# Inspect how a past decision was scored (zero Jev calls, zero log writes)
openspec-model-router explain --change-id add-feature --decision-id <uuid>

# View cost, success rates, Jev calibration drift, and pairwise pick accuracy
openspec-model-router report --calibration --pairwise-calibration --weighted

# Suggest initial capability_axes from OpenRouter + HuggingFace leaderboards
openspec-model-router bootstrap-axes --all

# Suggest empirical axis updates from logged outcomes (prints YAML/JSON, never writes config)
openspec-model-router suggest-axes --all
```

### MCP tools (9)

| Tool | Description |
|---|---|
| `route_task` | Classify one task and route to the best model. Idempotent by `decision_id`. |
| `route_task_with_context` | Same as `route_task`, prepending project context to the Jev classification state. |
| `list_models` | Return the configured model catalog with provider, cost class, pricing, tags, and enabled status. |
| `record_outcome` | Record `success`, `failed`, or `success-after-retry` (plus optional actual token/cost telemetry) for a `decision_id`. |
| `replay_log` | Read recent JSONL entries for a `change_id`, or look up a single entry by `decision_id`. |
| `report` | Per-model cost and success aggregates for one change or across all changes. |
| `explain_routing` | Reconstruct the full candidate score breakdown of any past decision without calling Jev. |
| `bootstrap_axes` | One-shot `capability_axes` suggestions from public benchmarks (OpenRouter + HuggingFace). |
| `suggest_axis_updates` | Empirical axis delta suggestions from logged outcomes — never auto-writes config. |

### CLI subcommands (5)

```bash
openspec-model-router serve                                 # start MCP server (stdio)
openspec-model-router report [flags]                        # cost + success + calibration report
openspec-model-router explain --change-id X --decision-id Y # audit one past decision
openspec-model-router bootstrap-axes --all                  # public benchmark → axes suggestions
openspec-model-router suggest-axes --all                    # empirical outcome → axis deltas
```

Useful `report` flags:

| Flag | Purpose |
|---|---|
| `--calibration` | Jev confidence drift per `task_type` × confidence bucket |
| `--weighted` | Apply exponential time-decay (default half-life: 30 days) to calibration |
| `--half-life-days N` | Override time-decay half-life |
| `--pairwise-calibration` | Per-slug success rate of Jev's pairwise picks |
| `--json` | Machine-readable JSON output |

## Subscription mode & utilization gating

Both `route_task` and `route_task_with_context` accept `subscription_only: bool = False`.
When `True`, the router guarantees the returned model has `cost_class == "subscription"`
— never falling back to a paid model, even via Jev pairwise override or Jev-error fallback
(raising `NoSubscriptionModelError` or `SubscriptionExhaustedError` instead).

For subscription providers that expose rolling 5-hour quota endpoints (Kimi and MiniMax),
`utilization.py` caches live quota snapshots (`UtilizationCache`) and gates candidates
that reach or exceed the configured utilization threshold (default 98%), with configurable
fail-open / fail-closed behavior and blocked-snapshot telemetry recorded on the winning
decision for auditability.

## Benchmark scoring & validation utilities

See [scripts/README.md](scripts/README.md) for the operator scripts that maintain
[data/model_benchmarks.yaml](data/model_benchmarks.yaml):

- `scripts/score_models.py` — computes task-aware composite scores across 12 public
  benchmarks (Artificial Analysis Intelligence Index v4.3.2 components, SWE-bench Verified,
  LMArena Elo) with linear coverage shrinkage
- `scripts/fetch_aa_scores.py` — cross-checks or refreshes headline Artificial Analysis
  Intelligence Index scores
- `scripts/add_model.py` — end-to-end helper to add a model to benchmarks + config
- `scripts/validate.py` — validates both YAMLs against `data/*.schema.json` and checks
  cross-file tier/slug consistency

## Logs

Decisions are stored in `$XDG_DATA_HOME/openspec-model-router/logs/<change-id>.jsonl`
(fallback: `~/.openspec-model-router/logs/<change-id>.jsonl`) — append-only, one JSON
object per line, written atomically via temp file + rename with `0600` file permissions
and `0700` directory permissions.

## Environment variables

| Variable | Required | Purpose |
|---|---|---|
| `TYPESAFE_API_KEY` | yes | Bearer token for TypeSafe Jev (`https://api.typesafe.ai`) |
| `OPENSPEC_MODEL_ROUTER_CONFIG` | no | Override path to `config.yaml` |
| `OPENSPEC_MODEL_ROUTER_LOG_DIR` | no | Override path to JSONL log directory |
| `KIMI_API_KEY` | no | Optional bearer token for live Kimi 5h utilization checks |
| `MINIMAX_API_KEY` | no | Optional bearer token for live MiniMax 5h utilization checks |

## MCP host registration

Add the server to any MCP-compatible host (Claude Code, Codex, etc.):

```json
{
  "mcpServers": {
    "openspec-model-router": {
      "command": "openspec-model-router",
      "args": ["serve"],
      "env": {
        "TYPESAFE_API_KEY": "${TYPESAFE_API_KEY}"
      }
    }
  }
}
```

## Development & testing

```bash
uv sync --extra dev
PYTHONPATH=src uv run pytest -q
```

Canonical OpenSpec specifications live in `openspec/specs/model-routing/spec.md` and
`openspec/specs/observability/spec.md`.

## License

MIT — see [LICENSE](LICENSE).
