# model-routing Specification

## Purpose
The `openspec-model-router` MCP server classifies each `tasks.md` entry via TypeSafe Jev and returns a recommended model from the operator's config-defined catalog. Recommendations are deterministic, log every decision, and prefer subscription models when the Jev confidence margin is close.

## Requirements

### Requirement: MCP server exposes task routing tools

The server MUST expose three MCP tools that any MCP-capable agent can call during OpenSpec apply.

#### Scenario: route_task returns a model recommendation

- **WHEN** the calling agent invokes `route_task` with `{change_id, task_id, task_title, task_description, project_context?}` and no prior `decision_id`
- **THEN** the server MUST generate a server-side `decision_id` (UUIDv4), MUST classify the task via one Jev call returning `(difficulty_score, task_type_choice)`, MUST apply the deterministic policy to rank candidates from the configured catalog, MUST prefer subscription models when the Jev top-vs-runner-up margin is below `subscription_margin_threshold` from config, MUST return `{decision_id, model, provider, reasoning, jev_difficulty, jev_task_type, jev_confidence, alternatives[], cost_class}`, and MUST append one entry to `~/.openspec-model-router/logs/<change_id>.jsonl` with the full decision trail (including `decision_id` and `client_supplied_id: null`) before returning.

#### Scenario: route_task is idempotent on decision_id replay

- **WHEN** the calling agent invokes `route_task` with a `decision_id` that already exists in the log file for that `(change_id, task_id)` pair
- **THEN** the server MUST return the exact stored response (same `model`, same `alternatives[]`, same `cost_class`, same `jev_*` fields), MUST NOT make a new Jev call, and MUST NOT append a new JSONL line. Replays MUST be safe under network retries, client re-submission, and MCP layer duplicate delivery.

#### Scenario: route_task falls back to default_model on Jev failure

- **WHEN** the Jev call fails after retries (401, 422, 429-exhausted, or 5xx-exhausted)
- **THEN** the server MUST generate a `decision_id`, MUST return `{decision_id, model: <config.default_model>, reasoning: "jev_unavailable", confidence: 0, cost_class: <default_model.cost_class>}` and MUST append a log entry with the `decision_id` and `error` field populated — never silently invent a verdict. The fallback response is itself subject to the same replay-idempotency rule above.

#### Scenario: route_task_with_context accepts additional signal

- **WHEN** the calling agent invokes `route_task_with_context` with the same shape plus a `context` field containing prior decisions, related file paths, or project notes
- **THEN** the server MUST prepend the supplied context to the Jev state field before classification and MUST treat the result identically to `route_task` from the routing-policy, log-entry, and replay-idempotency standpoints.

#### Scenario: list_models returns the configured catalog

- **WHEN** the calling agent invokes `list_models` with no arguments
- **THEN** the server MUST return the array of models from `~/.openspec-model-router/config.yaml`, each annotated with `provider`, `slug`, `cost_class` (`subscription` | `paid`), `cost_per_1k_input_usd`, `cost_per_1k_output_usd`, `capability_tags[]`, and `enabled` (boolean from config).

#### Scenario: replay_log reads recent routing decisions

- **WHEN** the calling agent invokes `replay_log` with `{change_id, since_ts?, limit?, decision_id?}`
- **THEN** the server MUST return the JSONL entry matching `decision_id` exactly when supplied, OR up to `limit` (default 100) most recent entries with `ts >= since_ts`, ordered newest-first. When `change_id` has no log file the server MUST return an empty array, not an error.

#### Scenario: mcp SDK version is pinned and verified at startup

- **WHEN** the server starts
- **THEN** the server MUST verify that the installed `mcp` package's `__version__` is within the pinned range declared in `pyproject.toml` (current pin: `>=2.2,<3`), MUST log the resolved version on startup, and MUST exit non-zero with a clear error naming the expected and actual versions when the pin is violated — never silently run against an incompatible SDK.

### Requirement: Config file declares the model catalog

The server MUST read its catalog and policy parameters from the
resolved config path at startup. The config MUST be valid YAML and
MUST define `models`, `default_model`, `task_type_labels`,
`difficulty_levels`, `tier_levels`, `subscription_margin_threshold`,
`jev_model`, and (v0.4.0+) `min_empirical_sample`,
`min_acceptable_quality`.

#### Scenario: missing config file produces a clear error

- **WHEN** the server starts and the resolved config path does not exist
- **THEN** the server MUST log an error naming the missing path and the expected schema, and MUST exit non-zero with no MCP tools registered — never silently use an empty catalog.

#### Scenario: config with no enabled models produces a clear error

- **WHEN** the server starts and the config has zero models with `enabled: true`
- **THEN** the server MUST log an error explaining that at least one enabled model is required and MUST exit non-zero.

#### Scenario: default_model must reference an enabled model

- **WHEN** the config has `default_model: <slug>` and `<slug>` is not in `models` or has `enabled: false`
- **THEN** the server MUST log an error naming the bad reference and MUST exit non-zero at startup — never silently fall back to the first enabled model.

#### Scenario: subscription model with provider=openrouter is rejected

- **WHEN** the config contains any model where `cost_class: subscription` and `provider: openrouter`
- **THEN** the server MUST log an error naming the offending `slug` and explaining that subscription models must use their direct provider (`minimax-oauth`, `moonshot-kimi`, `kimi-coding`, or equivalent), and MUST exit non-zero — never silently accept the misconfiguration.

#### Scenario: Claude-family provider or slug is rejected

- **WHEN** the config contains any model where `provider` is `claude` or `anthropic`, OR where `slug` starts with `claude-` or `anthropic/` (case-insensitive)
- **THEN** the server MUST log an error naming the offending entry and explaining the hard block, and MUST exit non-zero.

#### Scenario: config edits require server restart to take effect

- **GIVEN** the server is running and has loaded the config from disk
- **WHEN** the operator edits the config file on disk while the server is running
- **THEN** the running server MUST continue using the originally loaded config for all subsequent routing decisions (no live reload in v1). The startup log line MUST include the resolved config path and the loaded timestamp.

#### Scenario: catalog with explicit tier fields

**GIVEN** a config.yaml with three models — `alpha` (frontier, paid, $0.05/1k), `beta` (mid, paid, $0.001/1k), `gamma` (budget, paid, $0.0001/1k) — all with `capability_tags: ["code_change"]`
**WHEN** the operator loads the config
**THEN** `alpha.tier == 1`, `beta.tier == 2`, `gamma.tier == 3`
**AND** the config loader does not raise

#### Scenario: config without tier field uses default mid

**GIVEN** a config.yaml with a model that omits the `tier` field
**WHEN** the config is loaded
**THEN** the model's `tier` defaults to `2` (mid)

#### Scenario: invalid tier rejected at config load

**GIVEN** a config.yaml with a model that has `tier: 0` OR `tier: 4` OR `tier: "two"`
**WHEN** the config is loaded
**THEN** the loader raises `ConfigError` mentioning the invalid tier

#### Scenario: catalog with explicit capability_axes

**GIVEN** a config.yaml with two models — `alpha` (frontier, `capability_axes: {code_generation: 0.9, long_context: 0.6}`) and `beta` (mid, `capability_axes: {code_generation: 0.7, long_context: 0.4}`)
**WHEN** the operator loads the config
**THEN** both models' axes are loaded as declared

#### Scenario: capability_axes defaults to empty dict

**GIVEN** a model that omits the `capability_axes` field
**WHEN** the config is loaded
**THEN** the model's `capability_axes` defaults to `{}`

#### Scenario: invalid axis key rejected at config load

**GIVEN** a model with `capability_axes: {typo_field: 0.5}` (key not in CANONICAL_AXES)
**WHEN** the config is loaded
**THEN** the loader raises `ConfigError` mentioning the invalid key

#### Scenario: axis value out of range rejected at config load

**GIVEN** a model with `capability_axes: {code_generation: 1.5}` (value > 1.0)
**WHEN** the config is loaded
**THEN** the loader raises `ConfigError` mentioning the out-of-range value

#### Scenario: axis_match_threshold rejected if out of range

**GIVEN** `axis_match_threshold: -0.1` OR `axis_match_threshold: 1.5`
**WHEN** the config is loaded
**THEN** the loader raises `ConfigError` mentioning the threshold

#### Scenario: min_empirical_sample rejected if not positive

**GIVEN** `min_empirical_sample: 0` OR `min_empirical_sample: -5` OR
`min_empirical_sample: "thirty"` (non-integer)
**WHEN** the config is loaded
**THEN** the loader raises `ConfigError` mentioning the invalid
`min_empirical_sample` value

#### Scenario: min_acceptable_quality rejected if out of range

**GIVEN** `min_acceptable_quality: -0.1` OR `min_acceptable_quality: 1.5`
**WHEN** the config is loaded
**THEN** the loader raises `ConfigError` mentioning the invalid
`min_acceptable_quality` value

#### Scenario: empirical config keys default when omitted

**GIVEN** a config.yaml without `min_empirical_sample` and
`min_acceptable_quality`
**WHEN** the config is loaded
**THEN** `Config.min_empirical_sample == 30` and
`Config.min_acceptable_quality == 0.6`

### Requirement: Deterministic policy maps (difficulty, task_type) to ranked models

The server MUST apply a deterministic policy in pure Python (no LLM
call) that maps the Jev-returned
`(difficulty_score, task_type_choice, required_tier, capability_axes_weight)`
tuple to a ranked list of candidate models.

#### Scenario: ranking rules

- **WHEN** policy evaluates `(difficulty_score, task_type_choice, required_tier)` against the catalog
- **THEN** the policy MUST assign each enabled model a base rank from `capability_tags` matching the task type (models without a matching tag rank lowest), MUST apply the rerun penalty from prior `outcome: success-after-retry` log entries within the same change (default +1 rank per occurrence), MUST apply the tier filter (models with `model.tier > required_tier` receive an additional +1 rank so they cannot win), MUST apply the subscription-preference boost when Jev margin is below the threshold, MUST apply the axes match penalty (below-threshold models get +1 rank as soft demotion), and (v0.4.0+) MUST apply the empirical penalty (models whose `(required_tier, task_type)` cell has a Wilson lower bound below `min_acceptable_quality` AND at least `min_empirical_sample` entries receive +1 rank).

#### Scenario: empirical penalty pipeline

**GIVEN** the policy receives `(required_tier, task_type, empirical_state)`
**AND** `empirical_state` includes a cell for `(model_A, tier=2, code_change)`
with 30 successes, 10 failures
**AND** Wilson lower bound for that cell is 0.62 (above the 0.6 floor)
**WHEN** `rank_models` runs against model_A
**THEN** `model_A.empirical_penalty == 0` (no penalty)

**AND** if the same cell had 20 successes, 20 failures (Wilson
lower bound = 0.43):
**THEN** `model_A.empirical_penalty == 1` (penalty applied)

**AND** if the cell had only 5 successes, 0 failures (N=5, below
`min_empirical_sample=30`):
**THEN** `model_A.empirical_penalty == 0` (insufficient data)

#### Scenario: ties broken by subscription then cost

- **GIVEN** two models have identical base rank after all adjustments
- **WHEN** the policy selects between them
- **THEN** the subscription model MUST rank above the paid model; if both are subscription or both are paid, the lower `cost_per_1k_input_usd` MUST win.

#### Scenario: budget model filtered out when task needs frontier

**GIVEN** `alpha` (tier=1), `beta` (tier=2), `gamma` (tier=3)
**AND** `required_tier: 1` (frontier)
**WHEN** `rank_models` runs
**THEN** `gamma` (tier=3, below required) is NOT the top
**AND** `gamma` appears in the audit trail with `tier_mismatch: True`

#### Scenario: above-tier models still tiebreak on cost

**GIVEN** the same catalog as the previous scenario
**AND** `required_tier: 2` (mid)
**WHEN** `rank_models` runs
**THEN** `alpha` and `beta` are both eligible (tier <= 2)
**AND** the tiebreak picks `beta` ($0.001 < $0.05) over `alpha`
**AND** `gamma` (tier=3) is filtered out

#### Scenario: axes match score is computed per model

**GIVEN** two models with `capability_axes: {code_generation: 0.9, long_context: 0.5}` and `{code_generation: 0.4, long_context: 0.9}`
**AND** `axes_weight = {"code_generation": 1.0, "long_context": 0.0}`
**WHEN** `rank_models` runs
**THEN** the first model's axes_match_score is 0.9, the second's is 0.4

#### Scenario: axes penalty is soft, not a filter

**GIVEN** a model whose axes_match_score is below the threshold
**WHEN** `rank_models` runs
**THEN** the model is demoted by +1 rank, NOT excluded

#### Scenario: empty capability_axes opts out of axes matching

**GIVEN** a model with `capability_axes: {}`
**WHEN** `rank_models` runs
**THEN** the model's axes_match_score is treated as perfect (1.0)

#### Scenario: RankedModel audit trail includes empirical fields

**GIVEN** `rank_models` is called with an `empirical_state`
**WHEN** each `RankedModel` is constructed
**THEN** the dataclass MUST carry `empirical_penalty: int`,
`empirical_sample_size: int`, and `empirical_wilson_lower: float`
for the audit trail

#### Scenario: rank_models without empirical_state preserves v0.3.0 behavior

**GIVEN** the caller does NOT pass `empirical_state` (default None)
**WHEN** `rank_models` runs
**THEN** no empirical penalty is applied and `empirical_penalty=0`
for every model — the audit trail fields reflect "no empirical data"
(`empirical_sample_size=0`)

### Requirement: Subscription preference is a soft tiebreaker, never a hard rule

The server MUST NOT refuse to recommend a paid model when a subscription model is also a candidate; the subscription model only wins when rank or post-penalty rank is equal.

#### Scenario: paid model wins when its rank exceeds subscription

- **GIVEN** the top-ranked candidate is paid and the highest-ranked subscription candidate is one rank lower
- **WHEN** the policy selects the top candidate
- **THEN** the paid model MUST be returned as `model`, and the subscription model MUST be returned as the first entry in `alternatives[]`, regardless of `subscription_margin_threshold`.

### Requirement: Failure paths are explicit and non-silent

The server MUST handle non-Jev failure modes with the same conservative-on-failure posture as Jev errors: never invent a verdict, never silently drop a call, always log the failure with enough context to debug.

#### Scenario: invalid task_id shape returns a clear error

- **WHEN** the calling agent invokes `route_task` with a `task_id` that is missing, empty, or not a non-empty string (e.g. `null`, `""`, `123`)
- **THEN** the server MUST return an error response with `error: "invalid_task_id"` and a message naming the bad value, MUST NOT call Jev, and MUST NOT append a JSONL entry. Same behavior for `change_id`, `task_title`, and `task_description`.

#### Scenario: Jev returns unknown task_type_choice falls back to default_model

- **GIVEN** the configured `task_type_labels` set is `{code_change, test, doc, refactor, config}`
- **WHEN** the Jev call returns a `task_type_choice` outside that set (Jev misclassification or operator config drift)
- **THEN** the server MUST log a warning naming the unexpected label, MUST apply the policy using `task_type_choice = "code_change"` as the conservative fallback (most common task type, matches the highest-ranked models), and MUST include a `jev_task_type_warning: "<unexpected_label>"` field in both the response and the log entry — never silently accept the misclassification as authoritative.

#### Scenario: log-write failure surfaces to the caller

- **WHEN** the server attempts to append a JSONL line and the write fails (disk full, permission denied, parent dir creation failed)
- **THEN** the server MUST return the routing decision to the caller (so the call doesn't hang), MUST log the write failure to stderr with the full error, and MUST include an `outcome: "log_write_failed"` field in the response so the caller knows the decision isn't durable. The server MUST NOT retry the write indefinitely — one attempt, surface the error, move on.

#### Scenario: record_outcome for unrouted decision_id returns a clear error

- **WHEN** the calling agent invokes `record_outcome` with a `decision_id` that does not exist in the log
- **THEN** the server MUST return an error response with `error: "unknown_decision_id"` naming the bad id, MUST NOT create a new log entry, and MUST NOT modify any existing entry. (This complements the B4 fix — `record_outcome` is keyed by `decision_id` precisely so this case is well-defined.)

### Requirement: Per-task required_tier classification via Jev

The router MUST classify each task's required capability tier via Jev
in addition to the existing difficulty and task_type classifications,
and MUST record the result in the JSONL log.

#### Scenario: third Jev question sent on every route_task call

**GIVEN** any successful Jev API call from the router
**WHEN** the request body is built
**THEN** it contains a third question keyed `required_tier`
**AND** the question is a score with `tier_levels` as the legend
(default `["budget", "mid", "frontier"]`)
**AND** the question prompt names the level semantics so Jev picks
consistently across calls

#### Scenario: Jev score maps to required_tier

**GIVEN** `catalog.tier_levels == ["budget", "mid", "frontier"]`
**WHEN** Jev returns `score: 2` for `required_tier`
**THEN** the router records `required_tier: 1` (frontier)
**WHEN** Jev returns `score: 1`
**THEN** `required_tier: 2` (mid)
**WHEN** Jev returns `score: 0`
**THEN** `required_tier: 3` (budget)

#### Scenario: Jev failure falls back to mid

**GIVEN** Jev returns an error after retries
**WHEN** the router logs the conservative decision
**THEN** `required_tier` defaults to `2` (mid)
**AND** the log entry records `jev_required_tier: "unknown"`

#### Scenario: jev_required_tier recorded in JSONL

**GIVEN** any successful route_task call
**WHEN** the JSONL entry is written
**THEN** it includes `jev_required_tier` as an integer 1-3
**AND** the field is absent on entries written before this change
(backward-compatible additive schema)

### Requirement: Adaptive Jev question count per required_tier

The router MUST send more Jev questions for higher-capability tasks
(because cheap models can't use fine-grained capability data, but
frontier models benefit from it) and MUST record all answers in the
JSONL log.

#### Scenario: budget task sends 2 questions

**GIVEN** `required_tier: 3` (budget)
**WHEN** the router builds the Jev request
**THEN** the request body contains exactly the original 2 questions
(`task_type` and `required_tier`)
**AND** no `domain_axes`, `axis_weight`, or per-axis questions are sent

#### Scenario: mid task sends 4 questions

**GIVEN** `required_tier: 2` (mid)
**WHEN** the router builds the Jev request
**THEN** the request body contains `task_type`, `required_tier`,
`domain_axes` (choice with 5 options), and `axis_weight` (score with
3 levels: minor / moderate / dominant)
**AND** no per-axis or `weight_score` questions are sent

#### Scenario: frontier task sends 7 questions

**GIVEN** `required_tier: 1` (frontier)
**WHEN** the router builds the Jev request
**THEN** the request body contains all 4 mid-tier questions PLUS
`code_generation_score`, `reasoning_score`, `long_context_score`,
`tool_use_score`, and `weight_score`
**AND** the per-axis scores and `weight_score` are recorded in the
JSONL entry as `jev_axes_scores` and `jev_weight_score`

#### Scenario: Jev failure defaults to no axes questions

**GIVEN** Jev returns an error after retries
**WHEN** the router falls back to `default_model`
**THEN** `axes_weight` is `None` (no axes questions attempted)
**AND** the log entry records `jev_axes_scores: {}` and
`jev_weight_score: "unknown"`

### Requirement: Empirical feedback learns from prior outcomes

The router MUST close the feedback loop: after a non-trivial number
of routing decisions with recorded outcomes, the policy re-weights
models whose `(required_tier, task_type)` cell performance is
demonstrably below the operator-configured quality floor using Wilson
lower-bound confidence.

#### Scenario: empirical cell grouping

**GIVEN** a JSONL log with N entries, each carrying
`model`, `jev_required_tier`, `jev_task_type`, and `outcome`
**WHEN** `load_empirical_state(change_id)` walks the log
**THEN** it MUST group entries by the triple
`(slug, required_tier, task_type)` and compute per-cell counts:
successes (weight 1.0), partials (success-after-retry, weight 0.5),
failures (weight 1.0)

#### Scenario: pre-v0.2.0 entries skipped with counter

**GIVEN** legacy entries without `jev_required_tier`
**WHEN** `load_empirical_state` walks the log
**THEN** those entries MUST be skipped (not counted in any cell)
**AND** `EmpiricalState.skipped_no_required_tier` MUST be a positive
integer reflecting the count of skipped legacy entries

#### Scenario: insufficient data does not apply penalty

**GIVEN** a cell with 5 successes and 0 failures (N=5)
**WHEN** `EmpiricalState.penalty_for(slug, required_tier, task_type)`
is called
**THEN** the returned penalty MUST be 0 (insufficient data)
**AND** `n` MUST be 5 and `wilson_lower` MUST be the Wilson bound
(0.36 at z=1.65)

#### Scenario: model below Wilson floor is penalized

**GIVEN** a cell with 5 successes and 12 failures (N=17, Wilson
lower bound = 0.10, below the 0.6 floor)
**WHEN** `EmpiricalState.penalty_for(slug, required_tier, task_type)`
is called against `min_acceptable_quality=0.6`
**THEN** the returned penalty MUST be 1

#### Scenario: model above Wilson floor passes

**GIVEN** a cell with 28 successes and 2 failures (N=30, Wilson
lower bound = 0.84, above the 0.6 floor)
**WHEN** `EmpiricalState.penalty_for(slug, required_tier, task_type)`
is called
**THEN** the returned penalty MUST be 0

#### Scenario: empirical penalty is additive

**GIVEN** a model with tier_mismatch=True AND axes_mismatch=True
AND empirical_penalty=1
**WHEN** `rank_models` runs
**THEN** `final_rank = base + 0 (rerun) + 1 (tier) + 1 (axes) + 1 (empirical) = base + 3`
**AND** the model can still win if no other eligible candidate exists

### Requirement: Audit tool surfaces empirical feedback

The `explain_routing` MCP tool (and CLI `explain`) MUST include the
empirical state in the breakdown it returns, so operators can see
exactly why (or why not) the empirical penalty fired.

#### Scenario: audit breakdown includes empirical fields

**GIVEN** a v0.4.0+ decision being audited
**WHEN** `explain_routing` returns
**THEN** every `ScoreBreakdown` carries `empirical_penalty`,
`empirical_sample_size`, `empirical_wilson_lower` as integer + int +
float fields

#### Scenario: audit JSON includes empirical fields

**GIVEN** a decision being audited via `--json`
**WHEN** the JSON output is parsed
**THEN** each candidate breakdown has the three empirical fields
populated from the empirical state at audit time

#### Scenario: audit notes warn of skipped legacy entries

**GIVEN** a log file with 100 entries, 5 of which predated v0.2.0
(so lack `jev_required_tier`)
**WHEN** the audit tool runs against any decision in that change
**THEN** the response notes include a string like "5 legacy entries
skipped: missing jev_required_tier"

### Requirement: Bootstrap command suggests capability axes from public benchmarks

The router MUST ship with a subcommand `openspec-model-router bootstrap-axes`
and an MCP tool `bootstrap_axes` that fetches public benchmark data and
maps it into `CANONICAL_AXES`. The output is a suggestion the operator
must review before applying — the bootstrap MUST NEVER write to `config.yaml`
or to the live catalog automatically.

**Map source:** HuggingFace Open LLM Leaderboard v2 dataset
(`https://huggingface.co/datasets/open-llm-leaderboard/results`) and
OpenRouter `/api/v1/models` (`https://openrouter.ai/api/v1/models`).

#### Scenario: OpenRouter description yields axes

**WHEN** the catalog contains `anthropic/claude-sonnet-4.5`
**AND** OpenRouter's `/api/v1/models` describes it with the tokens
"swe-bench" and "mmlu"
**THEN** the bootstrap output includes `code_generation: 0.7` and
`factual_knowledge: 0.7`
**AND** does NOT include other axes that no source mentioned
(specifically `math`, `long_context`).

#### Scenario: HuggingFace leaderboard yields axes

**WHEN** the catalog contains `meta-llama/Meta-Llama-3-70B`
**AND** the HF Open LLM Leaderboard JSON contains
`results.leaderboard_bbh.acc_norm,none = 0.82`
**THEN** the bootstrap output includes `reasoning: 0.82`.

#### Scenario: context_length infers `long_context`

**WHEN** OpenRouter reports `context_length = 200000`
**THEN** bootstrap emits `long_context: 0.9`.

#### Scenario: slug not in either source still completes

**WHEN** the slug is not in OpenRouter and not in HF
**THEN** bootstrap emits all 8 axes at 0.5
**AND** the suggestion's `notes` contains `"no public signal for slug"`.

### Requirement: Empirical outcomes time-decay based on Config.decay_half_life_days

The empirical state loader MUST weight each outcome by an exponential
decay factor `0.5 ^ (age_days / decay_half_life_days)`, where `age_days`
is the number of days between the outcome's JSONL `ts` field and a
`reference_time` chosen as the most recent entry's timestamp (or
`now()` if the log is empty). When `Config.decay_half_life_days` is
`None`, all weights are `1.0` and the loader MUST behave identically
to v0.4.0. The cell's effective sample size for `min_empirical_sample`
comparison is the sum of decayed weights, not the raw entry count.

#### Scenario: backwards-compatible default (decay disabled)

**WHEN** `Config.decay_half_life_days` is `None`
**THEN** every outcome's decay weight is `1.0`
**AND** the Wilson lower bound for each cell is identical to its
  v0.4.0 value (no behavioral change for operators who don't opt in).

#### Scenario: fresh entries get full weight

**WHEN** `decay_half_life_days = 30`
**AND** an outcome's `ts` matches `reference_time` (age 0 days)
**THEN** the outcome's weight is `1.0`
**AND** the cell's Wilson lower bound is unchanged from
  `min_acceptable_quality` comparisons.

#### Scenario: 60-day-old entries weigh 0.25

**WHEN** `decay_half_life_days = 30`
**AND** an outcome's `ts` is 60 days before `reference_time`
**THEN** the outcome's weight is `0.25`
**AND** the cell's `weighted_count` grows by `0.25` (not `1.0`)
**AND** the cell's Wilson lower bound reflects the smaller effective
  sample size.

#### Scenario: insufficient weighted count suppresses penalty

**WHEN** `decay_half_life_days = 30`
**AND** a cell has 100 raw entries, all 90+ days old
**AND** `min_empirical_sample = 30`
**THEN** the cell's `weighted_count` is below `min_empirical_sample`
**AND** `empirical_state.penalty_for()` returns `(0, weighted_count, 0.0)`
**AND** the policy applies NO empirical penalty on this cell.

### Requirement: route_task invokes Jev pairwise comparison for top-3 candidates

When `route_task` is called AND at least 3 enabled models exist in the
catalog, the Jev call MUST include a 4th question of type `choice`
that asks Jev to pick the best of the top-3 candidates. The router
MUST re-rank the top-3 based on `Config.pairwise_weight *
jev_probability` added to the base rank score, and if Jev's pick
wins, MUST swap `ranked.top` with that candidate.

#### Scenario: pairwise reorders top-3

**WHEN** Jev's `probabilities` for top-3 are `{A: 0.7, B: 0.2, C: 0.1}`
**AND** `Config.pairwise_weight=0.5`
**THEN** A's final score gets +0.35 bonus
**AND** if A was ranked 2nd, A becomes the routing decision.

#### Scenario: pairwise absent falls back to heuristic

**WHEN** Jev returns no `pairwise_winner` answer (network failure,
422, or any JevError)
**THEN** the router MUST fall back to the existing heuristic ranking
**AND** the log entry MUST have `pairwise_invoked: false`.

#### Scenario: pairwise weight 0 disables the feature

**WHEN** `Config.pairwise_weight=0.0`
**THEN** the router MUST compute the bonus as 0.0 for all candidates
**AND** the final ranking MUST be byte-identical to v0.7.1.

#### Scenario: pairwise unknown slug ignored

**WHEN** Jev returns a probability for a slug not in the top-3
**THEN** the router MUST ignore that probability
**AND** must still use the remaining valid top-3 probabilities.

### Requirement: suggest-axes surfaces per-cell axis deltas from outcomes

When the operator runs `openspec-model-router suggest-axes` (with
either `--slug X` or `--all`), the router MUST walk the JSONL log,
group entries by `(model_slug, jev_task_type)`, compute the observed
success rate per cell, and emit a list of axis delta suggestions:

For each cell with `n >= MIN_EMPIRICAL_SAMPLE_AXES` (default 30):
- If `success_rate >= 0.85`: bump all axes by `+0.05` (cap at 1.0)
- If `success_rate <= 0.5`: bump all axes by `-0.10` (floor at 0.0)
- Else: no suggestion (uncertain signal in [0.5, 0.85))

The router MUST output the suggestions in YAML (default) or JSON
(`--format json`) and MUST NEVER auto-write to the operator's config.
Operators review and paste.

#### Scenario: high success rate bumps axes up

**WHEN** `minlm-M3` has 45 successful routes on `code_change` (rate 0.89)
**AND** `Config.capability_axes` for `minlm-M3` is `{code_generation: 0.7, reasoning: 0.6}`
**THEN** the suggestion emits `{code_generation: 0.75, reasoning: 0.65}`
**AND** `delta: +0.05` with rationale.

#### Scenario: low success rate bumps axes down

**WHEN** `kimi-k3` has 33 successful routes on `test` (rate 0.42)
**AND** `Config.capability_axes` for `kimi-k3` is `{test_writing: 0.6, factual_knowledge: 0.5}`
**THEN** the suggestion emits `{test_writing: 0.50, factual_knowledge: 0.40}`
**AND** `delta: -0.10` with rationale.

#### Scenario: middle success rate emits no suggestion

**WHEN** a model has success_rate 0.70 with n=40 on a task type
**THEN** the suggestion list does NOT include that cell
(because the signal is ambiguous — could be axes; could be task mix).

#### Scenario: low-n cell emits no suggestion

**WHEN** a model has only 5 outcomes for a task type
**THEN** the suggestion list does NOT include that cell
(below MIN_EMPIRICAL_SAMPLE_AXES threshold).

### Requirement: route_task supports subscription_only flag

The `route_task` and `route_task_with_context` MCP tools MUST accept an optional
`subscription_only: bool = False` parameter. When `True`, the router MUST guarantee
the returned model is from the operator's subscription-only set (cost_class =
"subscription") — never a paid model, regardless of Jev's pairwise override or the
heuristic tiebreaker. When the flag is `False` (default), the router MUST produce
byte-identical v0.9.0 behavior.

#### Scenario: subscription_only=False preserves v0.9.0 routing

**WHEN** the operator calls `route_task(..., subscription_only=False)` (or omits the flag)
**THEN** the router runs the existing pipeline unchanged
**AND** a paid model may be selected if it's the heuristic or pairwise winner.

#### Scenario: subscription_only=True forces subscription

**WHEN** the operator calls `route_task(..., subscription_only=True)`
**AND** Jev's task_type picks `code_change` with high confidence for the paid model
**AND** the catalog has at least one enabled subscription model
**THEN** the router MUST return a subscription model
**AND** the log entry MUST record `subscription_only: true`.

#### Scenario: subscription_only=True with no subscription models raises

**WHEN** the operator calls `route_task(..., subscription_only=True)`
**AND** the catalog has zero enabled subscription models
**THEN** the router MUST raise `NoSubscriptionModelError` with code
`no_subscription_model_available`
**AND** MUST NOT call Jev
**AND** MUST NOT append to the log.
