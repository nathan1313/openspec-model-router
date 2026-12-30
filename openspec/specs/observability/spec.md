# observability Specification

## Purpose
Every routing decision and its downstream outcome (success, failure, rerun-success) MUST be recorded in a per-change JSONL log so the operator can review cost, success rate, and rerun frequency per model and tune the catalog over time.

## Requirements

### Requirement: Per-change JSONL routing log

The server MUST append one JSONL line per routing decision to `~/.openspec-model-router/logs/<change_id>.jsonl`. Each line MUST include `ts`, `change_id`, `task_id`, `task_title_excerpt`, `decision_id` (UUIDv4), `client_supplied_id` (string or null — when the caller supplied their own `decision_id` for at-least-once delivery, mirror it here; otherwise null), `model`, `provider`, `cost_class`, `estimated_cost_usd`, `jev_difficulty`, `jev_task_type`, `jev_confidence`, `jev_margin`, `alternatives[]`, `policy_version`, and an optional `error` string.

#### Scenario: log file is created on first write

- **WHEN** the server processes the first routing decision for `change_id`
- **THEN** the server MUST create `~/.openspec-model-router/logs/<change_id>.jsonl` (creating parent directories as needed) and append the first JSONL line. The parent directory MUST be created with mode `0700` (owner read/write/execute only) and the log file itself MUST be created with mode `0600` (owner read/write only) — default umask leaves both world-readable, which leaks the full decision trail (task titles, model choices, cost estimates) to any local user. When the existing dir or file mode is broader, the server MUST tighten them and log a warning.

#### Scenario: log entries are valid JSON, one per line

- **WHEN** the log file is read back
- **THEN** every line MUST be parseable as JSON, MUST be terminated by a newline, and MUST NOT contain embedded raw newlines inside string fields.

#### Scenario: replay by decision_id is a no-op on the log

- **WHEN** a `route_task` call arrives with a `decision_id` that already exists in the log for the same `(change_id, task_id)` pair
- **THEN** the server MUST NOT append a second JSONL line — the original line's `outcome` (if any) and `decision_id` are returned as the replay response. The decision_id is the idempotency key; the JSONL append is the side effect that MUST NOT re-fire.

#### Scenario: record_outcome updates an existing entry

- **WHEN** the calling agent invokes the internal `record_outcome` (called after a task attempt completes) with `{change_id, task_id, decision_id, outcome: "success" | "failed" | "success-after-retry", actual_input_tokens?, actual_output_tokens?, actual_cost_usd?, actual_model?}`
- **THEN** the server MUST locate the entry by `decision_id` (not by `(change_id, task_id)` alone — multiple entries may share a task_id across replays), MUST append an `outcome` object containing the supplied fields and the original `ts` to that single entry, MUST NOT create a duplicate entry, and MUST recompute any aggregate metrics on next `report` invocation. A `record_outcome` for an unknown `decision_id` MUST return a clear error and MUST NOT mutate the log.

### Requirement: Report aggregates cost and success-rate per model

The server MUST expose a `report` command (CLI subcommand; not an MCP tool in v1) that reads the JSONL logs and prints aggregate metrics per model.

#### Scenario: report by change-id

- **WHEN** the operator runs `openspec-model-router report [--change-id ID] [--since DATE]`
- **THEN** the server MUST print, for each model that appears in the matching log entries: `task_count`, `success_count`, `failed_count`, `success_after_retry_count`, `estimated_cost_usd_total`, `actual_cost_usd_total` (when available), and `success_rate` (success / task_count, excluding success-after-retry). When `--change-id` is omitted the report MUST aggregate across all changes.

#### Scenario: report JSON output for tooling

- **WHEN** the operator runs `openspec-model-router report --json`
- **THEN** the server MUST emit the same aggregate metrics as a single JSON object on stdout, suitable for piping into jq or feeding back into a tuning script.

### Requirement: Rerun signal feeds back into future decisions

When `record_outcome` is called with `outcome: "success-after-retry"`, the server MUST update the affected model's per-change rerun penalty so the next policy evaluation within the same change applies a `-1` rank penalty to that model.

#### Scenario: penalty applies on next routing pass

- **GIVEN** a `success-after-retry` entry was recorded for model `M` in the current change's log
- **WHEN** a second task in the same change is routed
- **THEN** the policy MUST subtract 1 from `M`'s base rank before any tiebreaker, and the affected log entry MUST include a `rerun_penalty_applied: ["<model_id>"]` field so the operator can audit which decisions were influenced by the rerun signal.

#### Scenario: penalty does not carry across changes

- **WHEN** a new change folder starts
- **THEN** the policy MUST start with zero accumulated rerun penalties — penalties are per-change, not global.

### Requirement: Cost is tracked separately for subscription vs paid models

The server MUST distinguish subscription-model cost (logged as `cost_usd: 0`, `cost_class: subscription`) from paid-model cost (logged as `cost_usd: estimated from input+output tokens`, `cost_class: paid`) in every log entry and report aggregate. The cost estimate MUST be computed from a single, declared heuristic: `estimated_tokens = max(1, len(task_title + task_description) // 4)` (N1 — pin the rule so future refactors can't drift; `// 4` is the standard "4 chars per token" rule of thumb and is consistent with Jev's own token accounting). The matching `estimated_cost_usd` MUST be `estimated_tokens × (cost_per_1k_input_usd / 1000)` for paid models, `0` for subscription models. When the agent reports `actual_input_tokens` and `actual_output_tokens` via `record_outcome`, the server MUST record both `estimated_cost_usd` (from the heuristic) and `actual_cost_usd` (from the reported tokens) so the report can show the drift.

#### Scenario: subscription cost is reported as zero with a count

- **WHEN** the report is run
- **THEN** the per-model aggregate MUST include `subscription_tasks_count` (the number of tasks routed to a subscription model) and MUST report `estimated_cost_usd_total` for paid models only, never for subscription models.

#### Scenario: report success_rate denominator excludes unrouted entries

- **WHEN** the report is run and any matching log entry has no `outcome` field recorded (the agent never called `record_outcome` for that `decision_id`)
- **THEN** the per-model aggregate MUST count those entries as `unrecorded_count` (separate from `success_count`, `failed_count`, `success_after_retry_count`), and `success_rate` MUST be defined as `success_count / (success_count + failed_count)` — strictly excluding both `success_after_retry_count` AND `unrecorded_count` from the denominator. The `unrecorded_count` field MUST appear in every report aggregate so the operator can see which decisions never got feedback.

### Requirement: Audit tool explains a past routing decision

The server MUST expose an `explain_routing` MCP tool (and an equivalent
CLI subcommand `openspec-model-router explain`) that, given a
`decision_id` and `change_id`, returns the per-model score breakdown
that produced the chosen winner at routing time.

#### Scenario: explain a v0.2+ decision with full breakdown

**GIVEN** an existing JSONL log entry written by a v0.2.0+ router
containing `decision_id`, `model`, `alternatives`, `jev_required_tier`,
and at least one prior log entry with `outcome: success-after-retry`
- **WHEN** the operator calls `explain_routing(change_id, decision_id)`
- **THEN** the response includes a `breakdown` array with one
  `ScoreBreakdown` per candidate model — including `base_rank`,
  `rerun_penalty`, `tier_penalty`, `axes_penalty`, `axes_match_score`,
  `tier_eligible`, and `tier_mismatch`
- **AND** the originally chosen model has `chosen: true` and `final_rank: 0`

#### Scenario: explain a pre-v0.2 entry with partial breakdown

**GIVEN** an old log entry predating the tier+axes change (no
`jev_required_tier`, no `alternatives`)
- **WHEN** the operator calls `explain_routing` on it
- **THEN** the response includes `notes: ["decision pre-dates tier
  support; tier filter and axes match unavailable"]`
- **AND** the breakdown still includes `base_rank`, `rerun_penalty`,
  and `subscription_boosted` for each candidate

#### Scenario: explain an unknown decision_id

**GIVEN** no log entry with that `decision_id` exists for the
specified `change_id`
- **WHEN** the operator calls `explain_routing`
- **THEN** the tool returns `ToolError("unknown_decision_id: ...")`
  with the requested id and the resolved log path — never silently
  returns an empty breakdown

#### Scenario: explain CLI subcommand

**GIVEN** an existing decision
- **WHEN** the operator runs `openspec-model-router explain --change-id X --decision-id Y`
- **THEN** the CLI exits 0 and prints a human-readable rendering
  showing the winning model, the per-model score breakdown sorted
  by final_rank, and the Jev inputs that fed the original decision

### Requirement: report surfaces Jev calibration per confidence bucket

The router's `report` subcommand MUST surface a Jev calibration
breakdown when the operator passes `--calibration`. The breakdown
groups log entries by `(task_type, jev_confidence bucket)` and
shows for each cell: `bucket_lo`, `bucket_hi`, `n`, `success_count`,
`success_rate`, `drift`, `flagged`. Default bucket boundaries are
`[0.0, 0.3, 0.6, 0.9, 1.0]`.

A cell `flagged` MUST be `True` iff `n >= 10 AND |midpoint - success_rate| > 0.05`.
Cells with `n < 10` MUST be displayed for transparency but MUST NOT
be flagged.

`success_count` MUST include both `outcome == "success"` and
`outcome == "success-after-retry"` entries (binary; not the 0.5
weighted count used by the empirical penalty).

#### Scenario: 4 default buckets produced

**WHEN** the operator runs `report --calibration` against a log with
entries spanning the full confidence range
**THEN** 4 buckets are produced per task_type: `[0.0, 0.3)`,
`[0.3, 0.6)`, `[0.6, 0.9)`, `[0.9, 1.0]`
**AND** each bucket reports its `n` and `success_rate`.

#### Scenario: drift flag triggers when n sufficient

**WHEN** a bucket has `n = 20` and `midpoint = 0.75` but
observed `success_rate = 0.55`
**THEN** the cell's `flagged` is `True`
**AND** the render includes a `!` next to the row
**AND** the JSON dump includes it in a `drift_warnings` list.

#### Scenario: low-n buckets are not flagged

**WHEN** a bucket has `n = 4` and `drift = 0.20`
**THEN** the cell's `flagged` is `False`
**AND** the cell IS still displayed in the table.

### Requirement: report --calibration --weighted applies time-decay to per-entry contributions

When the operator passes `--weighted` to `openspec-model-router report
--calibration`, each entry's contribution MUST be weighted by
`0.5^(age_days / half_life)` where `age_days` is the time elapsed
between the entry's `ts` and the most recent entry's `ts` (or `now()`),
and `half_life` defaults to `30.0` days (overridable via
`--half-life-days`). When `--weighted` is NOT passed, the calibration
table MUST produce v0.7.0 output (each entry weight = 1.0).

#### Scenario: --weighted with default half-life

**WHEN** the operator runs `report --calibration --weighted`
**AND** does not pass `--half-life-days`
**THEN** `half_life` is `30.0`
**AND** each entry contributes `0.5^(age_days / 30)` to its cell's
weighted counts
**AND** `success_rate` is recomputed from `weighted_success_count / weighted_n`.

#### Scenario: --weighted --half-life-days overrides default

**WHEN** the operator runs `report --calibration --weighted --half-life-days 7`
**THEN** `half_life` is `7.0`
**AND** an entry 14 days old contributes `0.25` (vs `0.62` with default 30).

#### Scenario: --weighted absent preserves v0.7.0 behavior

**WHEN** the operator runs `report --calibration` without `--weighted`
**THEN** every entry's weight is `1.0`
**AND** `weighted_n == n` and `weighted_success_count == success_count`
**AND** the JSON output omits the `weighted_*` fields.

### Requirement: report --pairwise-calibration surfaces Jev pick success rate per slug

When the operator runs `report --pairwise-calibration`, the router MUST
walk the JSONL log, group decisions by `pairwise_winner_slug`, and
report per-slug `n`, `success_count`, and `success_rate`. A slug with
`n >= 10` AND `success_rate < 0.5` MUST be flagged with a warning
recommending the operator either lower `pairwise_weight` or rephrase
the Jev prompt.

#### Scenario: pairwise winner has high success rate

**WHEN** Jev's pairwise pick was `alpha` 30 times and 24 succeeded
**THEN** the table shows `alpha n=30 success=24 rate=0.80 not flagged`.

#### Scenario: pairwise winner has low success rate (flagged)

**WHEN** Jev's pairwise pick was `beta` 25 times and 11 succeeded
**THEN** the table shows `beta n=25 success=11 rate=0.44 flagged`
**AND** a warning recommends lowering `pairwise_weight` or rephrasing
the pairwise question.

#### Scenario: low-n slug is not flagged

**WHEN** Jev's pairwise pick was `gamma` 3 times and 2 succeeded
**THEN** the table shows `gamma n=3 success=2 rate=0.67 not flagged`
because `n` is below `MIN_PAIRWISE_SAMPLE` (10).

#### Scenario: flag absent preserves v0.8.0 output

**WHEN** the operator runs `report --calibration` without `--pairwise-calibration`
**THEN** the output is byte-identical to v0.8.0.
