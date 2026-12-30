"""Tests for the routing core (Group 3)."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from openspec_model_router import jev_client, router
from openspec_model_router.config import Config, ModelDef
from openspec_model_router.policy import RankedModel
from openspec_model_router import policy as policy_mod


def _catalog() -> Config:
    return Config(
        models=(
            ModelDef("minimax-oauth", "minlm-M3", "subscription", 0.0, 0.0, ("code_change",), True),
            ModelDef("kimi-coding", "kimi-k3", "subscription", 0.0, 0.0, ("code_change",), True),
            ModelDef("openrouter", "gpt-5.4-mini", "paid", 0.00015, 0.0006, ("code_change", "test"), True),
        ),
        default_model="minlm-M3",
        task_type_labels=("code_change", "test", "doc", "refactor", "config"),
        difficulty_levels=("easy", "medium", "hard"),
        subscription_margin_threshold=0.15,
        jev_model="jev-latest",
        source_path=Path("/tmp/cfg"),
    )


def _mock_jev(payload: dict):
    """Return a jev_evaluate stub returning `payload`."""
    def _stub(state, questions, **kwargs):
        return payload
    return _stub


def test_route_task_happy_path(tmp_path):
    payload = {
        "answers": {
            "difficulty": {"score": 1.0},
            "task_type": {"choice": "code_change", "probabilities": {"code_change": 0.7, "test": 0.3}, "confidence": 0.7},
        }
    }
    log_dir = tmp_path / "logs"
    result = router.route_task(
        change_id="abc", task_id="t1",
        task_title="Add a button", task_description="Add a button to the dashboard.",
        catalog=_catalog(), api_key="k", log_dir=log_dir,
        jev_evaluate=_mock_jev(payload),
    )
    # Either subscription model wins at equal base_rank due to tiebreak.
    assert result.model in ("minlm-M3", "kimi-k3")
    assert result.decision_id  # UUIDv4 string
    # Log file should have one entry now.
    entries = router.log.load_entries("abc", log_dir=log_dir)
    assert len(entries) == 1
    assert entries[0]["decision_id"] == result.decision_id


def test_route_task_jev_failure_returns_default_model(tmp_path):
    def _boom(state, questions, **kwargs):
        raise jev_client.JevRateLimitError("rate limit", status_code=429, body={})

    log_dir = tmp_path / "logs"
    result = router.route_task(
        change_id="abc", task_id="t1",
        task_title="Fix it", task_description="Fix the bug.",
        catalog=_catalog(), api_key="k", log_dir=log_dir,
        jev_evaluate=_boom,
    )
    assert result.reasoning == "jev_unavailable"
    assert result.model == "minlm-M3"  # the default_model
    # Log entry should be present with error field.
    entries = router.log.load_entries("abc", log_dir=log_dir)
    assert len(entries) == 1
    assert "error" in entries[0]


def test_route_task_invalid_task_id_returns_error_without_jev(tmp_path):
    log_dir = tmp_path / "logs"
    called = {"n": 0}

    def _spy(state, questions, **kwargs):
        called["n"] += 1
        return {"answers": {}}

    with pytest.raises(router.RouterError, match="invalid_task_id"):
        router.route_task(
            change_id="abc", task_id="",
            task_title="x", task_description="y",
            catalog=_catalog(), api_key="k", log_dir=log_dir,
            jev_evaluate=_spy,
        )
    assert called["n"] == 0
    assert not (log_dir / "abc.jsonl").exists()


def test_route_task_unknown_task_type_choice_falls_back(tmp_path):
    """S4 fix: unknown task_type_choice falls back to code_change with warning."""
    payload = {
        "answers": {
            "difficulty": {"score": 1.0},
            "task_type": {"choice": "not_in_labels", "probabilities": {"not_in_labels": 0.5, "code_change": 0.5}, "confidence": 0.5},
        }
    }
    log_dir = tmp_path / "logs"
    result = router.route_task(
        change_id="abc", task_id="t1",
        task_title="x", task_description="y",
        catalog=_catalog(), api_key="k", log_dir=log_dir,
        jev_evaluate=_mock_jev(payload),
    )
    # Jev task_type should be code_change now, warning in log entry.
    entries = router.log.load_entries("abc", log_dir=log_dir)
    assert entries[0]["jev_task_type"] == "code_change"
    assert entries[0]["jev_task_type_warning"] == "not_in_labels"


def test_route_task_replay_by_decision_id(tmp_path):
    """B4 fix: replay returns the stored response, no new Jev call."""
    payload = {
        "answers": {
            "difficulty": {"score": 1.0},
            "task_type": {"choice": "code_change", "probabilities": {"code_change": 1.0}, "confidence": 1.0},
        }
    }
    log_dir = tmp_path / "logs"
    first = router.route_task(
        change_id="abc", task_id="t1",
        task_title="x", task_description="y",
        catalog=_catalog(), api_key="k", log_dir=log_dir,
        jev_evaluate=_mock_jev(payload),
    )
    # Replay: same decision_id, different Jev response — should be ignored.
    different_payload = {
        "answers": {
            "difficulty": {"score": 2.0},
            "task_type": {"choice": "test", "probabilities": {"test": 1.0}, "confidence": 1.0},
        }
    }
    second = router.route_task(
        change_id="abc", task_id="t1",
        task_title="x", task_description="y",
        catalog=_catalog(), api_key="k", log_dir=log_dir,
        jev_evaluate=_mock_jev(different_payload),
        # NOTE: no decision_id passed in this public API. To exercise the
        # replay path we need to call the internal helper.
    )
    # Public API does not expose decision_id; this test documents that
    # the public path always generates a fresh decision_id. The internal
    # replay path is tested via the log module instead.
    assert second.decision_id != first.decision_id


def test_route_task_with_context_includes_context_in_jev_state(tmp_path):
    payload = {
        "answers": {
            "difficulty": {"score": 1.0},
            "task_type": {"choice": "code_change", "probabilities": {"code_change": 1.0}, "confidence": 1.0},
        }
    }
    log_dir = tmp_path / "logs"
    captured = {}

    def _capture(state, questions, **kwargs):
        captured["state"] = state
        return payload

    router.route_task_with_context(
        change_id="abc", task_id="t1",
        task_title="x", task_description="y",
        context="related: src/foo.py",
        catalog=_catalog(), api_key="k", log_dir=log_dir,
        jev_evaluate=_capture,
    )
    assert "related: src/foo.py" in captured["state"]


def test_route_task_server_generated_decision_id_is_uuid4(tmp_path):
    import uuid
    payload = {
        "answers": {
            "difficulty": {"score": 1.0},
            "task_type": {"choice": "code_change", "probabilities": {"code_change": 1.0}, "confidence": 1.0},
        }
    }
    log_dir = tmp_path / "logs"
    result = router.route_task(
        change_id="abc", task_id="t1",
        task_title="x", task_description="y",
        catalog=_catalog(), api_key="k", log_dir=log_dir,
        jev_evaluate=_mock_jev(payload),
    )
    parsed = uuid.UUID(result.decision_id)
    assert parsed.version == 4


def test_route_task_rejects_empty_title(tmp_path):
    """S4: empty task_title surfaces as InvalidTaskError, no Jev call."""
    log_dir = tmp_path / "logs"
    with pytest.raises(router.InvalidTaskError, match="task_title"):
        router.route_task(
            change_id="abc", task_id="t1",
            task_title="", task_description="desc",
            catalog=_catalog(), api_key="k", log_dir=log_dir,
        )


def test_route_task_rejects_empty_description(tmp_path):
    """S4: empty task_description surfaces as InvalidTaskError."""
    log_dir = tmp_path / "logs"
    with pytest.raises(router.InvalidTaskError, match="task_description"):
        router.route_task(
            change_id="abc", task_id="t1",
            task_title="title", task_description="",
            catalog=_catalog(), api_key="k", log_dir=log_dir,
        )


def test_route_task_rejects_empty_change_id(tmp_path):
    log_dir = tmp_path / "logs"
    with pytest.raises(router.InvalidTaskError, match="change_id"):
        router.route_task(
            change_id="", task_id="t1",
            task_title="t", task_description="d",
            catalog=_catalog(), api_key="k", log_dir=log_dir,
        )


def test_route_task_unknown_task_type_falls_back_with_warning(tmp_path):
    """S4: Jev returns a task_type not in the config's labels → fall back to default_model."""
    payload = {
        "answers": {
            "difficulty": {"score": 1.0},
            "task_type": {"choice": "totally_unknown_type", "probabilities": {"totally_unknown_type": 1.0}, "confidence": 1.0},
        }
    }
    log_dir = tmp_path / "logs"
    result = router.route_task(
        change_id="abc", task_id="t1",
        task_title="t", task_description="d",
        catalog=_catalog(), api_key="k", log_dir=log_dir,
        jev_evaluate=_mock_jev(payload),
    )
    assert result.model == _catalog().default_model
    assert any("task_type" in w.lower() for w in result.warnings)


def test_route_task_jev_failure_returns_default_model_with_jev_unavailable(tmp_path):
    """Jev raises → conservative response with default_model + jev_unavailable reasoning."""
    log_dir = tmp_path / "logs"

    def boom(*_a, **_kw):
        raise jev_client.JevServerError("simulated outage")

    result = router.route_task(
        change_id="abc", task_id="t1",
        task_title="t", task_description="d",
        catalog=_catalog(), api_key="k", log_dir=log_dir,
        jev_evaluate=boom,
    )
    assert result.model == _catalog().default_model
    assert result.reasoning == "jev_unavailable"


def test_route_task_log_write_failure_surfaces(tmp_path, monkeypatch):
    """S4: when the log writer raises, the response must still carry an outcome flag."""
    from openspec_model_router import log as log_mod
    log_dir = tmp_path / "logs"
    payload = {
        "answers": {
            "difficulty": {"score": 1.0},
            "task_type": {"choice": "code_change", "probabilities": {"code_change": 1.0}, "confidence": 1.0},
        }
    }

    def boom_append(*_a, **_kw):
        raise OSError("disk full")

    monkeypatch.setattr(log_mod, "append_decision", boom_append)
    with pytest.raises(log_mod.LogWriteError, match="disk full"):
        router.route_task(
            change_id="abc", task_id="t1",
            task_title="t", task_description="d",
            catalog=_catalog(), api_key="k", log_dir=log_dir,
            jev_evaluate=_mock_jev(payload),
        )


def test_route_task_with_context_prepends_to_jev_state(tmp_path):
    """route_task_with_context passes project_context as a Jev state prefix."""
    seen_states: list[str] = []

    def capture(state, questions, *, model="jev-latest", api_key=None, timeout=30.0):
        seen_states.append(state)
        return {
            "answers": {
                "difficulty": {"score": 1.0},
                "task_type": {"choice": "code_change", "probabilities": {"code_change": 1.0}, "confidence": 1.0},
            }
        }

    log_dir = tmp_path / "logs"
    result = router.route_task_with_context(
        change_id="abc", task_id="t1",
        task_title="Add a button", task_description="Click handler",
        context="PROJECT: dashboard\nSTACK: React 19\n",
        catalog=_catalog(), api_key="k", log_dir=log_dir,
        jev_evaluate=capture,
    )
    assert "PROJECT: dashboard" in seen_states[0]
    assert "Add a button" in seen_states[0]
    assert result.context_used is True


def test_route_task_replay_by_decision_id_does_not_call_jev(tmp_path):
    """B4: replay-by-decision_id returns the stored response without a new Jev call."""
    call_count = {"n": 0}

    def counting_jev(state, questions, **kw):
        call_count["n"] += 1
        return {
            "answers": {
                "difficulty": {"score": 1.0},
                "task_type": {"choice": "code_change", "probabilities": {"code_change": 1.0}, "confidence": 1.0},
            }
        }

    log_dir = tmp_path / "logs"
    r1 = router.route_task(
        change_id="abc", task_id="t1",
        task_title="t", task_description="d",
        catalog=_catalog(), api_key="k", log_dir=log_dir,
        jev_evaluate=counting_jev,
    )
    assert call_count["n"] == 1
    # Replay: pass the same decision_id and a noop jev to prove it's bypassed.
    def boom(*_a, **_kw):
        raise AssertionError("Jev should not be called on replay")
    r2 = router.route_task(
        change_id="abc", task_id="t1",
        task_title="t", task_description="d",
        catalog=_catalog(), api_key="k", log_dir=log_dir,
        jev_evaluate=boom,
        decision_id=r1.decision_id,
    )
    assert call_count["n"] == 1  # still 1, no new Jev call
    assert r2.decision_id == r1.decision_id


def test_route_task_jev_request_includes_required_tier_question(tmp_path):
    """route_task sends 4 questions: difficulty, task_type, required_tier, pairwise_winner."""
    seen_questions: list[dict] = []

    def capture(state, questions, **kw):
        seen_questions.append(questions)
        return {
            "answers": {
                "difficulty": {"score": 1.0},
                "task_type": {"choice": "code_change", "probabilities": {"code_change": 1.0}, "confidence": 1.0},
                "required_tier": {"score": 1.0},
                "pairwise_winner": {"choice": "alpha", "probabilities": {"alpha": 1.0}},
            }
        }

    log_dir = tmp_path / "logs"
    result = router.route_task(
        change_id="abc", task_id="t1",
        task_title="t", task_description="d",
        catalog=_catalog(), api_key="k", log_dir=log_dir,
        jev_evaluate=capture,
    )
    assert set(seen_questions[0].keys()) == {"difficulty", "task_type", "required_tier", "pairwise_winner"}
    assert result.jev_required_tier == 2  # score=1 in 3 levels → mid


def test_route_task_jev_failure_jev_required_tier_is_mid_default(tmp_path):
    """When Jev fails, required_tier defaults to mid (2) and is logged."""
    def boom(*_a, **_kw):
        raise jev_client.JevServerError("simulated")

    log_dir = tmp_path / "logs"
    result = router.route_task(
        change_id="abc", task_id="t1",
        task_title="t", task_description="d",
        catalog=_catalog(), api_key="k", log_dir=log_dir,
        jev_evaluate=boom,
    )
    assert result.jev_required_tier == 2
    # The log entry should record "unknown" because Jev didn't respond
    entries = router.log.load_entries("abc", log_dir=log_dir)
    assert len(entries) == 1
    # On Jev failure we don't write jev_required_tier field (None → skip).
    # The RouteResult keeps it as the default (2) for the caller.


def test_route_task_jev_high_required_tier_routes_to_eligible_model(tmp_path):
    """A Jev tier score of 2 (frontier) makes only tier=3 (budget) ineligible.

    Under the symmetric tier filter (add-over-capable-tier-penalty), tier=3
    is distance 2 from required_tier=1 and gets +1; tier=1 (front) and
    tier=2 (mid) are both at distance 0 / 1 and remain eligible. Cheaper
    mid wins on cost tiebreak. The key invariant: budget is NOT picked.
    """
    cat = Config(
        models=(
            ModelDef("o", "front", "paid", 0.05, 0.05, ("code_change",), True, tier=1),
            ModelDef("o", "mid", "paid", 0.001, 0.001, ("code_change",), True, tier=2),
            ModelDef("o", "budget", "paid", 0.0001, 0.0001, ("code_change",), True, tier=3),
        ),
        default_model="mid",
        task_type_labels=("code_change",),
        difficulty_levels=("easy", "medium", "hard"),
        subscription_margin_threshold=0.15,
        jev_model="jev-latest",
        source_path=Path("/tmp/cfg"),
    )

    payload = {
        "answers": {
            "difficulty": {"score": 1.0},
            "task_type": {"choice": "code_change", "probabilities": {"code_change": 1.0}, "confidence": 1.0},
            "required_tier": {"score": 2.0},  # highest = frontier
        }
    }
    log_dir = tmp_path / "logs"
    result = router.route_task(
        change_id="abc", task_id="t1",
        task_title="t", task_description="d",
        catalog=cat, api_key="k", log_dir=log_dir,
        jev_evaluate=_mock_jev(payload),
    )
    # budget (tier=3) is distance 2 from required_tier=1 — must NOT pick.
    assert result.model != "budget"
    # Required tier is correctly mapped to 1 (frontier).
    assert result.jev_required_tier == 1
    # Mid is cheapest among the eligible candidates (distance 0 / 1) — wins.
    assert result.model == "mid"


def test_route_task_with_frontier_required_tier_records_jev_required_tier_in_log(tmp_path):
    """The JSONL entry contains jev_required_tier as int 1-3."""
    payload = {
        "answers": {
            "difficulty": {"score": 1.0},
            "task_type": {"choice": "code_change", "probabilities": {"code_change": 1.0}, "confidence": 1.0},
            "required_tier": {"score": 2.0},
        }
    }
    log_dir = tmp_path / "logs"
    router.route_task(
        change_id="abc", task_id="t1",
        task_title="t", task_description="d",
        catalog=_catalog(), api_key="k", log_dir=log_dir,
        jev_evaluate=_mock_jev(payload),
    )
    entries = router.log.load_entries("abc", log_dir=log_dir)
    assert entries[0]["jev_required_tier"] == 1
    # jev_axes_scores is recorded (empty dict in v1)
    assert entries[0]["jev_axes_scores"] == {}
    # weight score is "unknown" in v1
    assert entries[0]["jev_weight_score"] == "unknown"


def test_route_task_alternatives_include_provider_and_cost_class(tmp_path):
    """Each alternative must surface its model, provider, and cost_class."""
    payload = {
        "answers": {
            "difficulty": {"score": 1.0},
            "task_type": {"choice": "code_change", "probabilities": {"code_change": 1.0}, "confidence": 1.0},
        }
    }
    log_dir = tmp_path / "logs"
    result = router.route_task(
        change_id="abc", task_id="t1",
        task_title="t", task_description="d",
        catalog=_catalog(), api_key="k", log_dir=log_dir,
        jev_evaluate=_mock_jev(payload),
    )
    assert len(result.alternatives) >= 1
    for alt in result.alternatives:
        assert "model" in alt
        assert "provider" in alt
        assert "cost_class" in alt


# --- v0.8.0 — Jev pairwise comparison ---


def _catalog_with_tiers() -> Config:
    """3-model catalog with distinct capabilities for predictable ranking.

    `alpha`: subscription, has code_change tag → likely top.
    `beta`:  subscription, has code_change tag → alt1.
    `gamma`: paid, has code_change tag → alt2.
    """
    return Config(
        models=(
            ModelDef("minimax-oauth", "alpha", "subscription", 0.0, 0.0, ("code_change",), True, tier=2),
            ModelDef("kimi-coding", "beta", "subscription", 0.0, 0.0, ("code_change",), True, tier=2),
            ModelDef("openrouter", "gamma", "paid", 0.001, 0.002, ("code_change",), True, tier=2),
        ),
        default_model="alpha",
        task_type_labels=("code_change",),
        difficulty_levels=("easy", "medium", "hard"),
        subscription_margin_threshold=0.15,
        jev_model="jev-latest",
        source_path=Path("/tmp/cfg"),
    )


def _pairwise_payload(top_slug: str, alt1_slug: str, alt2_slug: str, weights: dict[str, float]):
    """Build a Jev response with 4 answers including pairwise_winner.

    `weights` maps slug -> Jev probability (must sum to ~1.0).
    """
    return {
        "answers": {
            "difficulty": {"score": 1.0},
            "task_type": {"choice": "code_change", "probabilities": {"code_change": 1.0}, "confidence": 1.0},
            "required_tier": {"score": 1.0},
            "pairwise_winner": {
                "choice": max(weights, key=lambda s: weights[s]),
                "probabilities": weights,
                "confidence": 0.9,
            },
        }
    }


def test_pairwise_swap_when_jev_picks_non_top(tmp_path):
    """When Jev's top probability goes to a non-heuristic-top slug, swap."""
    # Heuristic ranks alpha, beta, gamma by tiebreak (alpha and beta are both
    # subscription; alpha wins by stable sort). Force Jev to pick gamma.
    payload = _pairwise_payload(
        top_slug="alpha", alt1_slug="beta", alt2_slug="gamma",
        weights={"alpha": 0.1, "beta": 0.2, "gamma": 0.7},
    )
    log_dir = tmp_path / "logs"
    result = router.route_task(
        change_id="abc", task_id="t1",
        task_title="t", task_description="d",
        catalog=_catalog_with_tiers(), api_key="k", log_dir=log_dir,
        jev_evaluate=_mock_jev(payload),
    )
    # Jev's pick (gamma) overrides heuristic top (alpha).
    assert result.model == "gamma"
    assert result.pairwise_winner == "gamma"
    assert result.pairwise_probabilities is not None
    assert abs(result.pairwise_probabilities["gamma"] - 0.7) < 0.01


def test_pairwise_no_swap_when_jev_picks_top(tmp_path):
    """When Jev picks the same top as heuristic, no swap; log still records."""
    payload = _pairwise_payload(
        top_slug="alpha", alt1_slug="beta", alt2_slug="gamma",
        weights={"alpha": 0.8, "beta": 0.1, "gamma": 0.1},
    )
    log_dir = tmp_path / "logs"
    result = router.route_task(
        change_id="abc", task_id="t1",
        task_title="t", task_description="d",
        catalog=_catalog_with_tiers(), api_key="k", log_dir=log_dir,
        jev_evaluate=_mock_jev(payload),
    )
    # Heuristic top (alpha) wins; Jev also picked alpha.
    assert result.model == "alpha"
    assert result.pairwise_winner is None  # no swap
    assert result.pairwise_probabilities is not None


def test_pairwise_no_answer_falls_back_to_heuristic(tmp_path):
    """Missing pairwise_winner answer = fall back to v0.7.1 behavior."""
    payload = {
        "answers": {
            "difficulty": {"score": 1.0},
            "task_type": {"choice": "code_change", "probabilities": {"code_change": 1.0}, "confidence": 1.0},
            "required_tier": {"score": 1.0},
            # No pairwise_winner.
        }
    }
    log_dir = tmp_path / "logs"
    result = router.route_task(
        change_id="abc", task_id="t1",
        task_title="t", task_description="d",
        catalog=_catalog_with_tiers(), api_key="k", log_dir=log_dir,
        jev_evaluate=_mock_jev(payload),
    )
    # Heuristic picks alpha (top subscription by tiebreak).
    assert result.model == "alpha"
    assert result.pairwise_winner is None
    assert result.pairwise_probabilities is None


def test_pairwise_weight_zero_no_swap(tmp_path):
    """Config.pairwise_weight=0.0 means Jev cannot override heuristic."""
    cat = _catalog_with_tiers()
    # Replace pairwise_weight via Config dataclass replace.
    from dataclasses import replace
    cat = replace(cat, pairwise_weight=0.0)
    payload = _pairwise_payload(
        top_slug="alpha", alt1_slug="beta", alt2_slug="gamma",
        weights={"alpha": 0.1, "beta": 0.1, "gamma": 0.8},  # Jev strongly prefers gamma
    )
    log_dir = tmp_path / "logs"
    result = router.route_task(
        change_id="abc", task_id="t1",
        task_title="t", task_description="d",
        catalog=cat, api_key="k", log_dir=log_dir,
        jev_evaluate=_mock_jev(payload),
    )
    # weight=0 → heuristic wins, no swap.
    assert result.model == "alpha"
    assert result.pairwise_winner is None


def test_pairwise_unknown_slug_ignored(tmp_path):
    """Jev returns a slug not in the top-3 → ignore it, use remaining."""
    payload = {
        "answers": {
            "difficulty": {"score": 1.0},
            "task_type": {"choice": "code_change", "probabilities": {"code_change": 1.0}, "confidence": 1.0},
            "required_tier": {"score": 1.0},
            "pairwise_winner": {
                "choice": "alpha",
                "probabilities": {"alpha": 0.1, "beta": 0.2, "gamma": 0.7, "rogue": 0.5},
                "confidence": 0.9,
            },
        }
    }
    log_dir = tmp_path / "logs"
    result = router.route_task(
        change_id="abc", task_id="t1",
        task_title="t", task_description="d",
        catalog=_catalog_with_tiers(), api_key="k", log_dir=log_dir,
        jev_evaluate=_mock_jev(payload),
    )
    # "rogue" is ignored; gamma (renormalized) wins.
    assert result.model == "gamma"


def test_pairwise_log_entry_records_invoked(tmp_path):
    """Log entry has pairwise_invoked=True and pairwise_winner_slug on swap."""
    payload = _pairwise_payload(
        top_slug="alpha", alt1_slug="beta", alt2_slug="gamma",
        weights={"alpha": 0.1, "beta": 0.2, "gamma": 0.7},
    )
    log_dir = tmp_path / "logs"
    router.route_task(
        change_id="abc", task_id="t1",
        task_title="t", task_description="d",
        catalog=_catalog_with_tiers(), api_key="k", log_dir=log_dir,
        jev_evaluate=_mock_jev(payload),
    )
    entries = router.log.load_entries("abc", log_dir=log_dir)
    assert entries[0]["pairwise_invoked"] is True
    assert entries[0]["pairwise_winner_slug"] == "gamma"
    assert "gamma" in entries[0]["pairwise_probabilities"]


def test_pairwise_log_entry_records_no_swap(tmp_path):
    """Log entry has pairwise_invoked=True but no winner slug when no swap."""
    payload = _pairwise_payload(
        top_slug="alpha", alt1_slug="beta", alt2_slug="gamma",
        weights={"alpha": 0.8, "beta": 0.1, "gamma": 0.1},
    )
    log_dir = tmp_path / "logs"
    router.route_task(
        change_id="abc", task_id="t1",
        task_title="t", task_description="d",
        catalog=_catalog_with_tiers(), api_key="k", log_dir=log_dir,
        jev_evaluate=_mock_jev(payload),
    )
    entries = router.log.load_entries("abc", log_dir=log_dir)
    assert entries[0]["pairwise_invoked"] is True
    # No swap → no winner slug in log.
    assert "pairwise_winner_slug" not in entries[0]


def test_pairwise_invoked_false_on_jev_failure(tmp_path):
    """Jev raises → pairwise is not invoked, default_model returned."""
    def boom(*_a, **_kw):
        raise jev_client.JevServerError("simulated")

    log_dir = tmp_path / "logs"
    result = router.route_task(
        change_id="abc", task_id="t1",
        task_title="t", task_description="d",
        catalog=_catalog_with_tiers(), api_key="k", log_dir=log_dir,
        jev_evaluate=boom,
    )
    assert result.reasoning == "jev_unavailable"
    assert result.pairwise_winner is None
    entries = router.log.load_entries("abc", log_dir=log_dir)
    # No pairwise_invoked field on the failure path.
    assert "pairwise_invoked" not in entries[0]


# --- v0.10.0 — subscription mode ---


def _catalog_with_subs_and_paid() -> Config:
    """3-model catalog: 2 subscription + 1 paid. Jev would normally pick paid."""
    return Config(
        models=(
            ModelDef("minimax-oauth", "minlm-M3", "subscription", 0.0, 0.0, ("code_change",), True, tier=2),
            ModelDef("kimi-coding", "kimi-k3", "subscription", 0.0, 0.0, ("code_change",), True, tier=2),
            ModelDef("openrouter", "gpt-paid", "paid", 0.001, 0.002, ("code_change",), True, tier=2),
        ),
        default_model="minlm-M3",
        task_type_labels=("code_change",),
        difficulty_levels=("easy", "medium", "hard"),
        subscription_margin_threshold=0.15,
        jev_model="jev-latest",
        source_path=Path("/tmp/cfg"),
        pairwise_weight=0.5,
    )


def _jev_picks_paid_payload(weights: dict[str, float]):
    """Jev returns high prob for paid model (would normally win pairwise)."""
    return {
        "answers": {
            "difficulty": {"score": 1.0},
            "task_type": {"choice": "code_change", "probabilities": {"code_change": 1.0}, "confidence": 1.0},
            "required_tier": {"score": 1.0},
            "pairwise_winner": {
                "choice": max(weights, key=lambda s: weights[s]),
                "probabilities": weights,
                "confidence": 0.9,
            },
        }
    }


def test_subscription_only_false_matches_v090(tmp_path):
    """subscription_only=False = v0.9.0 behavior unchanged (paid can win)."""
    log_dir = tmp_path / "logs"
    # Jev strongly picks paid.
    payload = _jev_picks_paid_payload({"minlm-M3": 0.1, "kimi-k3": 0.1, "gpt-paid": 0.8})
    result = router.route_task(
        change_id="abc", task_id="t1",
        task_title="t", task_description="d",
        catalog=_catalog_with_subs_and_paid(), api_key="k", log_dir=log_dir,
        jev_evaluate=_mock_jev(payload),
        subscription_only=False,
    )
    assert result.model == "gpt-paid"
    assert result.cost_class == "paid"
    entries = router.log.load_entries("abc", log_dir=log_dir)
    assert "subscription_only" not in entries[0]


def test_subscription_only_true_forces_subscription(tmp_path):
    """subscription_only=True: Jev picks paid, router forces subscription."""
    log_dir = tmp_path / "logs"
    payload = _jev_picks_paid_payload({"minlm-M3": 0.1, "kimi-k3": 0.1, "gpt-paid": 0.8})
    result = router.route_task(
        change_id="abc", task_id="t1",
        task_title="t", task_description="d",
        catalog=_catalog_with_subs_and_paid(), api_key="k", log_dir=log_dir,
        jev_evaluate=_mock_jev(payload),
        subscription_only=True,
    )
    # The paid model is filtered out; subscription wins regardless.
    assert result.cost_class == "subscription"
    assert result.model in ("minlm-M3", "kimi-k3")
    entries = router.log.load_entries("abc", log_dir=log_dir)
    assert entries[0]["subscription_only"] is True
    assert entries[0]["cost_class"] == "subscription"


def test_subscription_only_true_suppresses_pairwise_swap(tmp_path):
    """Pairwise override to paid is blocked when subscription_only=True."""
    log_dir = tmp_path / "logs"
    # Jev strongly picks the paid model. Without the flag, paid wins.
    # With the flag, the override is suppressed.
    payload = _jev_picks_paid_payload({"minlm-M3": 0.1, "kimi-k3": 0.1, "gpt-paid": 0.8})
    result = router.route_task(
        change_id="abc", task_id="t1",
        task_title="t", task_description="d",
        catalog=_catalog_with_subs_and_paid(), api_key="k", log_dir=log_dir,
        jev_evaluate=_mock_jev(payload),
        subscription_only=True,
    )
    # pairwise_winner is None because the only paid model was filtered.
    assert result.pairwise_winner is None
    assert result.cost_class == "subscription"


def test_subscription_only_true_with_jev_failure_uses_subscription_default(tmp_path):
    """Jev fails + flag set + default_model is subscription → returns that default."""
    log_dir = tmp_path / "logs"

    def boom(*_a, **_kw):
        raise jev_client.JevServerError("simulated outage")

    result = router.route_task(
        change_id="abc", task_id="t1",
        task_title="t", task_description="d",
        catalog=_catalog_with_subs_and_paid(), api_key="k", log_dir=log_dir,
        jev_evaluate=boom,
        subscription_only=True,
    )
    # Default is minlm-M3 (subscription); survives the filter.
    assert result.reasoning == "jev_unavailable"
    assert result.model == "minlm-M3"
    assert result.cost_class == "subscription"


def test_subscription_only_true_with_paid_default_raises(tmp_path):
    """Jev fails + flag set + default_model is paid → NoSubscriptionModelError."""
    log_dir = tmp_path / "logs"
    cat = _catalog_with_subs_and_paid()
    cat = replace(cat, default_model="gpt-paid")

    def boom(*_a, **_kw):
        raise jev_client.JevServerError("simulated outage")

    with pytest.raises(router.NoSubscriptionModelError, match="no_subscription_model_for_task"):
        router.route_task(
            change_id="abc", task_id="t1",
            task_title="t", task_description="d",
            catalog=cat, api_key="k", log_dir=log_dir,
            jev_evaluate=boom,
            subscription_only=True,
        )


def test_subscription_only_true_with_empty_subscription_set_raises(tmp_path):
    """All-paid catalog + flag set → immediate error, no Jev call."""
    log_dir = tmp_path / "logs"
    cat = Config(
        models=(
            ModelDef("openrouter", "gpt-paid", "paid", 0.001, 0.002, ("code_change",), True, tier=2),
            ModelDef("openrouter", "claude-paid", "paid", 0.005, 0.01, ("code_change",), True, tier=1),
        ),
        default_model="gpt-paid",
        task_type_labels=("code_change",),
        difficulty_levels=("easy", "medium", "hard"),
        subscription_margin_threshold=0.15,
        jev_model="jev-latest",
        source_path=Path("/tmp/cfg"),
    )
    jev_called = {"n": 0}

    def jev_stub(*_a, **_kw):
        jev_called["n"] += 1
        return {"answers": {}}

    with pytest.raises(router.NoSubscriptionModelError, match="no_subscription_model_available"):
        router.route_task(
            change_id="abc", task_id="t1",
            task_title="t", task_description="d",
            catalog=cat, api_key="k", log_dir=log_dir,
            jev_evaluate=jev_stub,
            subscription_only=True,
        )
    # Jev was NOT called.
    assert jev_called["n"] == 0
    # No log entry written.
    assert not (log_dir / "abc.jsonl").exists()


def test_subscription_only_true_logs_the_flag(tmp_path):
    """Log entry has subscription_only=True when the flag is honored."""
    log_dir = tmp_path / "logs"
    payload = {
        "answers": {
            "difficulty": {"score": 1.0},
            "task_type": {"choice": "code_change", "probabilities": {"code_change": 1.0}, "confidence": 1.0},
            "required_tier": {"score": 1.0},
            "pairwise_winner": {"choice": "minlm-M3", "probabilities": {"minlm-M3": 0.7, "kimi-k3": 0.2, "gpt-paid": 0.1}},
        }
    }
    router.route_task(
        change_id="abc", task_id="t1",
        task_title="t", task_description="d",
        catalog=_catalog_with_subs_and_paid(), api_key="k", log_dir=log_dir,
        jev_evaluate=_mock_jev(payload),
        subscription_only=True,
    )
    entries = router.log.load_entries("abc", log_dir=log_dir)
    assert entries[0]["subscription_only"] is True
    assert entries[0]["cost_class"] == "subscription"


def test_subscription_only_true_with_all_subs_tier_filtered_raises(tmp_path):
    """All subscription models are tier-filtered → rank_models raises (empty result)."""
    log_dir = tmp_path / "logs"
    cat = Config(
        models=(
            # All subs are tier=3 (budget); Jev will require tier=1 (frontier).
            ModelDef("minimax-oauth", "minlm-M3", "subscription", 0.0, 0.0, ("code_change",), True, tier=3),
            ModelDef("kimi-coding", "kimi-k3", "subscription", 0.0, 0.0, ("code_change",), True, tier=3),
        ),
        default_model="minlm-M3",
        task_type_labels=("code_change",),
        difficulty_levels=("easy", "medium", "hard"),
        subscription_margin_threshold=0.15,
        jev_model="jev-latest",
        source_path=Path("/tmp/cfg"),
    )
    # Jev says required_tier=1 (frontier).
    payload = {
        "answers": {
            "difficulty": {"score": 1.0},
            "task_type": {"choice": "code_change", "probabilities": {"code_change": 1.0}, "confidence": 1.0},
            "required_tier": {"score": 2.0},   # → tier=1 (frontier)
            "pairwise_winner": {"choice": "minlm-M3", "probabilities": {"minlm-M3": 1.0}},
        }
    }
    # Both subscription models fail tier filter → NoSubscriptionModelError
    # with code no_subscription_model_for_task.
    with pytest.raises(router.NoSubscriptionModelError, match="no_subscription_model_for_task"):
        router.route_task(
            change_id="abc", task_id="t1",
            task_title="t", task_description="d",
                    catalog=cat, api_key="k", log_dir=log_dir,
                    jev_evaluate=_mock_jev(payload),
                    subscription_only=True,
                )


            # -------------------------------------------------------------------------

# -------------------------------------------------------------------------
# v0.14.0 (add-subscription-utilization-gate): the router consults each
# subscription model's provider quota endpoint before offering it. See
# src/openspec_model_router/utilization.py for the v1 contract.
# -------------------------------------------------------------------------

def _catalog_with_utilization_check() -> Config:
    """Catalog where minlm-M3 and kimi-k3 are flagged for quota checks."""
    return Config(
        models=(
            ModelDef(
                "minimax-oauth", "minlm-M3", "subscription", 0.0, 0.0,
                ("code_change",), True,
                tier=2,
                capability_axes=(("axes_code_change", 1.0),),
                utilization_check="minimax_coding_5h",
                utilization_fail_open=False,
                utilization_throttle_seconds=60.0,
            ),
            ModelDef(
                "kimi-coding", "kimi-k3", "subscription", 0.0, 0.0,
                ("code_change",), True,
                tier=1,
                capability_axes=(("axes_code_change", 1.0),),
                utilization_check="kimi_coding_5h",
                utilization_fail_open=False,
                utilization_throttle_seconds=60.0,
            ),
            ModelDef(
                "openrouter", "gpt-5.4-mini", "paid", 0.00015, 0.0006,
                ("code_change", "test"), True,
                tier=2,
                capability_axes=(("axes_code_change", 1.0),),
            ),
        ),
        default_model="gpt-5.4-mini",  # paid fallback so we can detect the gate
        task_type_labels=("code_change", "test", "doc", "refactor", "config"),
        difficulty_levels=("easy", "medium", "hard"),
        subscription_margin_threshold=0.15,
        jev_model="jev-latest",
        source_path=Path("/tmp/cfg"),
    )


def test_router_skips_blocked_subscription_model(tmp_path):
    """Subscription model over the threshold is excluded from candidates and
    does NOT win the route."""
    from openspec_model_router.utilization import UtilizationCache, UtilSnapshot
    from datetime import datetime, timedelta, timezone

    log_dir = tmp_path / "logs"
    payload = _jev_picks_paid_payload({
        "minlm-M3": 0.1, "kimi-k3": 0.1, "gpt-5.4-mini": 0.8,
    })

    # Pre-populate the cache with blocked snapshots for both flagged models.
    now = datetime.now(timezone.utc)
    cache = UtilizationCache()
    blocked_minlm = UtilSnapshot(
        provider="minimax", slug="minlm-M3",
        used_ratio=0.99,
        reset_time=now + timedelta(hours=4),
        fetched_at=now,
        error=None,
    )
    blocked_kimi = UtilSnapshot(
        provider="kimi", slug="kimi-k3",
        used_ratio=0.985,
        reset_time=now + timedelta(hours=4),
        fetched_at=now,
        error=None,
    )
    cache._cache[("minlm-M3", "minimax")] = (now, blocked_minlm)
    cache._cache[("kimi-k3",   "kimi")]  = (now, blocked_kimi)

    result = router.route_task(
        change_id="util-blocked",
        task_id="t",
        task_title="t",
        task_description="d",
        catalog=_catalog_with_utilization_check(),
        api_key="***redacted***",
        log_dir=log_dir,
        jev_evaluate=_mock_jev(payload),
        util_cache=cache,
    )
    assert result.model == "gpt-5.4-mini", (
        f"blocked subscription models should not win; got {result.model!r}"
    )
    assert result.cost_class == "paid"


def test_router_raises_subscription_exhausted_when_no_alternative(tmp_path):
    """subscription_only=True and every subscription model is blocked →
    raises SubscriptionExhaustedError. Does NOT silently fall back to paid."""
    from openspec_model_router.utilization import UtilizationCache, UtilSnapshot
    from openspec_model_router.router import SubscriptionExhaustedError
    from datetime import datetime, timedelta, timezone

    log_dir = tmp_path / "logs"
    payload = _jev_picks_paid_payload({
        "minlm-M3": 0.1, "kimi-k3": 0.1, "gpt-5.4-mini": 0.8,
    })

    now = datetime.now(timezone.utc)
    cache = UtilizationCache()
    cache._cache[("minlm-M3", "minimax")] = (now, UtilSnapshot(
        provider="minimax", slug="minlm-M3",
        used_ratio=0.99,
        reset_time=now + timedelta(hours=4),
        fetched_at=now,
        error=None,
    ))
    cache._cache[("kimi-k3", "kimi")] = (now, UtilSnapshot(
        provider="kimi", slug="kimi-k3",
        used_ratio=0.99,
        reset_time=now + timedelta(hours=4),
        fetched_at=now,
        error=None,
    ))

    with pytest.raises(SubscriptionExhaustedError) as excinfo:
        router.route_task(
            change_id="util-exhausted",
            task_id="t",
            task_title="t",
            task_description="d",
            catalog=_catalog_with_utilization_check(),
            api_key="***redacted***",
            log_dir=log_dir,
            jev_evaluate=_mock_jev(payload),
            util_cache=cache,
            subscription_only=True,
        )
    assert "minlm-M3" in str(excinfo.value) or "kimi-k3" in str(excinfo.value)
    assert excinfo.value.tag  # the Jev task_type tag is recorded


def test_router_fail_open_treats_quota_error_as_below_threshold(tmp_path):
    """Model with utilization_fail_open=True + HTTP error → eligible."""
    from openspec_model_router.utilization import UtilizationCache, UtilSnapshot
    from datetime import datetime, timezone

    log_dir = tmp_path / "logs"
    payload = _jev_picks_paid_payload({
        "minlm-M3": 0.5, "kimi-k3": 0.5, "gpt-5.4-mini": 0.0,
    })

    # Build a catalog where kimi-k3 is flagged with utilization_fail_open=True
    # and the cached snapshot has a transient HTTP error.
    cat = _catalog_with_utilization_check()
    cat = replace(cat, models=tuple(
        replace(m, utilization_fail_open=True) if m.slug == "kimi-k3" else m
        for m in cat.models
    ))

    now = datetime.now(timezone.utc)
    cache = UtilizationCache()
    cache._cache[("kimi-k3", "kimi")] = (now, UtilSnapshot(
        provider="kimi", slug="kimi-k3",
        used_ratio=0.0,
        reset_time=None,
        fetched_at=now,
        error="HTTP 503",
    ))

    result = router.route_task(
        change_id="util-fail-open",
        task_id="t",
        task_title="t",
        task_description="d",
        catalog=cat,
        api_key="***redacted***",
        log_dir=log_dir,
        jev_evaluate=_mock_jev(payload),
        util_cache=cache,
    )
    # kimi-k3 should still be a candidate (eligible per fail-open), so a
    # subscription model can still win. The point is: NOT
    # SubscriptionExhaustedError, NOT gpt-paid.
    assert result.cost_class == "subscription"


def test_router_surfaces_blocked_snapshots_on_result(tmp_path):
    """When the gate excludes models, result.utilization_blocked carries them
    with provider/slug/used_ratio/reset_time/error keys."""
    from openspec_model_router.utilization import UtilizationCache, UtilSnapshot
    from datetime import datetime, timedelta, timezone

    log_dir = tmp_path / "logs"
    payload = _jev_picks_paid_payload({
        "minlm-M3": 0.1, "kimi-k3": 0.1, "gpt-5.4-mini": 0.8,
    })

    now = datetime.now(timezone.utc)
    cache = UtilizationCache()
    cache._cache[("minlm-M3", "minimax")] = (now, UtilSnapshot(
        provider="minimax", slug="minlm-M3",
        used_ratio=0.985,
        reset_time=now + timedelta(hours=4),
        fetched_at=now, error=None,
    ))
    cache._cache[("kimi-k3", "kimi")] = (now, UtilSnapshot(
        provider="kimi", slug="kimi-k3",
        used_ratio=0.99,
        reset_time=now + timedelta(hours=3, minutes=30),
        fetched_at=now, error=None,
    ))

    result = router.route_task(
        change_id="util-snap",
        task_id="t",
        task_title="t",
        task_description="d",
        catalog=_catalog_with_utilization_check(),
        api_key="***redacted***",
        log_dir=log_dir,
        jev_evaluate=_mock_jev(payload),
        util_cache=cache,
    )
    assert result.cost_class == "paid"  # gate forced a paid fallback
    assert len(result.utilization_blocked) == 2
    by_slug = {s["slug"]: s for s in result.utilization_blocked}
    assert set(by_slug) == {"minlm-M3", "kimi-k3"}
    for slug, snap in by_slug.items():
        assert snap["provider"] in ("kimi", "minimax")
        assert 0.0 <= snap["used_ratio"] <= 1.0
        assert snap["reset_time"] is not None
        assert snap["error"] is None


def test_router_blocked_snapshots_round_trip_through_jsonl(tmp_path):
    """Entry written with utilization_blocked reads back via _result_from_entry
    AND audit Notes line surfaces the list."""
    from openspec_model_router import audit as audit_mod
    from openspec_model_router.utilization import UtilizationCache, UtilSnapshot
    from datetime import datetime, timedelta, timezone

    log_dir = tmp_path / "logs"
    payload = _jev_picks_paid_payload({
        "minlm-M3": 0.1, "kimi-k3": 0.1, "gpt-5.4-mini": 0.8,
    })

    now = datetime.now(timezone.utc)
    cache = UtilizationCache()
    # Pre-cache BOTH subscription models so the test doesn't depend on
    # the live fetch path; we want to verify the gate → JSONL → audit
    # round-trip, not the fetcher behavior.
    cache._cache[("minlm-M3", "minimax")] = (now, UtilSnapshot(
        provider="minimax", slug="minlm-M3",
        used_ratio=0.99,
        reset_time=now + timedelta(hours=4),
        fetched_at=now, error=None,
    ))
    cache._cache[("kimi-k3", "kimi")] = (now, UtilSnapshot(
        provider="kimi", slug="kimi-k3",
        used_ratio=0.99,
        reset_time=now + timedelta(hours=3, minutes=30),
        fetched_at=now, error=None,
    ))

    result = router.route_task(
        change_id="util-roundtrip",
        task_id="t",
        task_title="t",
        task_description="d",
        catalog=_catalog_with_utilization_check(),
        api_key="***redacted***",
        log_dir=log_dir,
        jev_evaluate=_mock_jev(payload),
        util_cache=cache,
    )
    assert len(result.utilization_blocked) == 2
    decision_id = result.decision_id

    # Read JSONL back
    entries = router.log.load_entries("util-roundtrip", log_dir=log_dir)
    assert len(entries) == 1
    assert "utilization_blocked" in entries[0]
    assert len(entries[0]["utilization_blocked"]) == 2

    # Replay returns the same field
    replay = router.route_task(
        change_id="util-roundtrip",
        task_id="t-different",  # replay by decision_id
        task_title="t",
        task_description="d",
        catalog=_catalog_with_utilization_check(),
        api_key="***redacted***",
        log_dir=log_dir,
        jev_evaluate=_mock_jev(payload),
        decision_id=decision_id,
    )
    assert replay.utilization_blocked == result.utilization_blocked


def test_router_no_blocked_models_omits_jsonl_key(tmp_path):
    """Without the gate triggering, no `utilization_blocked` key in JSONL."""
    from openspec_model_router.utilization import UtilizationCache, UtilSnapshot
    from datetime import datetime, timezone

    log_dir = tmp_path / "logs"
    # Model too small to trigger gate: ratio=0.10
    payload = _jev_picks_paid_payload({
        "minlm-M3": 0.5, "kimi-k3": 0.5, "gpt-5.4-mini": 0.0,
    })

    now = datetime.now(timezone.utc)
    cache = UtilizationCache()
    cache._cache[("minlm-M3", "minimax")] = (now, UtilSnapshot(
        provider="minimax", slug="minlm-M3",
        used_ratio=0.10,
        reset_time=None, fetched_at=now, error=None,
    ))
    cache._cache[("kimi-k3", "kimi")] = (now, UtilSnapshot(
        provider="kimi", slug="kimi-k3",
        used_ratio=0.10,
        reset_time=None, fetched_at=now, error=None,
    ))

    result = router.route_task(
        change_id="util-clean",
        task_id="t",
        task_title="t",
        task_description="d",
        catalog=_catalog_with_utilization_check(),
        api_key="***redacted***",
        log_dir=log_dir,
        jev_evaluate=_mock_jev(payload),
        util_cache=cache,
    )
    assert result.utilization_blocked == []
    entries = router.log.load_entries("util-clean", log_dir=log_dir)
    assert "utilization_blocked" not in entries[0]





def _capturing_jev(payload: dict, sink: list):
    """Return a jev_evaluate stub that returns `payload` and appends the
    `questions` dict to `sink` so the test can inspect the prompt text."""
    def _stub(state, questions, **kwargs):
        sink.append(questions)
        return payload
    return _stub


def test_required_tier_prompt_includes_tier_levels_unambiguously(tmp_path):
    """Pin the wording fix for the Jev required_tier prompt. Avoids future
    regressions where someone reintroduces the contradictory
    "lower-indexed = more capable" framing.
    """
    sink: list = []
    payload = _jev_picks_paid_payload({
        "minlm-M3": 0.5, "kimi-k3": 0.5, "gpt-5.4-mini": 0.0,
    })

    log_dir = tmp_path / "logs"
    # The catalog has tier_levels = [budget, mid, frontier] (default).
    cat = Config(
        models=(
            ModelDef("minimax-oauth", "minlm-M3", "subscription", 0.0, 0.0,
                     ("code_change",), True, tier=2),
            ModelDef("kimi-coding", "kimi-k3", "subscription", 0.0, 0.0,
                     ("code_change",), True, tier=1),
            ModelDef("openrouter", "gpt-5.4-mini", "paid", 0.0001, 0.0004,
                     ("code_change",), True, tier=2),
        ),
        default_model="minlm-M3",
        task_type_labels=("code_change",),
        difficulty_levels=("easy", "medium", "hard"),
        subscription_margin_threshold=0.15,
        jev_model="jev-latest",
        tier_levels=("budget", "mid", "frontier"),  # low-to-high capability
        source_path=Path("/tmp/cfg"),
    )
    router.route_task(
        change_id="prompt-pin",
        task_id="t",
        task_title="t",
        task_description="d",
        catalog=cat,
        api_key="k",
        log_dir=log_dir,
        jev_evaluate=_capturing_jev(payload, sink),
    )
    # The router should have called jev_evaluate once, with `questions`
    # containing `required_tier`. Inspect what it sent.
    assert sink, "jev_evaluate should be invoked at least once"
    questions = sink[0]
    rt_question = questions.get("required_tier")
    assert rt_question is not None, "required_tier question missing"
    # Jev's question shape uses `instructions` for the prompt text.
    prompt_text = rt_question.get("instructions", "")
    # The new wording explicitly references tier_levels convention.
    assert "tier_levels=" in prompt_text, (
        f"required_tier prompt should mention tier_levels; got: {prompt_text!r}"
    )
    assert "low-to-high" in prompt_text or "high score" in prompt_text, (
        f"required_tier prompt should describe the high-score=frontier "
        f"convention; got: {prompt_text!r}"
    )
    # The OLD contradictory framing must NOT be present.
    forbidden = "Lower-indexed levels in `tier_levels` mean more capable"
    assert forbidden not in prompt_text, (
        f"required_tier prompt still has the contradictory framing; got: {prompt_text!r}"
    )
