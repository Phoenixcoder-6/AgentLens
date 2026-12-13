"""
tests/test_heterogeneous_costing.py — Day 77 Heterogeneous Costing & Parallel Blast Radius Tests
================================================================================================
Phase G: True DAG Traversal, Semantic i18n & Costing

Tests:
  1. Dynamic model pricing resolution (exact, versioned, provider-prefixed, unknown fallback).
  2. Longest-prefix disambiguation (`gpt-4o-mini` vs `gpt-4o`, `o1-mini` vs `o1`).
  3. Config-driven custom model pricing override (`llm.model_pricing`).
  4. Heterogeneous multi-model workflow cost aggregation (`llama-3-8b` -> `o1` -> `claude-3-5-sonnet`).
  5. Span OpenInference / GenAI attribute model extraction (`llm.model_name`, `gen_ai.request.model`).
  6. Directed graph reachability (`compute_reachable_downstream`) excludes siblings and ancestors.
  7. Step-based parallel fork isolation: healthy sibling branch (`o1`) suffers 0 blast radius & $0.00 waste.
  8. Diamond fork/join DAG: join node IS tainted via directed edge while healthy sibling stays isolated.
  9. Manual polluted CausalGraph filtered by directed reachability (sibling never counted as wasted).
  10. Clean heterogeneous multi-model run yields 0.0 blast radius, 0 tokens, and $0.00 cost.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from analyzers.causal import (
    BlastRadiusCalculator,
    CausalGraph,
    CausalNode,
    CausalNodeState,
    TokenPricing,
    compute_reachable_downstream,
)
from schema.models import AgentStep, RunTrace, StepStatus, TokenUsage
from schema.span import SpanType, TraceSpan


def test_dynamic_model_pricing_resolution() -> None:
    """Verify exact, versioned, provider-prefixed, and fallback model pricing resolution."""
    o1 = TokenPricing.resolve_model("openai/o1-2024-12-17")
    assert o1.model_name == "o1"
    assert o1.prompt_cost_per_million == 15.00
    assert o1.completion_cost_per_million == 60.00

    o1_mini = TokenPricing.resolve_model("o1-mini-2024-09-12")
    assert o1_mini.model_name == "o1-mini"
    assert o1_mini.prompt_cost_per_million == 3.00

    gpt4o_mini = TokenPricing.resolve_model("openai/gpt-4o-mini-2024-07-18")
    assert gpt4o_mini.model_name == "gpt-4o-mini"
    assert gpt4o_mini.prompt_cost_per_million == 0.15

    gpt4o = TokenPricing.resolve_model("gpt-4o-2024-08-06")
    assert gpt4o.model_name == "gpt-4o"
    assert gpt4o.prompt_cost_per_million == 2.50

    sonnet = TokenPricing.resolve_model("anthropic/claude-3-5-sonnet-20241022")
    assert sonnet.model_name == "claude-3-5-sonnet"
    assert sonnet.completion_cost_per_million == 15.00

    llama = TokenPricing.resolve_model("groq/llama-3.3-70b-versatile")
    assert llama.model_name == "llama-3.3-70b"
    assert llama.prompt_cost_per_million == 0.59

    # Unknown model falls back to default pricing
    unknown = TokenPricing.resolve_model("custom/unknown-model-v9")
    assert unknown.model_name == "default"
    assert unknown.prompt_cost_per_million == 3.00


def test_config_custom_model_pricing_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify config.yaml `llm.model_pricing` overrides built-in pricing dynamically."""
    monkeypatch.setattr(
        "config.config_loader.get",
        lambda section, key=None, default=None: (
            {
                "enterprise-private-llm": {
                    "prompt_cost_per_million": 20.0,
                    "completion_cost_per_million": 80.0,
                }
            }
            if section == "llm" and key == "model_pricing"
            else default
        ),
    )
    resolved = TokenPricing.resolve_model("internal/enterprise-private-llm")
    assert resolved.model_name == "enterprise-private-llm"
    assert resolved.calculate_cost(500_000, 250_000) == 30.0  # $10 + $20


def test_heterogeneous_multi_model_cost_aggregation() -> None:
    """
    Cheap llama-3-8b researcher fails -> expensive o1 writer + claude-3-5-sonnet verifier wasted.
    Assert exact summed USD cost and per-model breakdown.
    """
    run_id = "het_cost_01"
    trace = RunTrace(
        run_id=run_id,
        workflow="heterogeneous_pipeline",
        status=StepStatus.ERROR,
        timestamp=datetime.now(UTC),
        steps=[
            AgentStep(
                run_id=run_id,
                step=1,
                agent="researcher",
                model="llama-3-8b",
                status=StepStatus.ERROR,
                error="Upstream search crash",
                tokens=TokenUsage(prompt=100_000, completion=10_000, total=110_000),
                latency_ms=150.0,
            ),
            AgentStep(
                run_id=run_id,
                step=2,
                agent="writer",
                model="openai/o1",
                status=StepStatus.SUCCESS,
                tokens=TokenUsage(prompt=1_000_000, completion=500_000, total=1_500_000),
                latency_ms=4200.0,
            ),
            AgentStep(
                run_id=run_id,
                step=3,
                agent="verifier",
                model="anthropic/claude-3-5-sonnet-20241022",
                status=StepStatus.SUCCESS,
                tokens=TokenUsage(prompt=1_000_000, completion=200_000, total=1_200_000),
                latency_ms=1100.0,
            ),
        ],
    )

    report = BlastRadiusCalculator().calculate(trace)

    # Expected downstream waste:
    # - o1: 1M * $15 + 0.5M * $60 = $15 + $30 = $45.00
    # - claude-3-5-sonnet: 1M * $3 + 0.2M * $15 = $3 + $3 = $6.00
    # Total = $51.00
    assert report.pricing_model == "heterogeneous"
    assert report.tainted_steps_count == 2
    assert report.wasted_cost_usd == 51.0
    assert report.model_cost_breakdown == {"o1": 45.0, "claude-3-5-sonnet": 6.0}
    assert report.impacted_agents == ["writer", "verifier"]

    # With include_root_cause=True: adds llama-3-8b (0.1M * $0.05 + 0.01M * $0.08 = $0.0058)
    report_inc = BlastRadiusCalculator().calculate(trace, include_root_cause=True)
    assert report_inc.tainted_steps_count == 3
    assert report_inc.wasted_cost_usd == 51.0058
    assert report_inc.model_cost_breakdown["llama-3-8b"] == 0.0058


def test_span_attribute_model_cost_extraction() -> None:
    """Extract per-span model metadata from OpenInference `llm.model_name` & `gen_ai.request.model`."""
    run_id = "het_span_01"
    s1 = TraceSpan(
        span_id="sp_1",
        trace_id=run_id,
        parent_span_id=None,
        name="planner",
        span_type=SpanType.AGENT,
        status=StepStatus.ERROR,
        error="Tool failed",
        tokens=TokenUsage(prompt=50_000, completion=10_000, total=60_000),
        attributes={"llm.model_name": "gpt-4o-mini"},
    )
    s2 = TraceSpan(
        span_id="sp_2",
        trace_id=run_id,
        parent_span_id="sp_1",
        name="reasoner",
        span_type=SpanType.AGENT,
        status=StepStatus.SUCCESS,
        tokens=TokenUsage(prompt=1_000_000, completion=100_000, total=1_100_000),
        attributes={"gen_ai.request.model": "gpt-4o"},
    )
    trace = RunTrace(run_id=run_id, workflow="span_wf", spans=[s1, s2])

    report = BlastRadiusCalculator().calculate(trace)
    # gpt-4o: 1M * $2.50 + 0.1M * $10.00 = $3.50
    assert report.pricing_model == "gpt-4o"
    assert report.wasted_cost_usd == 3.5
    assert report.model_cost_breakdown == {"gpt-4o": 3.5}


def test_compute_reachable_downstream_bfs() -> None:
    """Verify directed reachability excludes ancestors and independent parallel branches."""
    edges = [
        ["coord", "branch_a"],
        ["coord", "branch_b"],
        ["branch_a", "leaf_a"],
        ["branch_b", "leaf_b"],
    ]
    reachable = compute_reachable_downstream(["branch_a"], edges)
    assert reachable == {"leaf_a"}
    assert "coord" not in reachable
    assert "branch_b" not in reachable
    assert "leaf_b" not in reachable


def test_parallel_step_dag_branch_isolation() -> None:
    """
    Step-based parallel fork DAG:
      step 1: coordinator (gpt-4o-mini) -> forks to step 2 & step 3
      step 2: branch_a (llama-3-70b, ERROR!) -> step 4: leaf_a (gpt-4o)
      step 3: branch_b (o1, HEALTHY) -> step 5: leaf_b (o1, HEALTHY)
    Independent branch_b + leaf_b (expensive o1) must suffer 0 blast radius and $0.00 waste!
    """
    run_id = "par_iso_steps"
    trace = RunTrace(
        run_id=run_id,
        workflow="parallel_fork_pipeline",
        status=StepStatus.ERROR,
        timestamp=datetime.now(UTC),
        steps=[
            AgentStep(
                run_id=run_id,
                step=1,
                agent="coordinator",
                model="gpt-4o-mini",
                status=StepStatus.SUCCESS,
                tokens=TokenUsage(prompt=100_000, completion=50_000, total=150_000),
            ),
            AgentStep(
                run_id=run_id,
                step=2,
                agent="branch_a",
                parent_step="1",
                model="llama-3-70b",
                status=StepStatus.ERROR,
                error="API timeout",
                tokens=TokenUsage(prompt=100_000, completion=0, total=100_000),
            ),
            AgentStep(
                run_id=run_id,
                step=3,
                agent="branch_b_healthy",
                parent_step="1",
                model="o1",
                status=StepStatus.SUCCESS,
                tokens=TokenUsage(prompt=2_000_000, completion=1_000_000, total=3_000_000),
                latency_ms=8000.0,
            ),
            AgentStep(
                run_id=run_id,
                step=4,
                agent="leaf_a",
                parent_step="2",
                model="gpt-4o",
                status=StepStatus.SUCCESS,
                tokens=TokenUsage(prompt=1_000_000, completion=200_000, total=1_200_000),
                latency_ms=1000.0,
            ),
            AgentStep(
                run_id=run_id,
                step=5,
                agent="leaf_b_healthy",
                parent_step="3",
                model="o1",
                status=StepStatus.SUCCESS,
                tokens=TokenUsage(prompt=2_000_000, completion=1_000_000, total=3_000_000),
                latency_ms=9000.0,
            ),
        ],
    )

    report = BlastRadiusCalculator().calculate(trace)

    assert report.root_cause_agent == "branch_a"
    assert report.impacted_agents == ["leaf_a"]
    assert "branch_b_healthy" not in report.impacted_agents
    assert "leaf_b_healthy" not in report.impacted_agents
    assert "coordinator" not in report.impacted_agents
    assert report.tainted_steps_count == 1
    assert report.tainted_steps_ratio == 0.2
    # Only leaf_a (gpt-4o: 1M * $2.50 + 0.2M * $10.00 = $4.50); expensive o1 branch is $0.00!
    assert report.wasted_cost_usd == 4.5
    assert "o1" not in report.model_cost_breakdown


def test_diamond_fork_join_taints_join_not_healthy_sibling() -> None:
    """In a diamond DAG, a failing branch taints the downstream join node, NOT the healthy sibling."""
    run_id = "diamond_br_01"
    trace = RunTrace(
        run_id=run_id,
        workflow="diamond_dag",
        status=StepStatus.ERROR,
        timestamp=datetime.now(UTC),
        steps=[
            AgentStep(run_id=run_id, step=1, agent="coordinator", model="gpt-4o-mini"),
            AgentStep(
                run_id=run_id,
                step=2,
                agent="financial_analyst",
                parent_step="1",
                model="llama-3-70b",
                status=StepStatus.ERROR,
                error="429 rate limit",
            ),
            AgentStep(
                run_id=run_id,
                step=3,
                agent="market_analyst",
                parent_step="1",
                model="o1",
                status=StepStatus.SUCCESS,
                tokens=TokenUsage(prompt=1_000_000, completion=500_000, total=1_500_000),
            ),
            AgentStep(
                run_id=run_id,
                step=4,
                agent="synthesizer",
                parent_step="2,3",
                model="claude-3-5-sonnet",
                status=StepStatus.SUCCESS,
                tokens=TokenUsage(prompt=1_000_000, completion=200_000, total=1_200_000),
            ),
        ],
    )

    report = BlastRadiusCalculator().calculate(trace)
    assert report.root_cause_agent == "financial_analyst"
    assert report.impacted_agents == ["synthesizer"]
    assert "market_analyst" not in report.impacted_agents
    # Only synthesizer (claude-3-5-sonnet: $3 + $3 = $6.00)
    assert report.wasted_cost_usd == 6.0


def test_directed_reachability_guards_polluted_causal_graph() -> None:
    """Even if a precomputed CausalGraph erroneously tags a sibling as cascade, reachability excludes it."""
    run_id = "polluted_graph_01"
    trace = RunTrace(
        run_id=run_id,
        workflow="fork",
        steps=[
            AgentStep(run_id=run_id, step=1, agent="root"),
            AgentStep(run_id=run_id, step=2, agent="bad_branch"),
            AgentStep(run_id=run_id, step=3, agent="good_sibling"),
        ],
    )
    polluted_graph = CausalGraph(
        run_id=run_id,
        nodes={
            "n1": CausalNode(node_id="n1", name="root", state=CausalNodeState.HEALTHY),
            "n2": CausalNode(
                node_id="n2", name="bad_branch", state=CausalNodeState.ROOT_CAUSE_ORIGIN
            ),
            "n3": CausalNode(
                node_id="n3",
                name="good_sibling",
                state=CausalNodeState.CASCADING_FAILURE,
                model="o1",
                tokens_prompt=1_000_000,
                tokens_completion=1_000_000,
                tokens_total=2_000_000,
            ),
        },
        edges=[["n1", "n2"], ["n1", "n3"]],  # n3 is a sibling, NOT reachable from n2!
        root_causes=["n2"],
        cascades=["n3"],  # Erroneously listed as cascade
        primary_root_cause_node="n2",
    )

    report = BlastRadiusCalculator().calculate(trace, causal_graph=polluted_graph)
    assert report.tainted_steps_count == 0
    assert report.wasted_cost_usd == 0.0
    assert report.impacted_agents == []


def test_clean_heterogeneous_run_zero_blast_radius() -> None:
    """Clean multi-model run has 0.0 blast radius, 0 wasted tokens, and $0.00 cost."""
    run_id = "clean_het_01"
    trace = RunTrace(
        run_id=run_id,
        workflow="clean_multi_model",
        status=StepStatus.SUCCESS,
        steps=[
            AgentStep(
                run_id=run_id,
                step=1,
                agent="researcher",
                model="llama-3-70b",
                tokens=TokenUsage(prompt=500_000, completion=100_000, total=600_000),
            ),
            AgentStep(
                run_id=run_id,
                step=2,
                agent="writer",
                model="o1",
                tokens=TokenUsage(prompt=500_000, completion=200_000, total=700_000),
            ),
        ],
    )
    report = BlastRadiusCalculator().calculate(trace)
    assert report.tainted_steps_count == 0
    assert report.tainted_steps_ratio == 0.0
    assert report.wasted_cost_usd == 0.0
    assert report.model_cost_breakdown == {}
