"""
tests/test_dag_workflow_validation.py — Day 75 True DAG & Cycle Bound Validation Tests
=======================================================================================
Phase G: True DAG Traversal, Semantic i18n & Costing

Tests:
  1. Kahn's algorithm topological sort, parallel layers, and static cycle detection.
  2. Non-linear parallel DAGs are actively validated (skipped=False) regardless of sibling order.
  3. Missing parallel branch detection (`skipped_branch_v1`) via DAG topology.
  4. Missing join parent reference (`skipped_branch_v1`) via structural `parent_step`.
  5. Join synchronization violation (`wrong_order_v1`) when join runs before an upstream branch.
  6. Bounded converging reflection loop within `max_iterations` passes with 0 violations.
  7. Runaway reflection loop (`iteration_index > max_iterations`) triggers `cycle_bound_exceeded_v1`.
  8. Step-count cycle bound fallback (without TraceSpans) triggers `cycle_bound_exceeded_v1`.
  9. Ping-pong agent oscillation (A <-> B) and stagnant repeated-output oscillation (`oscillating_cycle_v1`).
  10. Arbiter P3 wiring and zero regressions on linear chains.
"""

from __future__ import annotations

import pytest

from analyzers.arbiter import Arbiter
from analyzers.detection.workflow_validator import WorkflowValidator, kahn_topological_sort
from config.topology import PipelineTopology
from schema.models import AgentStep, FailureCategory, PriorityLevel, RunTrace
from schema.span import SpanType, TraceSpan


def _parallel_topology() -> PipelineTopology:
    """Diamond parallel DAG: coordinator -> [market_analyst, financial_analyst] -> synthesizer."""
    return PipelineTopology(
        agents=[
            {"id": "coordinator", "role": "information_gatherer", "receives_from": []},
            {
                "id": "market_analyst",
                "role": "information_gatherer",
                "receives_from": "coordinator",
            },
            {
                "id": "financial_analyst",
                "role": "information_gatherer",
                "receives_from": "coordinator",
            },
            {
                "id": "synthesizer",
                "role": "synthesizer",
                "receives_from": ["market_analyst", "financial_analyst"],
            },
        ],
        pipeline_name="parallel_analyst_pipeline",
    )


def test_kahn_topological_sort_and_topology_layers() -> None:
    """Verify Kahn's algorithm on diamond DAGs and static cycle detection."""
    topo = _parallel_topology()
    assert topo.is_dag() is True

    layers = topo.topological_layers()
    assert layers == [
        ["coordinator"],
        ["market_analyst", "financial_analyst"],
        ["synthesizer"],
    ]
    order = topo.topological_order()
    assert order[0] == "coordinator"
    assert set(order[1:3]) == {"market_analyst", "financial_analyst"}
    assert order[3] == "synthesizer"

    # Static cycle detection
    cyclic_order, has_cycle = kahn_topological_sort(["a", "b"], [("a", "b"), ("b", "a")])
    assert has_cycle is True
    assert cyclic_order == []

    cyclic_topo = PipelineTopology(
        agents=[
            {"id": "a", "role": "information_gatherer", "receives_from": "b"},
            {"id": "b", "role": "synthesizer", "receives_from": "a"},
        ],
        pipeline_name="cyclic_static",
    )
    with pytest.raises(ValueError, match="cycle"):
        cyclic_topo.topological_layers()


def test_valid_parallel_dag_passes_in_any_sibling_order() -> None:
    """Parallel sibling branches may execute in either order without false positives."""
    topo = _parallel_topology()
    validator = WorkflowValidator(topology=topo)

    # Order 1: market_analyst then financial_analyst
    trace_ab = RunTrace(
        run_id="dag_ab",
        workflow="parallel_analyst_pipeline",
        steps=[
            AgentStep(run_id="dag_ab", step=1, agent="coordinator", output="plan"),
            AgentStep(
                run_id="dag_ab", step=2, agent="market_analyst", parent_step="1", output="mkt"
            ),
            AgentStep(
                run_id="dag_ab", step=3, agent="financial_analyst", parent_step="1", output="fin"
            ),
            AgentStep(
                run_id="dag_ab", step=4, agent="synthesizer", parent_step="2,3", output="report"
            ),
        ],
    )
    res_ab = validator.analyze(trace_ab)
    assert res_ab.skipped is False
    assert res_ab.evidence == []

    # Order 2: financial_analyst BEFORE market_analyst (still a valid topological order!)
    trace_ba = RunTrace(
        run_id="dag_ba",
        workflow="parallel_analyst_pipeline",
        steps=[
            AgentStep(run_id="dag_ba", step=1, agent="coordinator", output="plan"),
            AgentStep(
                run_id="dag_ba", step=2, agent="financial_analyst", parent_step="1", output="fin"
            ),
            AgentStep(
                run_id="dag_ba", step=3, agent="market_analyst", parent_step="1", output="mkt"
            ),
            AgentStep(
                run_id="dag_ba", step=4, agent="synthesizer", parent_step="2,3", output="report"
            ),
        ],
    )
    res_ba = validator.analyze(trace_ba)
    assert res_ba.skipped is False
    assert res_ba.evidence == []


def test_skipped_parallel_branch_detected_via_topology() -> None:
    """Omitting one parallel branch in a fork/join DAG triggers `skipped_branch_v1`."""
    topo = _parallel_topology()
    validator = WorkflowValidator(topology=topo)

    trace = RunTrace(
        run_id="dag_skip_branch",
        workflow="parallel_analyst_pipeline",
        steps=[
            AgentStep(run_id="dag_skip_branch", step=1, agent="coordinator", output="plan"),
            AgentStep(
                run_id="dag_skip_branch",
                step=2,
                agent="market_analyst",
                parent_step="1",
                output="mkt",
            ),
            # financial_analyst skipped!
            AgentStep(
                run_id="dag_skip_branch",
                step=3,
                agent="synthesizer",
                parent_step="2",
                output="partial report",
            ),
        ],
    )
    res = validator.analyze(trace)
    assert res.skipped is False
    rule_ids = [ev.rule_match.rule_id for ev in res.evidence if ev.rule_match]
    assert "skipped_branch_v1" in rule_ids
    branch_ev = next(
        ev for ev in res.evidence if ev.rule_match and ev.rule_match.rule_id == "skipped_branch_v1"
    )
    assert branch_ev.agent == "financial_analyst"
    assert branch_ev.rule_match is not None
    assert branch_ev.rule_match.category == FailureCategory.WORKFLOW


def test_skipped_branch_detected_via_structural_parent_step() -> None:
    """Join referencing a non-existent parent step ('2,3' when step 3 never ran) fires `skipped_branch_v1`."""
    validator = WorkflowValidator()
    trace = RunTrace(
        run_id="dag_missing_parent_ref",
        workflow="parallel_analyst_pipeline",
        steps=[
            AgentStep(run_id="dag_missing_parent_ref", step=1, agent="coordinator", output="plan"),
            AgentStep(
                run_id="dag_missing_parent_ref",
                step=2,
                agent="market_analyst",
                parent_step="1",
                output="mkt",
            ),
            AgentStep(
                run_id="dag_missing_parent_ref",
                step=4,
                agent="synthesizer",
                parent_step="2,3",  # step 3 missing!
                output="partial",
            ),
        ],
    )
    res = validator.analyze(trace)
    assert res.skipped is False
    assert any(
        ev.rule_match and ev.rule_match.rule_id == "skipped_branch_v1" for ev in res.evidence
    )


def test_join_synchronization_violation_detected() -> None:
    """Join node executing before one of its parallel parents completes fires `wrong_order_v1`."""
    topo = _parallel_topology()
    validator = WorkflowValidator(topology=topo)

    trace = RunTrace(
        run_id="dag_bad_join",
        workflow="parallel_analyst_pipeline",
        steps=[
            AgentStep(run_id="dag_bad_join", step=1, agent="coordinator", output="plan"),
            AgentStep(
                run_id="dag_bad_join", step=2, agent="market_analyst", parent_step="1", output="mkt"
            ),
            # Premature join before financial_analyst!
            AgentStep(
                run_id="dag_bad_join",
                step=3,
                agent="synthesizer",
                parent_step="2,4",
                output="premature",
            ),
            AgentStep(
                run_id="dag_bad_join",
                step=4,
                agent="financial_analyst",
                parent_step="1",
                output="late fin",
            ),
        ],
    )
    res = validator.analyze(trace)
    assert res.skipped is False
    rule_ids = [ev.rule_match.rule_id for ev in res.evidence if ev.rule_match]
    assert "wrong_order_v1" in rule_ids


def test_bounded_converging_reflection_loop_passes() -> None:
    """A 2-iteration converging reflection loop within max_iterations=3 produces 0 violations."""
    validator = WorkflowValidator(max_iterations=3, max_oscillations=3)
    trace = RunTrace(
        run_id="loop_ok",
        workflow="iterative_reflection_pipeline",
        steps=[
            AgentStep(run_id="loop_ok", step=1, agent="drafter", output="Draft v1"),
            AgentStep(run_id="loop_ok", step=2, agent="critic", output="Needs citations"),
            AgentStep(
                run_id="loop_ok", step=3, agent="drafter", output="Draft v2 with 4 citations"
            ),
            AgentStep(run_id="loop_ok", step=4, agent="critic", output="APPROVED"),
        ],
        spans=[
            TraceSpan(
                span_id="s1",
                trace_id="loop_ok",
                name="drafter",
                span_type=SpanType.AGENT,
                iteration_index=0,
            ),
            TraceSpan(
                span_id="s2",
                trace_id="loop_ok",
                parent_span_id="s1",
                name="critic",
                span_type=SpanType.AGENT,
                iteration_index=0,
            ),
            TraceSpan(
                span_id="s3",
                trace_id="loop_ok",
                parent_span_id="s2",
                name="drafter",
                span_type=SpanType.AGENT,
                iteration_index=1,
            ),
            TraceSpan(
                span_id="s4",
                trace_id="loop_ok",
                parent_span_id="s3",
                name="critic",
                span_type=SpanType.AGENT,
                iteration_index=1,
            ),
        ],
    )
    res = validator.analyze(trace)
    assert res.skipped is False
    assert res.evidence == []


def test_runaway_reflection_loop_exceeding_max_iterations() -> None:
    """Span iteration_index > max_iterations fires `cycle_bound_exceeded_v1`."""
    validator = WorkflowValidator(max_iterations=2, max_oscillations=10)
    steps = []
    spans = []
    for it in range(4):  # iteration_index 0, 1, 2, 3 -> 3 exceeds max_iterations=2
        steps.append(AgentStep(run_id="loop_runaway", step=it + 1, agent="coder", output=f"v{it}"))
        spans.append(
            TraceSpan(
                span_id=f"sp_{it}",
                trace_id="loop_runaway",
                name="coder",
                span_type=SpanType.AGENT,
                iteration_index=it,
            )
        )

    trace = RunTrace(
        run_id="loop_runaway",
        workflow="iterative_reflection_pipeline",
        steps=steps,
        spans=spans,
    )
    res = validator.analyze(trace)
    assert res.skipped is False
    assert any(
        ev.rule_match and ev.rule_match.rule_id == "cycle_bound_exceeded_v1" for ev in res.evidence
    )
    ev = next(
        e
        for e in res.evidence
        if e.rule_match and e.rule_match.rule_id == "cycle_bound_exceeded_v1"
    )
    assert ev.agent == "coder"
    assert "iteration_index=3" in ev.description


def test_step_count_cycle_bound_fallback_without_spans() -> None:
    """Even without TraceSpans, repeating an agent > max_iterations + 1 times fires `cycle_bound_exceeded_v1`."""
    validator = WorkflowValidator(max_iterations=2, max_oscillations=10)
    trace = RunTrace(
        run_id="loop_no_spans",
        workflow="custom_retry_flow",
        steps=[
            AgentStep(run_id="loop_no_spans", step=i + 1, agent="planner", output=f"try {i}")
            for i in range(4)
        ],
    )
    res = validator.analyze(trace)
    assert res.skipped is False
    assert any(
        ev.rule_match and ev.rule_match.rule_id == "cycle_bound_exceeded_v1" for ev in res.evidence
    )


def test_oscillating_ping_pong_and_stagnant_cycle_detection() -> None:
    """Alternating A <-> B ping-pong loops fire `oscillating_cycle_v1`."""
    # Case 1: 3 full A <-> B alternating round-trips (>= max_oscillations=3)
    validator = WorkflowValidator(max_iterations=10, max_oscillations=3)
    osc_steps = []
    for i in range(3):
        osc_steps.append(
            AgentStep(run_id="osc_1", step=i * 2 + 1, agent="agent_a", output=f"a_{i}")
        )
        osc_steps.append(
            AgentStep(run_id="osc_1", step=i * 2 + 2, agent="agent_b", output=f"b_{i}")
        )
    trace_osc = RunTrace(run_id="osc_1", workflow="iterative_reflection_pipeline", steps=osc_steps)
    res_osc = validator.analyze(trace_osc)
    assert res_osc.skipped is False
    assert any(
        ev.rule_match and ev.rule_match.rule_id == "oscillating_cycle_v1" for ev in res_osc.evidence
    )

    # Case 2: Stagnant identical output across 2 round-trips triggers early oscillation alert
    stagnant_steps = [
        AgentStep(run_id="osc_2", step=1, agent="drafter", output="Same broken draft"),
        AgentStep(run_id="osc_2", step=2, agent="critic", output="Reject: missing data"),
        AgentStep(run_id="osc_2", step=3, agent="drafter", output="Same broken draft"),
        AgentStep(run_id="osc_2", step=4, agent="critic", output="Reject: missing data"),
    ]
    trace_stag = RunTrace(
        run_id="osc_2", workflow="iterative_reflection_pipeline", steps=stagnant_steps
    )
    res_stag = validator.analyze(trace_stag)
    assert res_stag.skipped is False
    assert any(
        ev.rule_match and ev.rule_match.rule_id == "oscillating_cycle_v1"
        for ev in res_stag.evidence
    )


def test_arbiter_p3_wiring_and_linear_zero_regression() -> None:
    """DAG/cycle violations route to P3 WORKFLOW in Arbiter; linear chains keep exact behavior."""
    topo = _parallel_topology()
    res_skip = WorkflowValidator(topology=topo).analyze(
        RunTrace(
            run_id="dag_p3",
            workflow="parallel_analyst_pipeline",
            steps=[
                AgentStep(run_id="dag_p3", step=1, agent="coordinator", output="plan"),
                AgentStep(
                    run_id="dag_p3", step=2, agent="market_analyst", parent_step="1", output="mkt"
                ),
                AgentStep(
                    run_id="dag_p3", step=3, agent="synthesizer", parent_step="2", output="partial"
                ),
            ],
        )
    )
    bundle = Arbiter().run("dag_p3", res_skip.evidence)
    assert bundle.priority_level == PriorityLevel.P3
    assert bundle.primary_cause == FailureCategory.WORKFLOW
    assert bundle.primary_agent == "financial_analyst"

    # Linear chain regression check
    linear_trace = RunTrace(
        run_id="linear_ok",
        workflow="research_report_pipeline",
        steps=[
            AgentStep(run_id="linear_ok", step=1, agent="researcher", output="findings"),
            AgentStep(run_id="linear_ok", step=2, agent="writer", output="report"),
            AgentStep(run_id="linear_ok", step=3, agent="verifier", output="approved"),
        ],
    )
    res_linear = WorkflowValidator().analyze(linear_trace)
    assert res_linear.skipped is False
    assert res_linear.evidence == []
