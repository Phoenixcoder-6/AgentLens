"""
scripts/verify_day75.py — Day 75 True Topological Sort & Cycle Bound Validation Gate
====================================================================================
Phase G: True DAG Traversal, Semantic i18n & Costing

Checks:
  1. Non-Linear Topologies Actively Validated (eliminates skipped=True shortcut).
  2. Kahn's Algorithm Topological Layers & Parallel Fork Sibling-Order Invariance.
  3. Parallel Branch Skip Detection (`skipped_branch_v1` via topology & parent_step).
  4. Join Synchronization Ordering Checks (`wrong_order_v1` on premature join).
  5. Bounded Converging Reflection Loops Pass Cleanly Within `max_iterations`.
  6. Runaway Reflection Loop Detection (`cycle_bound_exceeded_v1` via spans & step counts).
  7. Oscillating Agent Ping-Pong Detection (`oscillating_cycle_v1` on A <-> B & stagnation).
  8. Zero Regressions on Linear Chains & Arbiter P3 Integration.
"""

# ruff: noqa: E402

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyzers.arbiter import Arbiter
from analyzers.detection.workflow_validator import WorkflowValidator, kahn_topological_sort
from config.topology import PipelineTopology
from schema.models import AgentStep, FailureCategory, PriorityLevel, RunTrace
from schema.span import SpanType, TraceSpan


def _diamond_topology() -> PipelineTopology:
    return PipelineTopology(
        agents=[
            {"id": "coordinator", "role": "information_gatherer", "receives_from": []},
            {"id": "branch_a", "role": "information_gatherer", "receives_from": "coordinator"},
            {"id": "branch_b", "role": "information_gatherer", "receives_from": "coordinator"},
            {"id": "joiner", "role": "synthesizer", "receives_from": ["branch_a", "branch_b"]},
        ],
        pipeline_name="diamond_dag_pipeline",
    )


def check_1_nonlinear_not_skipped() -> bool:
    """Check 1: Verify parallel DAGs and reflection loops are actively validated (skipped=False)."""
    print("\n[Check 1/8] Non-Linear Topologies Actively Validated (skipped=False)...")

    validator = WorkflowValidator(topology=_diamond_topology())
    dag_trace = RunTrace(
        run_id="v75_c1_dag",
        workflow="diamond_dag_pipeline",
        steps=[
            AgentStep(run_id="v75_c1_dag", step=1, agent="coordinator", output="plan"),
            AgentStep(run_id="v75_c1_dag", step=2, agent="branch_a", parent_step="1", output="a"),
            AgentStep(run_id="v75_c1_dag", step=3, agent="branch_b", parent_step="1", output="b"),
            AgentStep(run_id="v75_c1_dag", step=4, agent="joiner", parent_step="2,3", output="out"),
        ],
    )
    res_dag = validator.analyze(dag_trace)
    if res_dag.skipped:
        print(f"FAIL: Parallel DAG trace was skipped: {res_dag.skip_reason}")
        return False

    loop_trace = RunTrace(
        run_id="v75_c1_loop",
        workflow="iterative_reflection_pipeline",
        steps=[
            AgentStep(run_id="v75_c1_loop", step=1, agent="drafter", output="v1"),
            AgentStep(run_id="v75_c1_loop", step=2, agent="critic", output="revise"),
            AgentStep(run_id="v75_c1_loop", step=3, agent="drafter", output="v2"),
            AgentStep(run_id="v75_c1_loop", step=4, agent="critic", output="ok"),
        ],
    )
    res_loop = WorkflowValidator().analyze(loop_trace)
    if res_loop.skipped:
        print(f"FAIL: Cyclic reflection trace was skipped: {res_loop.skip_reason}")
        return False

    print("PASS: Both parallel DAG and cyclic reflection topologies are actively validated.")
    return True


def check_2_kahn_topological_and_sibling_order() -> bool:
    """Check 2: Verify Kahn topological layers and sibling branch execution-order invariance."""
    print("\n[Check 2/8] Kahn's Topological Sort & Parallel Fork Order Invariance...")

    topo = _diamond_topology()
    layers = topo.topological_layers()
    if layers != [["coordinator"], ["branch_a", "branch_b"], ["joiner"]]:
        print(f"FAIL: Unexpected Kahn layers: {layers}")
        return False

    # Verify static cycle detection in Kahn's algorithm
    _, has_cycle = kahn_topological_sort(["x", "y"], [("x", "y"), ("y", "x")])
    if not has_cycle:
        print("FAIL: Kahn's algorithm failed to detect static cycle")
        return False

    # Reverse sibling execution order (branch_b before branch_a) must pass cleanly
    validator = WorkflowValidator(topology=topo)
    trace_rev = RunTrace(
        run_id="v75_c2",
        workflow="diamond_dag_pipeline",
        steps=[
            AgentStep(run_id="v75_c2", step=1, agent="coordinator", output="plan"),
            AgentStep(run_id="v75_c2", step=2, agent="branch_b", parent_step="1", output="b"),
            AgentStep(run_id="v75_c2", step=3, agent="branch_a", parent_step="1", output="a"),
            AgentStep(run_id="v75_c2", step=4, agent="joiner", parent_step="2,3", output="merged"),
        ],
    )
    res = validator.analyze(trace_rev)
    if res.evidence:
        print(f"FAIL: Valid parallel sibling order produced false positives: {res.evidence}")
        return False

    print(
        "PASS: Kahn topological sorting validates parallel forks cleanly regardless of sibling order."
    )
    return True


def check_3_parallel_branch_skip_detection() -> bool:
    """Check 3: Verify skipped_branch_v1 fires when a fork branch fails to execute."""
    print("\n[Check 3/8] Parallel Fork Branch Skip Detection (`skipped_branch_v1`)...")

    validator = WorkflowValidator(topology=_diamond_topology())
    trace = RunTrace(
        run_id="v75_c3",
        workflow="diamond_dag_pipeline",
        steps=[
            AgentStep(run_id="v75_c3", step=1, agent="coordinator", output="plan"),
            AgentStep(run_id="v75_c3", step=2, agent="branch_a", parent_step="1", output="a"),
            # branch_b skipped!
            AgentStep(run_id="v75_c3", step=3, agent="joiner", parent_step="2", output="partial"),
        ],
    )
    res = validator.analyze(trace)
    rules = [e.rule_match.rule_id for e in res.evidence if e.rule_match]
    if "skipped_branch_v1" not in rules:
        print(f"FAIL: Expected skipped_branch_v1, got {rules}")
        return False

    print("PASS: Skipped parallel branch detected with `skipped_branch_v1`.")
    return True


def check_4_join_synchronization() -> bool:
    """Check 4: Verify premature join execution before upstream parent triggers `wrong_order_v1`."""
    print("\n[Check 4/8] Join Synchronization Validation (`wrong_order_v1`)...")

    validator = WorkflowValidator(topology=_diamond_topology())
    trace = RunTrace(
        run_id="v75_c4",
        workflow="diamond_dag_pipeline",
        steps=[
            AgentStep(run_id="v75_c4", step=1, agent="coordinator", output="plan"),
            AgentStep(run_id="v75_c4", step=2, agent="branch_a", parent_step="1", output="a"),
            AgentStep(run_id="v75_c4", step=3, agent="joiner", parent_step="2,4", output="early"),
            AgentStep(run_id="v75_c4", step=4, agent="branch_b", parent_step="1", output="late"),
        ],
    )
    res = validator.analyze(trace)
    rules = [e.rule_match.rule_id for e in res.evidence if e.rule_match]
    if "wrong_order_v1" not in rules:
        print(f"FAIL: Expected wrong_order_v1 on premature join, got {rules}")
        return False

    print("PASS: Premature join execution caught by join synchronization check.")
    return True


def check_5_bounded_reflection_passes() -> bool:
    """Check 5: Verify bounded converging reflection loop passes within max_iterations."""
    print("\n[Check 5/8] Bounded Converging Reflection Loop Passes Cleanly...")

    validator = WorkflowValidator(max_iterations=3, max_oscillations=3)
    trace = RunTrace(
        run_id="v75_c5",
        workflow="iterative_reflection_pipeline",
        steps=[
            AgentStep(run_id="v75_c5", step=1, agent="drafter", output="Draft 1"),
            AgentStep(run_id="v75_c5", step=2, agent="critic", output="Add evidence"),
            AgentStep(run_id="v75_c5", step=3, agent="drafter", output="Draft 2 with evidence"),
            AgentStep(run_id="v75_c5", step=4, agent="critic", output="APPROVED"),
        ],
        spans=[
            TraceSpan(
                span_id="s1",
                trace_id="v75_c5",
                name="drafter",
                span_type=SpanType.AGENT,
                iteration_index=0,
            ),
            TraceSpan(
                span_id="s2",
                trace_id="v75_c5",
                parent_span_id="s1",
                name="critic",
                span_type=SpanType.AGENT,
                iteration_index=0,
            ),
            TraceSpan(
                span_id="s3",
                trace_id="v75_c5",
                parent_span_id="s2",
                name="drafter",
                span_type=SpanType.AGENT,
                iteration_index=1,
            ),
            TraceSpan(
                span_id="s4",
                trace_id="v75_c5",
                parent_span_id="s3",
                name="critic",
                span_type=SpanType.AGENT,
                iteration_index=1,
            ),
        ],
    )
    res = validator.analyze(trace)
    if res.evidence:
        print(f"FAIL: Converging reflection loop raised unexpected evidence: {res.evidence}")
        return False

    print("PASS: Converging reflection loop within bounds passes with 0 violations.")
    return True


def check_6_runaway_cycle_bound() -> bool:
    """Check 6: Verify runaway loop exceeding max_iterations fires `cycle_bound_exceeded_v1`."""
    print("\n[Check 6/8] Runaway Reflection Cycle Bound Check (`cycle_bound_exceeded_v1`)...")

    validator = WorkflowValidator(max_iterations=2, max_oscillations=10)
    steps = [
        AgentStep(run_id="v75_c6", step=i + 1, agent="coder", output=f"iter {i}") for i in range(4)
    ]
    spans = [
        TraceSpan(
            span_id=f"s{i}",
            trace_id="v75_c6",
            name="coder",
            span_type=SpanType.AGENT,
            iteration_index=i,
        )
        for i in range(4)
    ]
    res = validator.analyze(
        RunTrace(
            run_id="v75_c6", workflow="iterative_reflection_pipeline", steps=steps, spans=spans
        )
    )
    rules = [e.rule_match.rule_id for e in res.evidence if e.rule_match]
    if "cycle_bound_exceeded_v1" not in rules:
        print(f"FAIL: Expected cycle_bound_exceeded_v1, got {rules}")
        return False

    print("PASS: Runaway reflection loop (iteration_index=3 > max=2) flagged.")
    return True


def check_7_oscillating_cycle_detection() -> bool:
    """Check 7: Verify A <-> B ping-pong oscillation triggers `oscillating_cycle_v1`."""
    print("\n[Check 7/8] Agent Ping-Pong Oscillation Check (`oscillating_cycle_v1`)...")

    validator = WorkflowValidator(max_iterations=10, max_oscillations=3)
    steps = []
    for i in range(3):
        steps.append(AgentStep(run_id="v75_c7", step=i * 2 + 1, agent="agent_a", output=f"a{i}"))
        steps.append(AgentStep(run_id="v75_c7", step=i * 2 + 2, agent="agent_b", output=f"b{i}"))

    res = validator.analyze(
        RunTrace(run_id="v75_c7", workflow="iterative_reflection_pipeline", steps=steps)
    )
    rules = [e.rule_match.rule_id for e in res.evidence if e.rule_match]
    if "oscillating_cycle_v1" not in rules:
        print(f"FAIL: Expected oscillating_cycle_v1, got {rules}")
        return False

    print("PASS: Oscillating A <-> B ping-pong cycle detected cleanly.")
    return True


def check_8_linear_zero_regression_and_arbiter() -> bool:
    """Check 8: Verify zero regressions on linear chains and Arbiter P3 routing."""
    print("\n[Check 8/8] Linear Chain Zero Regression & Arbiter P3 Integration...")

    # Clean linear chain -> 0 violations
    clean = RunTrace(
        run_id="v75_c8_ok",
        workflow="research_report_pipeline",
        steps=[
            AgentStep(run_id="v75_c8_ok", step=1, agent="researcher", output="r"),
            AgentStep(run_id="v75_c8_ok", step=2, agent="writer", output="w"),
            AgentStep(run_id="v75_c8_ok", step=3, agent="verifier", output="v"),
        ],
    )
    if WorkflowValidator().analyze(clean).evidence:
        print("FAIL: Clean linear trace produced unexpected workflow evidence")
        return False

    # Missing step in linear chain -> skipped_step_v1 -> Arbiter P3 WORKFLOW
    missing = RunTrace(
        run_id="v75_c8_miss",
        workflow="research_report_pipeline",
        steps=[
            AgentStep(run_id="v75_c8_miss", step=1, agent="researcher", output="r"),
            AgentStep(run_id="v75_c8_miss", step=2, agent="writer", output="w"),
        ],
    )
    res_miss = WorkflowValidator().analyze(missing)
    bundle = Arbiter().run("v75_c8_miss", res_miss.evidence)
    if (
        bundle.priority_level != PriorityLevel.P3
        or bundle.primary_cause != FailureCategory.WORKFLOW
    ):
        print(
            f"FAIL: Expected P3 WORKFLOW from Arbiter, got {bundle.priority_level} / {bundle.primary_cause}"
        )
        return False

    print("PASS: Linear chain behavior preserved with exact Arbiter P3 routing.")
    return True


def run_all_checks() -> bool:
    print("=" * 80)
    print(" AgentLens Day 75 Verification Gate: True DAG Sort & Cycle Bound Validation")
    print("=" * 80)

    checks = [
        ("Check 1: Non-Linear Validated", check_1_nonlinear_not_skipped),
        ("Check 2: Kahn Sort & Sibling Order", check_2_kahn_topological_and_sibling_order),
        ("Check 3: Skipped Parallel Branch", check_3_parallel_branch_skip_detection),
        ("Check 4: Join Synchronization", check_4_join_synchronization),
        ("Check 5: Bounded Reflection Pass", check_5_bounded_reflection_passes),
        ("Check 6: Runaway Cycle Bound", check_6_runaway_cycle_bound),
        ("Check 7: Oscillating Cycle Check", check_7_oscillating_cycle_detection),
        ("Check 8: Linear Zero Regression", check_8_linear_zero_regression_and_arbiter),
    ]

    all_passed = True
    for name, fn in checks:
        try:
            if not fn():
                all_passed = False
                print(f"--> {name}: FAILED")
                break
        except Exception as exc:
            all_passed = False
            print(f"--> {name}: EXCEPTION: {exc}")
            import traceback

            traceback.print_exc()
            break

    print("\n" + "=" * 80)
    if all_passed:
        print(" [GATE PASS] All 8 Day 75 DAG & Cycle Bound Validation Checks PASSED!")
        print("=" * 80)
        return True
    print(" [GATE FAIL] One or more Day 75 verification checks failed.")
    print("=" * 80)
    return False


if __name__ == "__main__":
    sys.exit(0 if run_all_checks() else 1)
