"""
scripts/verify_day77.py — Day 77 Heterogeneous Costing & Parallel Blast Radius Gate
===================================================================================
Phase G: True DAG Traversal, Semantic i18n & Costing

Checks:
  1. Dynamic Model Pricing Resolution (o1, GPT-4o, Claude 3.5 Sonnet, Llama-3, provider prefixes).
  2. Longest-Prefix Disambiguation (`gpt-4o-mini` vs `gpt-4o`, `o1-mini` vs `o1`).
  3. Multi-Model Heterogeneous Cost Aggregation & Per-Model Breakdown.
  4. Span Attribute Model Extraction (`llm.model_name` & `gen_ai.request.model`).
  5. Directed Graph Reachability (`compute_reachable_downstream`) BFS Isolation.
  6. Step-Based Parallel Fork Isolation (0 wasted cost on unaffected `o1` sibling branch).
  7. Diamond Fork/Join Taint Propagation (join tainted, healthy sibling excluded).
  8. Clean Multi-Model Run Zero Blast Radius & Explicit Uniform Pricing Override Compatibility.
"""

# ruff: noqa: E402

from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyzers.causal import (
    BlastRadiusCalculator,
    TokenPricing,
    compute_reachable_downstream,
)
from schema.models import AgentStep, RunTrace, StepStatus, TokenUsage
from schema.span import SpanType, TraceSpan


def check_1_dynamic_pricing_resolution() -> bool:
    """Check 1: Verify dynamic resolution across major providers and versioned IDs."""
    print("\n[Check 1/8] Dynamic Model Pricing Resolution...")

    checks = [
        ("openai/o1-2024-12-17", "o1", 15.0, 60.0),
        ("gpt-4o-2024-08-06", "gpt-4o", 2.5, 10.0),
        ("anthropic/claude-3-5-sonnet-20241022", "claude-3-5-sonnet", 3.0, 15.0),
        ("groq/llama-3.3-70b-versatile", "llama-3.3-70b", 0.59, 0.79),
    ]
    for raw, expected_name, exp_p, exp_c in checks:
        tp = TokenPricing.resolve_model(raw)
        if (
            tp.model_name != expected_name
            or tp.prompt_cost_per_million != exp_p
            or tp.completion_cost_per_million != exp_c
        ):
            print(f"FAIL: Unexpected resolution for '{raw}': {tp}")
            return False

    print("PASS: Dynamic model pricing resolves provider-prefixed & versioned model IDs.")
    return True


def check_2_prefix_disambiguation() -> bool:
    """Check 2: Verify longest-prefix matching distinguishes mini variants from flagship models."""
    print("\n[Check 2/8] Longest-Prefix Model Disambiguation...")

    mini = TokenPricing.resolve_model("openai/gpt-4o-mini-2024-07-18")
    o1_mini = TokenPricing.resolve_model("o1-mini-2024-09-12")
    if mini.model_name != "gpt-4o-mini" or mini.prompt_cost_per_million != 0.15:
        print(f"FAIL: gpt-4o-mini misclassified: {mini}")
        return False
    if o1_mini.model_name != "o1-mini" or o1_mini.prompt_cost_per_million != 3.0:
        print(f"FAIL: o1-mini misclassified: {o1_mini}")
        return False

    print("PASS: Mini variants cleanly disambiguated from flagship models.")
    return True


def check_3_heterogeneous_cost_aggregation() -> bool:
    """Check 3: Verify exact multi-model USD waste sum across heterogeneous steps."""
    print("\n[Check 3/8] Multi-Model Heterogeneous Cost Aggregation...")

    trace = RunTrace(
        run_id="v77_het",
        workflow="het_wf",
        status=StepStatus.ERROR,
        timestamp=datetime.now(UTC),
        steps=[
            AgentStep(
                run_id="v77_het",
                step=1,
                agent="researcher",
                model="llama-3-8b",
                status=StepStatus.ERROR,
                error="Search failed",
            ),
            AgentStep(
                run_id="v77_het",
                step=2,
                agent="writer",
                model="o1",
                tokens=TokenUsage(prompt=1_000_000, completion=500_000, total=1_500_000),
            ),
            AgentStep(
                run_id="v77_het",
                step=3,
                agent="verifier",
                model="claude-3-5-sonnet",
                tokens=TokenUsage(prompt=1_000_000, completion=200_000, total=1_200_000),
            ),
        ],
    )
    report = BlastRadiusCalculator().calculate(trace)
    if (
        report.pricing_model != "heterogeneous"
        or report.wasted_cost_usd != 51.0
        or report.model_cost_breakdown != {"o1": 45.0, "claude-3-5-sonnet": 6.0}
    ):
        print(f"FAIL: Heterogeneous costing mismatch: {report}")
        return False

    print("PASS: Multi-model cost accurately summed ($45.00 o1 + $6.00 sonnet = $51.00).")
    return True


def check_4_span_attribute_model_extraction() -> bool:
    """Check 4: Verify per-span model metadata extraction from OpenInference / GenAI attributes."""
    print("\n[Check 4/8] Span Metadata Model Cost Extraction...")

    s1 = TraceSpan(
        span_id="s1",
        trace_id="v77_sp",
        name="origin",
        span_type=SpanType.AGENT,
        status=StepStatus.ERROR,
        attributes={"llm.model_name": "gpt-4o-mini"},
    )
    s2 = TraceSpan(
        span_id="s2",
        trace_id="v77_sp",
        parent_span_id="s1",
        name="downstream",
        span_type=SpanType.AGENT,
        status=StepStatus.SUCCESS,
        tokens=TokenUsage(prompt=1_000_000, completion=100_000, total=1_100_000),
        attributes={"gen_ai.request.model": "gpt-4o"},
    )
    report = BlastRadiusCalculator().calculate(
        RunTrace(run_id="v77_sp", workflow="wf", spans=[s1, s2])
    )
    if report.wasted_cost_usd != 3.5 or report.pricing_model != "gpt-4o":
        print(f"FAIL: Span model costing failed: {report}")
        return False

    print("PASS: OpenInference / GenAI span model attributes accurately priced ($3.50).")
    return True


def check_5_directed_reachability() -> bool:
    """Check 5: Verify directed BFS reachability follows only downstream edges."""
    print("\n[Check 5/8] Directed Graph Reachability BFS...")

    edges = [["root", "a"], ["root", "b"], ["a", "a_child"], ["b", "b_child"]]
    reach = compute_reachable_downstream(["a"], edges)
    if reach != {"a_child"}:
        print(f"FAIL: Expected {{'a_child'}}, got {reach}")
        return False

    print("PASS: Directed reachability strictly follows downstream edges from root causes.")
    return True


def check_6_parallel_branch_isolation() -> bool:
    """Check 6: Verify healthy parallel sibling branch (o1) incurs $0.00 wasted cost."""
    print("\n[Check 6/8] Parallel Branch Isolation (Zero Waste on Healthy Sibling)...")

    trace = RunTrace(
        run_id="v77_par",
        workflow="parallel_wf",
        status=StepStatus.ERROR,
        timestamp=datetime.now(UTC),
        steps=[
            AgentStep(run_id="v77_par", step=1, agent="coord", model="gpt-4o-mini"),
            AgentStep(
                run_id="v77_par",
                step=2,
                agent="bad_branch",
                parent_step="1",
                model="llama-3-70b",
                status=StepStatus.ERROR,
            ),
            AgentStep(
                run_id="v77_par",
                step=3,
                agent="healthy_sibling",
                parent_step="1",
                model="o1",
                tokens=TokenUsage(prompt=2_000_000, completion=1_000_000, total=3_000_000),
            ),
            AgentStep(
                run_id="v77_par",
                step=4,
                agent="bad_leaf",
                parent_step="2",
                model="gpt-4o",
                tokens=TokenUsage(prompt=1_000_000, completion=200_000, total=1_200_000),
            ),
        ],
    )
    report = BlastRadiusCalculator().calculate(trace)
    if (
        report.impacted_agents != ["bad_leaf"]
        or report.wasted_cost_usd != 4.5
        or "o1" in report.model_cost_breakdown
    ):
        print(f"FAIL: Parallel sibling was not isolated: {report}")
        return False

    print("PASS: Independent parallel sibling branch suffered 0 blast radius ($0.00 waste).")
    return True


def check_7_diamond_fork_join() -> bool:
    """Check 7: Verify diamond DAG join node IS tainted while healthy sibling stays excluded."""
    print("\n[Check 7/8] Diamond Fork/Join Taint Propagation...")

    trace = RunTrace(
        run_id="v77_dia",
        workflow="diamond_wf",
        status=StepStatus.ERROR,
        timestamp=datetime.now(UTC),
        steps=[
            AgentStep(run_id="v77_dia", step=1, agent="coord", model="gpt-4o-mini"),
            AgentStep(
                run_id="v77_dia",
                step=2,
                agent="fin",
                parent_step="1",
                model="llama-3-70b",
                status=StepStatus.ERROR,
            ),
            AgentStep(
                run_id="v77_dia",
                step=3,
                agent="mkt",
                parent_step="1",
                model="o1",
                tokens=TokenUsage(prompt=1_000_000, completion=500_000, total=1_500_000),
            ),
            AgentStep(
                run_id="v77_dia",
                step=4,
                agent="join_synth",
                parent_step="2,3",
                model="claude-3-5-sonnet",
                tokens=TokenUsage(prompt=1_000_000, completion=200_000, total=1_200_000),
            ),
        ],
    )
    report = BlastRadiusCalculator().calculate(trace)
    if report.impacted_agents != ["join_synth"] or report.wasted_cost_usd != 6.0:
        print(f"FAIL: Diamond fork/join taint propagation mismatch: {report}")
        return False

    print("PASS: Join node accurately tainted ($6.00) while healthy sibling stayed isolated.")
    return True


def check_8_clean_run_and_override_compat() -> bool:
    """Check 8: Verify zero blast radius on clean runs and explicit uniform pricing override."""
    print("\n[Check 8/8] Clean Run Zero Waste & Explicit Uniform Override Compatibility...")

    clean = RunTrace(
        run_id="v77_clean",
        workflow="wf",
        status=StepStatus.SUCCESS,
        steps=[
            AgentStep(
                run_id="v77_clean",
                step=1,
                agent="a",
                model="o1",
                tokens=TokenUsage(prompt=500_000, completion=500_000, total=1_000_000),
            )
        ],
    )
    r_clean = BlastRadiusCalculator().calculate(clean)
    if r_clean.tainted_steps_count != 0 or r_clean.wasted_cost_usd != 0.0:
        print(f"FAIL: Clean run reported non-zero blast radius: {r_clean}")
        return False

    # Explicit override must take precedence over step.model
    err_trace = RunTrace(
        run_id="v77_ov",
        workflow="wf",
        status=StepStatus.ERROR,
        steps=[
            AgentStep(run_id="v77_ov", step=1, agent="a", status=StepStatus.ERROR),
            AgentStep(
                run_id="v77_ov",
                step=2,
                agent="b",
                model="o1",
                tokens=TokenUsage(prompt=1_000_000, completion=500_000, total=1_500_000),
            ),
        ],
    )
    r_ov = BlastRadiusCalculator().calculate(err_trace, pricing=TokenPricing.get_preset("gpt-4o"))
    if r_ov.pricing_model != "gpt-4o" or r_ov.wasted_cost_usd != 7.5:
        print(f"FAIL: Explicit uniform pricing override failed: {r_ov}")
        return False

    print("PASS: Clean run yields $0.00 waste and explicit pricing override remains compatible.")
    return True


def run_all_checks() -> bool:
    print("=" * 80)
    print(" AgentLens Day 77 Verification Gate: Heterogeneous Costing & Parallel Blast Radius")
    print("=" * 80)

    checks = [
        ("Check 1: Dynamic Pricing Resolution", check_1_dynamic_pricing_resolution),
        ("Check 2: Prefix Disambiguation", check_2_prefix_disambiguation),
        ("Check 3: Heterogeneous Aggregation", check_3_heterogeneous_cost_aggregation),
        ("Check 4: Span Model Extraction", check_4_span_attribute_model_extraction),
        ("Check 5: Directed Reachability", check_5_directed_reachability),
        ("Check 6: Parallel Branch Isolation", check_6_parallel_branch_isolation),
        ("Check 7: Diamond Fork/Join", check_7_diamond_fork_join),
        ("Check 8: Clean Run & Override Compat", check_8_clean_run_and_override_compat),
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
        print(" [GATE PASS] All 8 Day 77 Heterogeneous Costing & Parallel Isolation Checks PASSED!")
        print("=" * 80)
        return True
    print(" [GATE FAIL] One or more Day 77 verification checks failed.")
    print("=" * 80)
    return False


if __name__ == "__main__":
    sys.exit(0 if run_all_checks() else 1)
