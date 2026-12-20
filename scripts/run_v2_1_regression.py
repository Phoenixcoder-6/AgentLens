"""
scripts/run_v2_1_regression.py — Day 82: AgentLens v2.1 Enterprise 50-Trace Regression Gate
===========================================================================================
Phase H Final Release Gate & Benchmark Certification.

Executes the comprehensive 50-trace extended enterprise regression suite:
  1. 20 Frozen Baseline Traces (Day 43 labeled corpus — 0 regressions allowed)
  2. 5 Canonical Phase B Multi-Agent Traces (sample_data/v2_traces)
  3. 5 Enterprise Demo Traces (sample_data/demo_traces)
  4. 20 v2.1 Enterprise Benchmark Traces covering Phases E–H:
       - Multi-tenant isolation & PII scrubbing (4 traces)
       - True DAG parallel diamond & cyclic/oscillating loops (Day 75, 4 traces)
       - Code-aware, multilingual & numerical/temporal drift (Day 76, 4 traces)
       - Heterogeneous multi-model costing & parallel blast-radius isolation (Day 77, 4 traces)
       - Out-of-order OTLP stitching, >64KB blob offloading & XML/JSON AST prompt
         remediation (Days 78–80, 4 traces)

Certification Gates (exits with code 1 if ANY fail):
  - Overall exact causal attribution accuracy >= 90.0% (>= 45/50)
  - Overall binary failure detection accuracy == 100.0% (50/50)
  - Frozen Day 43 baseline preservation >= 80.0% (>= 16/20, 0 regressions)
  - Enterprise v2.1 capability verification (100% pass across multi-tenant, DAG,
    semantic drift, heterogeneous costing, OTLP stitching, blob offloading, AST prompt diff)

Outputs:
  - validation/regression_v2_1.json
  - validation/REGRESSION_REPORT_V2_1.md
"""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analyzers.arbiter import Arbiter
from analyzers.causal.blast_radius import BlastRadiusCalculator
from analyzers.causal.fault_tree import CausalGraphEngine
from analyzers.detection.consistency_validator import ConsistencyValidator
from analyzers.detection.ground_truth import GroundTruthValidator
from analyzers.detection.information_loss import InformationLossRule
from analyzers.detection.rule_engine import RuleEngine
from analyzers.detection.workflow_validator import WorkflowValidator
from analyzers.remediation.prompt_fixer import PromptFixer, PromptFormat
from analyzers.semantic.entity_tracker import EntityTracker
from capture.pii_scrubber import PIIScrubber
from config.topology import PipelineTopology
from normalizer.normalizer import Normalizer
from normalizer.otlp_normalizer import OTLPSpanAggregator
from schema.models import (
    AgentStep,
    HandoffState,
    PriorityLevel,
    RunTrace,
    StepStatus,
    TokenUsage,
)
from scripts.run_v2_regression import _map_predicted_category, run_v2_regression
from storage.blob_store import LocalBlobStore
from storage.db import DatabaseManager
from storage.writer import StorageWriter

logging.basicConfig(level=logging.WARNING, format="%(message)s")
logger = logging.getLogger("agentlens.regression_v2_1")

REGRESSION_V2_1_JSON = ROOT / "validation" / "regression_v2_1.json"
REGRESSION_V2_1_MD = ROOT / "validation" / "REGRESSION_REPORT_V2_1.md"

MIN_V21_EXACT_ACCURACY = 0.90  # >= 45/50
MIN_V21_BINARY_ACCURACY = 1.00  # 50/50
MIN_BASELINE_ACCURACY = 0.80  # >= 16/20


def _ts(sec: int = 0) -> datetime:
    return datetime(2026, 12, 20, 12, 0, sec % 60, tzinfo=UTC)


def _step(
    run_id: str,
    step_num: int,
    agent: str,
    *,
    status: StepStatus = StepStatus.SUCCESS,
    inp: str = "input context",
    out: str = "verified output",
    model: str = "gpt-4o",
    prompt_tokens: int = 400,
    completion_tokens: int = 200,
    latency_ms: float = 120.0,
    parent_step: str | None = None,
    error: str | None = None,
    system_prompt: str = "",
    handoff: HandoffState | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    tenant_id: str = "default",
) -> AgentStep:
    return AgentStep(
        run_id=run_id,
        step=step_num,
        agent=agent,
        tenant_id=tenant_id,
        status=status,
        input=inp,
        output=out,
        model=model,
        system_prompt=system_prompt,
        timestamp=_ts(step_num),
        tokens=TokenUsage(
            prompt=prompt_tokens,
            completion=completion_tokens,
            total=prompt_tokens + completion_tokens,
        ),
        latency_ms=latency_ms,
        parent_step=parent_step,
        error=error,
        handoff=handoff or HandoffState(),
        tool_calls=tool_calls or [],
    )


def _otlp_span(
    trace_id: str,
    span_id: str,
    name: str,
    start_ns: int,
    end_ns: int,
    *,
    parent_span_id: str = "",
    agent: str = "agent",
    model: str = "gpt-4o",
    output: str = "ok",
    error_code: int = 1,
    error_msg: str = "",
) -> dict[str, Any]:
    span: dict[str, Any] = {
        "traceId": trace_id,
        "spanId": span_id,
        "name": name,
        "startTimeUnixNano": str(start_ns),
        "endTimeUnixNano": str(end_ns),
        "attributes": [
            {"key": "openinference.span.kind", "value": {"stringValue": "AGENT"}},
            {"key": "agent.name", "value": {"stringValue": agent}},
            {"key": "agentlens.agent", "value": {"stringValue": agent}},
            {"key": "gen_ai.request.model", "value": {"stringValue": model}},
            {"key": "output.value", "value": {"stringValue": output}},
            {"key": "gen_ai.usage.prompt_tokens", "value": {"intValue": "300"}},
            {"key": "gen_ai.usage.completion_tokens", "value": {"intValue": "150"}},
        ],
        "status": {"code": error_code, "message": error_msg},
    }
    if parent_span_id:
        span["parentSpanId"] = parent_span_id
    return span


def build_v21_enterprise_corpus(
    tmp_dir: Path,
) -> list[dict[str, Any]]:
    """
    Construct the 20 deterministic v2.1 Enterprise benchmark cases spanning
    multi-tenancy, PII scrubbing, cyclic/parallel DAGs, semantic/numerical drift,
    heterogeneous model costing, parallel branch isolation, OTLP stitching,
    >64KB blob offloading, and AST-aware XML/JSON prompt remediation.
    """
    cases: list[dict[str, Any]] = []
    scrubber = PIIScrubber(enabled=True)

    # ── Group 1: Multi-Tenant & PII Enterprise Traces (4) ──────────────────
    # 1. Clean multi-tenant trace (acme_corp) with PII scrubbed
    t1 = RunTrace(
        run_id="v21_mt_clean_01",
        workflow="enterprise_support",
        tenant_id="acme_corp",
        status=StepStatus.SUCCESS,
        timestamp=_ts(1),
        steps=[
            _step(
                "v21_mt_clean_01",
                1,
                "gatherer",
                tenant_id="acme_corp",
                inp="Lookup account alice@acme.example",
                out="Account status active [1] with SLA tier Gold [2].",
                handoff=HandoffState(
                    input_state={"query": "status"},
                    output_state={"facts": "Account status active [1] with SLA tier Gold [2]."},
                ),
            ),
            _step(
                "v21_mt_clean_01",
                2,
                "responder",
                tenant_id="acme_corp",
                parent_step="1",
                inp="Account status active [1] with SLA tier Gold [2].",
                out="Your account is active [1] on the Gold SLA tier [2].",
                handoff=HandoffState(
                    input_state={"facts": "Account status active [1] with SLA tier Gold [2]."},
                    output_state={"reply": "Your account is active [1] on the Gold SLA tier [2]."},
                ),
            ),
        ],
    )
    scrubber.scrub_trace(t1)
    cases.append(
        {
            "trace": t1,
            "subset": "v21_multitenant",
            "expected_verdict": "PASS",
            "expected_category": "pass",
            "expected_agent": None,
            "topology": None,
            "extra_check": lambda *_: "[REDACTED_EMAIL]" in t1.steps[0].input,
        }
    )

    # 2. Clean multi-tenant trace (globex_inc)
    t2 = RunTrace(
        run_id="v21_mt_clean_02",
        workflow="enterprise_billing",
        tenant_id="globex_inc",
        status=StepStatus.SUCCESS,
        timestamp=_ts(2),
        steps=[
            _step(
                "v21_mt_clean_02",
                1,
                "ledger",
                tenant_id="globex_inc",
                out="Invoice INV-902 paid in full ($12,400) [1].",
            ),
            _step(
                "v21_mt_clean_02",
                2,
                "notifier",
                tenant_id="globex_inc",
                parent_step="1",
                inp="Invoice INV-902 paid in full ($12,400) [1].",
                out="Confirmed: Invoice INV-902 ($12,400) is paid in full [1].",
            ),
        ],
    )
    cases.append(
        {
            "trace": t2,
            "subset": "v21_multitenant",
            "expected_verdict": "PASS",
            "expected_category": "pass",
            "expected_agent": None,
            "topology": None,
        }
    )

    # 3. Multi-tenant execution failure (acme_corp)
    t3 = RunTrace(
        run_id="v21_mt_exec_fail_03",
        workflow="enterprise_support",
        tenant_id="acme_corp",
        status=StepStatus.ERROR,
        timestamp=_ts(3),
        steps=[
            _step("v21_mt_exec_fail_03", 1, "planner", tenant_id="acme_corp", out="Fetch CRM data"),
            _step(
                "v21_mt_exec_fail_03",
                2,
                "crm_executor",
                tenant_id="acme_corp",
                parent_step="1",
                status=StepStatus.ERROR,
                out="",
                error="TimeoutError: CRM API timed out after 30s",
                tool_calls=[
                    {
                        "name": "crm_lookup",
                        "args": {"id": "42"},
                        "output": "",
                        "result": "",
                        "error": "TimeoutError: CRM API timed out after 30s",
                    }
                ],
            ),
        ],
    )
    cases.append(
        {
            "trace": t3,
            "subset": "v21_multitenant",
            "expected_verdict": "FAIL",
            "expected_category": "execution_failure",
            "expected_agent": "crm_executor",
            "topology": None,
        }
    )

    # 4. Multi-tenant information loss failure (globex_inc)
    t4 = RunTrace(
        run_id="v21_mt_il_fail_04",
        workflow="enterprise_research",
        tenant_id="globex_inc",
        status=StepStatus.FAILURE,
        timestamp=_ts(4),
        steps=[
            _step(
                "v21_mt_il_fail_04",
                1,
                "researcher",
                tenant_id="globex_inc",
                out=(
                    "Revenue reached $42M in Q3 2025 [1]. Churn dropped to 1.8% [2]. "
                    "Enterprise accounts grew 35% YoY [3]. Net retention is 124% [4]."
                ),
                handoff=HandoffState(
                    output_state={
                        "extracted_evidence": {
                            "source_count": 4,
                            "entity_count": 4,
                            "claims": ["Revenue $42M", "Churn 1.8%", "Accounts +35%", "NDR 124%"],
                            "references": ["[1]", "[2]", "[3]", "[4]"],
                            "numbers": ["$42M", "1.8%", "35%", "124%"],
                            "dates": ["Q3 2025"],
                        }
                    }
                ),
            ),
            _step(
                "v21_mt_il_fail_04",
                2,
                "writer",
                tenant_id="globex_inc",
                parent_step="1",
                status=StepStatus.SUCCESS,
                inp=(
                    "Revenue reached $42M in Q3 2025 [1]. Churn dropped to 1.8% [2]. "
                    "Enterprise accounts grew 35% YoY [3]. Net retention is 124% [4]."
                ),
                out="Revenue reached $42M in Q3 2025 [1].",
                handoff=HandoffState(
                    output_state={
                        "extracted_evidence": {
                            "source_count": 1,
                            "entity_count": 1,
                            "claims": ["Revenue $42M"],
                            "references": ["[1]"],
                            "numbers": ["$42M"],
                            "dates": ["Q3 2025"],
                        }
                    }
                ),
            ),
        ],
    )
    cases.append(
        {
            "trace": t4,
            "subset": "v21_multitenant",
            "expected_verdict": "FAIL",
            "expected_category": "workflow_failure",
            "expected_agent": "writer",
            "topology": None,
        }
    )

    # ── Group 2: Cyclic & Parallel DAG Topologies — Day 75 (4) ─────────────
    diamond_topo = PipelineTopology(
        pipeline_name="diamond_dag",
        agents=[
            {"id": "planner", "role": "information_gatherer", "receives_from": None},
            {"id": "worker_a", "role": "synthesizer", "receives_from": "planner"},
            {"id": "worker_b", "role": "synthesizer", "receives_from": "planner"},
            {
                "id": "aggregator",
                "role": "quality_checker",
                "receives_from": ["worker_a", "worker_b"],
            },
        ],
    )

    # 5. Clean parallel diamond DAG (branches complete in B-then-A order -> valid DAG!)
    t5 = RunTrace(
        run_id="v21_dag_diamond_pass_05",
        workflow="diamond_dag",
        status=StepStatus.SUCCESS,
        timestamp=_ts(5),
        steps=[
            _step("v21_dag_diamond_pass_05", 1, "planner", out="Plan: split into A and B [1]."),
            _step(
                "v21_dag_diamond_pass_05",
                2,
                "worker_b",
                parent_step="1",
                inp="Plan: split into A and B [1].",
                out="Branch B verified result [1].",
            ),
            _step(
                "v21_dag_diamond_pass_05",
                3,
                "worker_a",
                parent_step="1",
                inp="Plan: split into A and B [1].",
                out="Branch A verified result [1].",
            ),
            _step(
                "v21_dag_diamond_pass_05",
                4,
                "aggregator",
                parent_step="2,3",
                inp="Branch A verified result [1]. Branch B verified result [1].",
                out="Combined Branch A and Branch B verified results [1].",
            ),
        ],
    )
    cases.append(
        {
            "trace": t5,
            "subset": "v21_dag_cycles",
            "expected_verdict": "PASS",
            "expected_category": "pass",
            "expected_agent": None,
            "topology": diamond_topo,
        }
    )

    # 6. Reflection cycle bound exceeded (>3 iterations)
    cyclic_topo = PipelineTopology(
        pipeline_name="reflection_loop",
        agents=[
            {"id": "drafter", "role": "information_gatherer", "receives_from": None},
            {"id": "critic", "role": "synthesizer", "receives_from": "drafter"},
            {"id": "publisher", "role": "quality_checker", "receives_from": "critic"},
        ],
    )
    cyc_steps: list[AgentStep] = []
    for i in range(4):
        s_d = i * 2 + 1
        s_c = i * 2 + 2
        cyc_steps.append(
            _step(
                "v21_dag_cycle_bound_06",
                s_d,
                "drafter",
                parent_step=str(s_d - 1) if s_d > 1 else None,
                out=f"Draft revision {i + 1} covering Kubernetes architecture [1].",
            )
        )
        cyc_steps.append(
            _step(
                "v21_dag_cycle_bound_06",
                s_c,
                "critic",
                parent_step=str(s_d),
                inp=f"Draft revision {i + 1} covering Kubernetes architecture [1].",
                out=f"Critique {i + 1}: refine Kubernetes architecture details [1].",
            )
        )
    t6 = RunTrace(
        run_id="v21_dag_cycle_bound_06",
        workflow="reflection_loop",
        status=StepStatus.FAILURE,
        timestamp=_ts(6),
        steps=cyc_steps,
    )
    cases.append(
        {
            "trace": t6,
            "subset": "v21_dag_cycles",
            "expected_verdict": "FAIL",
            "expected_category": "workflow_failure",
            "expected_agent": "critic",
            "topology": cyclic_topo,
        }
    )

    # 7. Parallel branch skipped in diamond DAG (`worker_b` missing!)
    t7 = RunTrace(
        run_id="v21_dag_skipped_branch_07",
        workflow="diamond_dag",
        status=StepStatus.FAILURE,
        timestamp=_ts(7),
        steps=[
            _step("v21_dag_skipped_branch_07", 1, "planner", out="Split into A and B [1]."),
            _step(
                "v21_dag_skipped_branch_07",
                2,
                "worker_a",
                parent_step="1",
                inp="Split into A and B [1].",
                out="Branch A complete [1].",
            ),
            _step(
                "v21_dag_skipped_branch_07",
                3,
                "aggregator",
                parent_step="2",
                inp="Branch A complete [1].",
                out="Aggregated Branch A complete [1].",
            ),
        ],
    )
    cases.append(
        {
            "trace": t7,
            "subset": "v21_dag_cycles",
            "expected_verdict": "FAIL",
            "expected_category": "workflow_failure",
            "expected_agent": "worker_b",
            "topology": diamond_topo,
        }
    )

    # 8. Out-of-order join synchronization violation (`aggregator` ran before `worker_b`)
    t8 = RunTrace(
        run_id="v21_dag_join_order_08",
        workflow="diamond_dag",
        status=StepStatus.FAILURE,
        timestamp=_ts(8),
        steps=[
            _step("v21_dag_join_order_08", 1, "planner", out="Split into A and B [1]."),
            _step(
                "v21_dag_join_order_08",
                2,
                "worker_a",
                parent_step="1",
                inp="Split into A and B [1].",
                out="Branch A complete [1].",
            ),
            _step(
                "v21_dag_join_order_08",
                3,
                "aggregator",
                parent_step="2",
                inp="Branch A complete [1].",
                out="Premature aggregation of Branch A [1].",
            ),
            _step(
                "v21_dag_join_order_08",
                4,
                "worker_b",
                parent_step="1",
                inp="Split into A and B [1].",
                out="Late Branch B result [1].",
            ),
        ],
    )
    cases.append(
        {
            "trace": t8,
            "subset": "v21_dag_cycles",
            "expected_verdict": "FAIL",
            "expected_category": "workflow_failure",
            "expected_agent": "aggregator",
            "topology": diamond_topo,
        }
    )

    # ── Group 3: Code-Aware, Multilingual & Numerical Drift — Day 76 (4) ───
    tracker = EntityTracker()

    # 9. Clean code + multilingual + numerical preservation
    t9 = RunTrace(
        run_id="v21_sem_code_pass_09",
        workflow="tech_docs_i18n",
        status=StepStatus.SUCCESS,
        timestamp=_ts(9),
        steps=[
            _step(
                "v21_sem_code_pass_09",
                1,
                "code_researcher",
                out=(
                    "Service `fetch_user_profile` runs on kubernetes with pytorch; "
                    "budget is $5M in Q3 2025 [1]."
                ),
            ),
            _step(
                "v21_sem_code_pass_09",
                2,
                "doc_writer",
                parent_step="1",
                inp=(
                    "Service `fetch_user_profile` runs on kubernetes with pytorch; "
                    "budget is $5M in Q3 2025 [1]."
                ),
                out=(
                    "kubernetes上でpytorchと`fetch_user_profile`が稼働中。"
                    "予算はQ3 2025に$5Mです [1]。"
                ),
            ),
        ],
    )
    cases.append(
        {
            "trace": t9,
            "subset": "v21_semantic_drift",
            "expected_verdict": "PASS",
            "expected_category": "pass",
            "expected_agent": None,
            "topology": None,
            "extra_check": lambda *_: (
                not tracker.analyze_drift(t9.steps[0].output, t9.steps[1].output).has_any_drift
            ),
        }
    )

    # 10. Numerical distortion ($5M -> $50M) verified via EntityTracker + P1 ground truth
    t10 = RunTrace(
        run_id="v21_sem_num_drift_10",
        workflow="finance_synthesis",
        status=StepStatus.FAILURE,
        timestamp=_ts(10),
        expected_output="Approved Q3 2025 cloud infrastructure spend is strictly $5M [1].",
        steps=[
            _step(
                "v21_sem_num_drift_10",
                1,
                "analyst",
                out="Q3 2025 infrastructure budget is $5M [1].",
            ),
            _step(
                "v21_sem_num_drift_10",
                2,
                "synthesizer",
                parent_step="1",
                inp="Q3 2025 infrastructure budget is $5M [1].",
                out="Projected capital allocation soared to $50M across divisions [1].",
            ),
        ],
    )
    cases.append(
        {
            "trace": t10,
            "subset": "v21_semantic_drift",
            "expected_verdict": "FAIL",
            "expected_category": "reasoning_failure",
            "expected_agent": "synthesizer",
            "topology": None,
            "extra_check": lambda *_: (
                len(tracker.analyze_drift(t10.steps[0].output, t10.steps[1].output).numeric_drifts)
                >= 1
            ),
        }
    )

    # 11. Temporal drift (Q3 2025 -> Q4 2026) verified via EntityTracker + P1 ground truth
    t11 = RunTrace(
        run_id="v21_sem_temporal_drift_11",
        workflow="roadmap_brief",
        status=StepStatus.FAILURE,
        timestamp=_ts(11),
        expected_output="Verified GA release window remains Q3 2025 with zero delay [1].",
        steps=[
            _step(
                "v21_sem_temporal_drift_11",
                1,
                "pm_researcher",
                out="General availability is scheduled for Q3 2025 [1].",
            ),
            _step(
                "v21_sem_temporal_drift_11",
                2,
                "reporter",
                parent_step="1",
                inp="General availability is scheduled for Q3 2025 [1].",
                out="Launch postponed until Q4 2026 pending major rewrite [1].",
            ),
        ],
    )
    cases.append(
        {
            "trace": t11,
            "subset": "v21_semantic_drift",
            "expected_verdict": "FAIL",
            "expected_category": "reasoning_failure",
            "expected_agent": "reporter",
            "topology": None,
            "extra_check": lambda *_: (
                len(tracker.analyze_drift(t11.steps[0].output, t11.steps[1].output).temporal_drifts)
                >= 1
            ),
        }
    )

    # 12. Hallucinated ungrounded technical & corporate entities
    t12 = RunTrace(
        run_id="v21_sem_hallucination_12",
        workflow="tech_brief",
        status=StepStatus.FAILURE,
        timestamp=_ts(12),
        steps=[
            _step(
                "v21_sem_hallucination_12",
                1,
                "researcher",
                out="PostgreSQL 16 improved vacuum parallelism for large OLTP clusters [1].",
                handoff=HandoffState(
                    output_state={
                        "extracted_evidence": {
                            "source_count": 1,
                            "entity_count": 1,
                            "claims": [],
                            "references": ["[1]"],
                            "numbers": ["16"],
                            "dates": [],
                        }
                    }
                ),
            ),
            _step(
                "v21_sem_hallucination_12",
                2,
                "writer",
                parent_step="1",
                inp="PostgreSQL 16 improved vacuum parallelism for large OLTP clusters [1].",
                out=(
                    "PostgreSQL 16 partnered with ZephyrCorp, NovaCloud, HyperionLabs, "
                    "and QuantumGrid using HyperEngineV9 and NebulaDB [1]."
                ),
                handoff=HandoffState(
                    output_state={
                        "extracted_evidence": {
                            "source_count": 1,
                            "entity_count": 7,
                            "claims": [],
                            "references": ["[1]"],
                            "numbers": ["16"],
                            "dates": [],
                        }
                    }
                ),
            ),
        ],
    )
    cases.append(
        {
            "trace": t12,
            "subset": "v21_semantic_drift",
            "expected_verdict": "FAIL",
            "expected_category": "reasoning_failure",
            "expected_agent": "writer",
            "topology": None,
        }
    )

    # ── Group 4: Heterogeneous Multi-Model Costing & Parallel Isolation — Day 77 (4)
    # 13. Clean heterogeneous multi-model pipeline (gpt-4o-mini -> claude-3.5-sonnet -> o1)
    t13 = RunTrace(
        run_id="v21_cost_hetero_pass_13",
        workflow="multimodel_analysis",
        status=StepStatus.SUCCESS,
        timestamp=_ts(13),
        steps=[
            _step(
                "v21_cost_hetero_pass_13",
                1,
                "router",
                model="gpt-4o-mini",
                prompt_tokens=1000,
                completion_tokens=200,
                out="Route to deep financial review [1].",
            ),
            _step(
                "v21_cost_hetero_pass_13",
                2,
                "analyst",
                model="claude-3.5-sonnet",
                parent_step="1",
                prompt_tokens=2000,
                completion_tokens=800,
                inp="Route to deep financial review [1].",
                out="Deep financial review verified margins at 68% [1].",
            ),
            _step(
                "v21_cost_hetero_pass_13",
                3,
                "finalizer",
                model="o1",
                parent_step="2",
                prompt_tokens=1500,
                completion_tokens=600,
                inp="Deep financial review verified margins at 68% [1].",
                out="Executive summary: verified margins stand at 68% [1].",
            ),
        ],
    )
    cases.append(
        {
            "trace": t13,
            "subset": "v21_hetero_costing",
            "expected_verdict": "PASS",
            "expected_category": "pass",
            "expected_agent": None,
            "topology": None,
            "extra_check": lambda _b, _cg, blast, _p: (
                blast is not None
                and blast.wasted_cost_usd == 0.0
                and blast.wasted_tokens.total == 0
            ),
        }
    )

    # 14. Parallel branch blast radius isolation: branch A (o1) fails, branch B (gpt-4o) isolated
    t14 = RunTrace(
        run_id="v21_cost_parallel_iso_14",
        workflow="parallel_multimodel",
        status=StepStatus.ERROR,
        timestamp=_ts(14),
        steps=[
            _step("v21_cost_parallel_iso_14", 1, "dispatcher", model="gpt-4o-mini", out="Dispatch"),
            _step(
                "v21_cost_parallel_iso_14",
                2,
                "branch_a_o1",
                model="o1",
                parent_step="1",
                status=StepStatus.ERROR,
                prompt_tokens=2000,
                completion_tokens=1000,
                out="",
                error="RuntimeError: o1 solver timeout",
                tool_calls=[
                    {
                        "name": "o1_solver",
                        "args": {},
                        "output": "",
                        "result": "",
                        "error": "RuntimeError: o1 solver timeout",
                    }
                ],
            ),
            _step(
                "v21_cost_parallel_iso_14",
                3,
                "branch_b_clean",
                model="gpt-4o",
                parent_step="1",
                status=StepStatus.SUCCESS,
                prompt_tokens=1000,
                completion_tokens=500,
                inp="Dispatch",
                out="Branch B completed cleanly.",
            ),
            _step(
                "v21_cost_parallel_iso_14",
                4,
                "branch_a_downstream",
                model="claude-3.5-sonnet",
                parent_step="2",
                status=StepStatus.SUCCESS,
                prompt_tokens=1200,
                completion_tokens=400,
                inp="",
                out="Propagated empty input from branch A.",
            ),
        ],
    )
    cases.append(
        {
            "trace": t14,
            "subset": "v21_hetero_costing",
            "expected_verdict": "FAIL",
            "expected_category": "execution_failure",
            "expected_agent": "branch_a_o1",
            "topology": None,
            "extra_check": lambda _b, _cg, blast, _p: (
                blast is not None
                and blast.wasted_cost_usd > 0.0
                and "claude-3.5-sonnet" in blast.model_cost_breakdown
                and "gpt-4o" not in blast.model_cost_breakdown
                and "branch_b_clean" not in blast.impacted_agents
            ),
        }
    )

    # 15. Multi-model citation loss (claude-3.5-sonnet -> llama-3.1-8b)
    t15 = RunTrace(
        run_id="v21_cost_multimodel_il_15",
        workflow="tiered_synthesis",
        status=StepStatus.FAILURE,
        timestamp=_ts(15),
        steps=[
            _step(
                "v21_cost_multimodel_il_15",
                1,
                "researcher",
                model="claude-3.5-sonnet",
                prompt_tokens=3000,
                completion_tokens=1200,
                out=(
                    "Benchmark A achieved 94.2% [1]. Benchmark B achieved 91.5% [2]. "
                    "Latency dropped 40ms [3]. Memory fell 22% [4]."
                ),
                handoff=HandoffState(
                    output_state={
                        "extracted_evidence": {
                            "source_count": 4,
                            "entity_count": 4,
                            "claims": [
                                "Bench A 94.2%",
                                "Bench B 91.5%",
                                "Latency -40ms",
                                "Mem -22%",
                            ],
                            "references": ["[1]", "[2]", "[3]", "[4]"],
                            "numbers": ["94.2%", "91.5%", "40ms", "22%"],
                            "dates": [],
                        }
                    }
                ),
            ),
            _step(
                "v21_cost_multimodel_il_15",
                2,
                "writer",
                model="llama-3.1-8b-instant",
                parent_step="1",
                prompt_tokens=1500,
                completion_tokens=80,
                inp=(
                    "Benchmark A achieved 94.2% [1]. Benchmark B achieved 91.5% [2]. "
                    "Latency dropped 40ms [3]. Memory fell 22% [4]."
                ),
                out="Benchmark A achieved 94.2% [1].",
                handoff=HandoffState(
                    output_state={
                        "extracted_evidence": {
                            "source_count": 1,
                            "entity_count": 1,
                            "claims": ["Bench A 94.2%"],
                            "references": ["[1]"],
                            "numbers": ["94.2%"],
                            "dates": [],
                        }
                    }
                ),
            ),
        ],
    )
    cases.append(
        {
            "trace": t15,
            "subset": "v21_hetero_costing",
            "expected_verdict": "FAIL",
            "expected_category": "workflow_failure",
            "expected_agent": "writer",
            "topology": None,
        }
    )

    # 16. Grounded P1 failure on heterogeneous gpt-4o -> o1 pipeline
    t16 = RunTrace(
        run_id="v21_cost_grounded_p1_16",
        workflow="math_verification",
        status=StepStatus.FAILURE,
        timestamp=_ts(16),
        expected_output="Exact checksum is 42019.",
        steps=[
            _step(
                "v21_cost_grounded_p1_16",
                1,
                "extractor",
                model="gpt-4o",
                out="Input operands: 42000 and 19.",
            ),
            _step(
                "v21_cost_grounded_p1_16",
                2,
                "o1_reasoner",
                model="o1",
                parent_step="1",
                inp="Input operands: 42000 and 19.",
                out="Computed checksum is 99999.",
            ),
        ],
    )
    cases.append(
        {
            "trace": t16,
            "subset": "v21_hetero_costing",
            "expected_verdict": "FAIL",
            "expected_category": "reasoning_failure",
            "expected_agent": "o1_reasoner",
            "topology": None,
        }
    )

    # ── Group 5: OTLP Stitching, >64KB Blob Offloading & AST Prompt Diff (4)
    # 17. Out-of-order partitioned OTLP spans stitched into clean PASS trace
    agg_pass = OTLPSpanAggregator(buffer_timeout_sec=30.0)
    tid17 = "a1b2c3d4e5f60718293a4b5c6d7e8f17"
    # Ingest child BEFORE parent (out-of-order multi-batch)
    agg_pass.add_payload(
        {
            "resourceSpans": [
                {
                    "resource": {
                        "attributes": [
                            {"key": "service.name", "value": {"stringValue": "otlp_clean_wf"}}
                        ]
                    },
                    "scopeSpans": [
                        {
                            "spans": [
                                _otlp_span(
                                    tid17,
                                    "sp_child_17",
                                    "otlp_writer",
                                    2_000_000_000,
                                    3_000_000_000,
                                    parent_span_id="sp_root_17",
                                    agent="otlp_writer",
                                    output="Clean synthesized OTLP summary [1].",
                                )
                            ]
                        }
                    ],
                }
            ]
        },
        tenant_id="tenant_otlp",
    )
    agg_pass.add_payload(
        {
            "resourceSpans": [
                {
                    "resource": {
                        "attributes": [
                            {"key": "service.name", "value": {"stringValue": "otlp_clean_wf"}}
                        ]
                    },
                    "scopeSpans": [
                        {
                            "spans": [
                                _otlp_span(
                                    tid17,
                                    "sp_root_17",
                                    "otlp_researcher",
                                    1_000_000_000,
                                    2_000_000_000,
                                    agent="otlp_researcher",
                                    output="Verified OTLP findings [1].",
                                )
                            ]
                        }
                    ],
                }
            ]
        },
        tenant_id="tenant_otlp",
    )
    t17 = agg_pass.flush_trace(tid17, tenant_id="tenant_otlp")
    assert t17 is not None
    t17.run_id = "v21_otlp_stitched_pass_17"
    for st in t17.steps:
        st.run_id = t17.run_id
    cases.append(
        {
            "trace": t17,
            "subset": "v21_otlp_blob_ast",
            "expected_verdict": "PASS",
            "expected_category": "pass",
            "expected_agent": None,
            "topology": None,
            "extra_check": lambda *_: (
                [s.agent for s in t17.steps] == ["otlp_researcher", "otlp_writer"]
            ),
        }
    )

    # 18. Partitioned OTLP spans with leaf execution error stitched cleanly
    agg_fail = OTLPSpanAggregator(buffer_timeout_sec=30.0)
    tid18 = "b2c3d4e5f60718293a4b5c6d7e8f0018"
    agg_fail.add_payload(
        {
            "resourceSpans": [
                {
                    "resource": {
                        "attributes": [
                            {"key": "service.name", "value": {"stringValue": "otlp_err_wf"}}
                        ]
                    },
                    "scopeSpans": [
                        {
                            "spans": [
                                _otlp_span(
                                    tid18,
                                    "sp_leaf_18",
                                    "otlp_tool_runner",
                                    2_000_000_000,
                                    3_000_000_000,
                                    parent_span_id="sp_root_18",
                                    agent="otlp_tool_runner",
                                    output="",
                                    error_code=2,
                                    error_msg="ConnectionRefusedError: downstream vector DB unreachable",
                                ),
                                {
                                    "traceId": tid18,
                                    "spanId": "sp_tool_18",
                                    "parentSpanId": "sp_leaf_18",
                                    "name": "vector_db_query",
                                    "startTimeUnixNano": str(2_100_000_000),
                                    "endTimeUnixNano": str(2_900_000_000),
                                    "attributes": [
                                        {
                                            "key": "openinference.span.kind",
                                            "value": {"stringValue": "TOOL"},
                                        },
                                        {
                                            "key": "tool.name",
                                            "value": {"stringValue": "vector_db_query"},
                                        },
                                    ],
                                    "status": {
                                        "code": 2,
                                        "message": "ConnectionRefusedError: downstream vector DB unreachable",
                                    },
                                },
                            ]
                        }
                    ],
                }
            ]
        }
    )
    agg_fail.add_payload(
        {
            "resourceSpans": [
                {
                    "resource": {
                        "attributes": [
                            {"key": "service.name", "value": {"stringValue": "otlp_err_wf"}}
                        ]
                    },
                    "scopeSpans": [
                        {
                            "spans": [
                                _otlp_span(
                                    tid18,
                                    "sp_root_18",
                                    "planner_step",
                                    1_000_000_000,
                                    2_000_000_000,
                                    agent="otlp_planner",
                                    output="Query vector DB",
                                )
                            ]
                        }
                    ],
                }
            ]
        }
    )
    t18 = agg_fail.flush_trace(tid18)
    assert t18 is not None
    t18.run_id = "v21_otlp_stitched_fail_18"
    for st in t18.steps:
        st.run_id = t18.run_id
    cases.append(
        {
            "trace": t18,
            "subset": "v21_otlp_blob_ast",
            "expected_verdict": "FAIL",
            "expected_category": "execution_failure",
            "expected_agent": "otlp_tool_runner",
            "topology": None,
        }
    )

    # 19. Giant >64KB blob-offloaded & hydrated trace + XML AST-aware prompt remediation
    xml_prompt = (
        "<system_prompt>\n"
        "  <role>Enterprise RAG synthesizer</role>\n"
        "  <constraints>\n"
        "    <constraint>Write concise executive briefs.</constraint>\n"
        "  </constraints>\n"
        "  <output_format>Markdown</output_format>\n"
        "</system_prompt>"
    )
    giant_context = (
        "Key findings: Throughput hit 12,500 req/s [1]. P99 latency fell to 18ms [2]. "
        "Zero dropped spans under burst load [3]. Storage cost dropped 62% [4]. "
        + ("APPENDIX_LOG_CHUNK " * 4500)  # >80KB payload
    )
    t19_raw = RunTrace(
        run_id="v21_blob_xml_remed_19",
        workflow="rag_giant_blob",
        tenant_id="tenant_blob",
        status=StepStatus.FAILURE,
        timestamp=_ts(19),
        steps=[
            _step(
                "v21_blob_xml_remed_19",
                1,
                "researcher",
                tenant_id="tenant_blob",
                out=giant_context,
                handoff=HandoffState(
                    output_state={
                        "extracted_evidence": {
                            "source_count": 4,
                            "entity_count": 4,
                            "claims": ["12,500 req/s", "P99 18ms", "0 drops", "-62% cost"],
                            "references": ["[1]", "[2]", "[3]", "[4]"],
                            "numbers": ["12,500", "18ms", "0", "62%"],
                            "dates": [],
                        }
                    }
                ),
            ),
            _step(
                "v21_blob_xml_remed_19",
                2,
                "writer",
                tenant_id="tenant_blob",
                parent_step="1",
                inp=giant_context,
                out="Throughput hit 12,500 req/s [1].",
                system_prompt=xml_prompt,
                handoff=HandoffState(
                    output_state={
                        "extracted_evidence": {
                            "source_count": 1,
                            "entity_count": 1,
                            "claims": ["12,500 req/s"],
                            "references": ["[1]"],
                            "numbers": ["12,500"],
                            "dates": [],
                        }
                    }
                ),
            ),
        ],
    )
    # Round-trip through StorageWriter -> LocalBlobStore (>64KB offload) -> DatabaseManager hydrate
    blob_db = DatabaseManager(str(tmp_dir / "v21_blob.db"))
    blob_db.initialize()
    blob_store = LocalBlobStore(base_dir=tmp_dir / "v21_blobs")
    blob_writer = StorageWriter(blob_db, blob_store=blob_store, offload_threshold_bytes=65_536)
    blob_writer.write_run(Normalizer().normalize_run(t19_raw), trace_json=t19_raw.model_dump_json())
    lazy_row = blob_db.get_run(
        "v21_blob_xml_remed_19", tenant_id="tenant_blob", hydrate_blobs=False
    )
    hyd_row = blob_db.get_run(
        "v21_blob_xml_remed_19",
        tenant_id="tenant_blob",
        hydrate_blobs=True,
        blob_store=blob_store,
    )
    blob_db.close()
    assert lazy_row is not None and hyd_row is not None
    blob_was_offloaded = "blob://local/tenant_blob/v21_blob_xml_remed_19/" in str(
        lazy_row["trace_json"]
    )
    t19 = RunTrace.model_validate(json.loads(str(hyd_row["trace_json"])))

    def _check_t19(_b: Any, _cg: Any, _blast: Any, patch: Any) -> bool:
        if not blob_was_offloaded or patch is None:
            return False
        if (
            patch.prompt_format != PromptFormat.XML.value
            or patch.injection_target != "<constraints>"
        ):
            return False
        remediated = PromptFixer().apply_patch(patch, xml_prompt)
        root = ET.fromstring(remediated)
        c_el = root.find("constraints")
        return c_el is not None and len(c_el.findall("constraint")) == 2

    cases.append(
        {
            "trace": t19,
            "subset": "v21_otlp_blob_ast",
            "expected_verdict": "FAIL",
            "expected_category": "workflow_failure",
            "expected_agent": "writer",
            "topology": None,
            "extra_check": _check_t19,
        }
    )

    # 20. JSON-formatted system prompt with workflow key drop triggering JSON AST remediation
    json_prompt = json.dumps(
        {
            "role": "schema_transformer",
            "constraints": ["Return valid JSON only."],
            "output_format": "json",
        },
        indent=2,
    )
    t20_topo = PipelineTopology(
        pipeline_name="json_schema_wf",
        agents=[
            {"id": "loader", "role": "information_gatherer", "receives_from": None},
            {"id": "transformer", "role": "synthesizer", "receives_from": "loader"},
            {"id": "validator", "role": "quality_checker", "receives_from": "transformer"},
        ],
    )
    t20 = RunTrace(
        run_id="v21_json_schema_remed_20",
        workflow="json_schema_wf",
        status=StepStatus.FAILURE,
        timestamp=_ts(20),
        steps=[
            _step(
                "v21_json_schema_remed_20",
                1,
                "loader",
                out="Loaded records [1].",
                handoff=HandoffState(output_state={"records": [1, 2], "citations": ["[1]"]}),
            ),
            # `transformer` skipped -> validator runs directly!
            _step(
                "v21_json_schema_remed_20",
                2,
                "validator",
                parent_step="1",
                inp="Loaded records [1].",
                out="Validated records [1].",
                system_prompt=json_prompt,
            ),
        ],
    )

    def _check_t20(_b: Any, _cg: Any, _blast: Any, patch: Any) -> bool:
        if patch is None:
            return False
        patched = PromptFixer().apply_patch(patch, json_prompt)
        parsed = json.loads(patched)
        return len(parsed["constraints"]) == 2

    cases.append(
        {
            "trace": t20,
            "subset": "v21_otlp_blob_ast",
            "expected_verdict": "FAIL",
            "expected_category": "workflow_failure",
            "expected_agent": "transformer",
            "topology": t20_topo,
            "extra_check": _check_t20,
        }
    )

    return cases


def run_v2_1_regression(
    output_json: Path = REGRESSION_V2_1_JSON,
    output_md: Path = REGRESSION_V2_1_MD,
    min_exact_acc: float = MIN_V21_EXACT_ACCURACY,
    min_binary_acc: float = MIN_V21_BINARY_ACCURACY,
) -> dict[str, Any]:
    """Execute the full 50-trace AgentLens v2.1 Enterprise regression & benchmark gate."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_str:
        tmp_dir = Path(tmp_str)

        # 1. Run the 30-trace v2.0 baseline corpus cleanly in temp files
        v2_res = run_v2_regression(
            output_json=tmp_dir / "v2_base.json",
            output_md=tmp_dir / "v2_base.md",
        )
        comparisons: list[dict[str, Any]] = list(v2_res["comparisons"])

        baseline_gate = v2_res["gates"]["baseline_preservation_gate"]
        baseline_correct = int(baseline_gate["correct"])
        baseline_total = int(baseline_gate["total"])
        v2_exact_correct = int(v2_res["gates"]["exact_attribution_gate"]["correct"])
        v2_binary_correct = int(v2_res["gates"]["binary_detection_gate"]["correct"])

        # 2. Run the 20 new v2.1 Enterprise traces
        normalizer = Normalizer()
        gt_eval = GroundTruthValidator()
        rule_engine = RuleEngine()
        info_loss_rule = InformationLossRule()
        consistency_val = ConsistencyValidator()
        arbiter = Arbiter()
        causal_engine = CausalGraphEngine()
        blast_calculator = BlastRadiusCalculator()
        prompt_fixer = PromptFixer()

        enterprise_cases = build_v21_enterprise_corpus(tmp_dir)
        v21_exact = 0
        v21_binary = 0
        v21_extra_passed = 0
        v21_extra_total = 0

        for case in enterprise_cases:
            trace: RunTrace = case["trace"]
            topo: PipelineTopology | None = case.get("topology")

            _ = normalizer.normalize_run(trace)
            evidence = []

            gt_res = gt_eval.analyze(trace)
            if not gt_res.skipped:
                evidence.extend(gt_res.evidence)

            re_res = rule_engine.analyze(trace)
            if not re_res.skipped:
                evidence.extend(re_res.evidence)

            il_res = info_loss_rule.analyze(trace)
            if not il_res.skipped:
                evidence.extend(il_res.evidence)

            if topo is not None:
                wv_res = WorkflowValidator(topology=topo, max_iterations=3).analyze(trace)
                if not wv_res.skipped:
                    evidence.extend(wv_res.evidence)

            cv_res = consistency_val.analyze(trace)
            if not cv_res.skipped:
                evidence.extend(cv_res.evidence)

            bundle = arbiter.run(run_id=trace.run_id, evidence=evidence)
            cg = causal_engine.build_graph(trace, bundle)
            blast = blast_calculator.calculate(
                run_trace=trace, causal_graph=cg, analysis_bundle=bundle
            )
            patch = prompt_fixer.generate_patch(trace, bundle)

            pred_verdict = "PASS" if bundle.priority_level == PriorityLevel.P5 else "FAIL"
            pred_priority = bundle.priority_level.value
            pred_cause = bundle.primary_cause.value
            pred_agent = bundle.primary_agent
            pred_category = _map_predicted_category(pred_verdict, pred_cause)

            exp_verdict: str = case["expected_verdict"]
            exp_category: str = case["expected_category"]
            exp_agent: str | None = case["expected_agent"]

            binary_match = pred_verdict == exp_verdict
            exact_match = (
                binary_match
                and pred_category == exp_category
                and (pred_agent == exp_agent or (pred_agent is None and exp_agent is None))
            )

            extra_fn = case.get("extra_check")
            extra_ok = True
            if callable(extra_fn):
                v21_extra_total += 1
                extra_ok = bool(extra_fn(bundle, cg, blast, patch))
                if extra_ok:
                    v21_extra_passed += 1

            if binary_match:
                v21_binary += 1
            if exact_match:
                v21_exact += 1

            comparisons.append(
                {
                    "run_id": trace.run_id,
                    "corpus_subset": case["subset"],
                    "category": exp_category,
                    "expected_verdict": exp_verdict,
                    "expected_agent": exp_agent,
                    "predicted_verdict": pred_verdict,
                    "predicted_priority": pred_priority,
                    "predicted_category": pred_category,
                    "predicted_agent": pred_agent,
                    "binary_match": binary_match,
                    "exact_match": exact_match,
                    "enterprise_feature_check": extra_ok,
                    "causal_nodes": len(cg.nodes),
                    "blast_wasted_tokens": blast.wasted_tokens.total if blast else 0,
                    "blast_wasted_cost_usd": blast.wasted_cost_usd if blast else 0.0,
                    "remediation_status": patch.constraint_type if patch else "none",
                    "prompt_format": patch.prompt_format if patch else "none",
                }
            )

        total_traces = len(comparisons)
        total_exact = v2_exact_correct + v21_exact
        total_binary = v2_binary_correct + v21_binary

        exact_acc = total_exact / total_traces if total_traces else 0.0
        binary_acc = total_binary / total_traces if total_traces else 0.0
        baseline_acc = baseline_correct / baseline_total if baseline_total else 0.0

        exact_gate_passed = exact_acc >= min_exact_acc
        binary_gate_passed = binary_acc >= min_binary_acc
        baseline_gate_passed = baseline_acc >= MIN_BASELINE_ACCURACY
        enterprise_checks_passed = v21_extra_passed == v21_extra_total
        overall_passed = (
            exact_gate_passed
            and binary_gate_passed
            and baseline_gate_passed
            and enterprise_checks_passed
            and total_traces == 50
        )

        report_payload: dict[str, Any] = {
            "release_version": "v2.1.0",
            "timestamp": datetime.now(UTC).isoformat(),
            "passed": overall_passed,
            "total_traces": total_traces,
            "gates": {
                "exact_attribution_gate": {
                    "target": min_exact_acc,
                    "achieved": round(exact_acc, 4),
                    "correct": total_exact,
                    "total": total_traces,
                    "passed": exact_gate_passed,
                },
                "binary_detection_gate": {
                    "target": min_binary_acc,
                    "achieved": round(binary_acc, 4),
                    "correct": total_binary,
                    "total": total_traces,
                    "passed": binary_gate_passed,
                },
                "baseline_preservation_gate": {
                    "target": MIN_BASELINE_ACCURACY,
                    "achieved": round(baseline_acc, 4),
                    "correct": baseline_correct,
                    "total": baseline_total,
                    "passed": baseline_gate_passed,
                },
                "v21_enterprise_features_gate": {
                    "passed_checks": v21_extra_passed,
                    "total_checks": v21_extra_total,
                    "v21_exact": v21_exact,
                    "v21_binary": v21_binary,
                    "v21_total": len(enterprise_cases),
                    "passed": enterprise_checks_passed and v21_exact == len(enterprise_cases),
                },
            },
            "comparisons": comparisons,
        }

        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

        md_lines = [
            "# AgentLens v2.1 Enterprise 50-Trace Regression & Benchmark Report",
            "",
            "- **Release Version:** `v2.1.0`",
            f"- **Generated:** `{report_payload['timestamp']}`",
            f"- **Overall Gate:** **{'RELEASE GATE PASSED' if overall_passed else 'RELEASE GATE FAILED'}**",
            "",
            "## Certification Summary",
            "",
            "| Gate | Target | Achieved | Status |",
            "| :--- | :---: | :---: | :---: |",
            f"| Exact Causal Attribution (50 traces) | >= {min_exact_acc * 100:.1f}% | **{exact_acc * 100:.1f}% ({total_exact}/{total_traces})** | {'PASS' if exact_gate_passed else 'FAIL'} |",
            f"| Binary Failure Detection (50 traces) | == {min_binary_acc * 100:.1f}% | **{binary_acc * 100:.1f}% ({total_binary}/{total_traces})** | {'PASS' if binary_gate_passed else 'FAIL'} |",
            f"| Frozen Day 43 Baseline Preservation | >= {MIN_BASELINE_ACCURACY * 100:.1f}% | **{baseline_acc * 100:.1f}% ({baseline_correct}/{baseline_total})** | {'PASS' if baseline_gate_passed else 'FAIL'} |",
            f"| v2.1 Enterprise Feature Checks | 100.0% | **{v21_extra_passed}/{v21_extra_total} ({v21_exact}/{len(enterprise_cases)} exact)** | {'PASS' if enterprise_checks_passed else 'FAIL'} |",
            "",
            "## v2.1 Enterprise Trace Breakdown (20 Traces)",
            "",
            "| Run ID | Subset | Expected | Predicted | Exact | Feature Check |",
            "| :--- | :--- | :--- | :--- | :---: | :---: |",
        ]
        for row in comparisons[30:]:
            exp_lbl = f"{row['expected_verdict']} ({row['category']} / {row['expected_agent']})"
            pred_lbl = f"{row['predicted_verdict']} ({row['predicted_category']} / {row['predicted_agent']})"
            md_lines.append(
                f"| `{row['run_id']}` | `{row['corpus_subset']}` | {exp_lbl} | {pred_lbl} | "
                f"{'PASS' if row['exact_match'] else 'FAIL'} | "
                f"{'PASS' if row.get('enterprise_feature_check', True) else 'FAIL'} |"
            )

        output_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        return report_payload


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run AgentLens v2.1 50-trace enterprise regression gate"
    )
    parser.add_argument("--json", type=Path, default=REGRESSION_V2_1_JSON)
    parser.add_argument("--md", type=Path, default=REGRESSION_V2_1_MD)
    args = parser.parse_args()

    res = run_v2_1_regression(output_json=args.json, output_md=args.md)
    g = res["gates"]
    print("=" * 80)
    print(" AgentLens v2.1 Enterprise 50-Trace Regression Gate")
    print("=" * 80)
    print(
        f" Exact Attribution : {g['exact_attribution_gate']['achieved'] * 100:.1f}% "
        f"({g['exact_attribution_gate']['correct']}/{g['exact_attribution_gate']['total']})"
    )
    print(
        f" Binary Detection  : {g['binary_detection_gate']['achieved'] * 100:.1f}% "
        f"({g['binary_detection_gate']['correct']}/{g['binary_detection_gate']['total']})"
    )
    print(
        f" Frozen Baseline   : {g['baseline_preservation_gate']['achieved'] * 100:.1f}% "
        f"({g['baseline_preservation_gate']['correct']}/{g['baseline_preservation_gate']['total']})"
    )
    print(
        f" Enterprise Checks : {g['v21_enterprise_features_gate']['passed_checks']}/"
        f"{g['v21_enterprise_features_gate']['total_checks']}"
    )
    print("=" * 80)
    print(" [PASS] v2.1 50-Trace Gate PASSED!" if res["passed"] else " [FAIL] v2.1 Gate FAILED!")
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
