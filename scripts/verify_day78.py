"""
scripts/verify_day78.py — Day 78 OTLP Span Stitching & Phase G Sign-Off Release Gate
====================================================================================
Phase G: True DAG Traversal, Semantic i18n & Costing (Days 75–78)

Checks:
  1. Partitioned Multi-Batch OTLP Span Stitching by trace_id.
  2. Out-of-Order Span Re-Assembly (child/leaf arriving before root -> Kahn topological order).
  3. Idempotent Span Deduplication on Retried Deliveries.
  4. Configurable Buffer Timeout Expiration (`flush_expired`).
  5. End-to-End HTTP /api/v1/traces Multi-Batch Ingestion & /v1/traces/flush Persistence.
  6. Phase G Cross-Check: Stitched Parallel DAG Validated by Day 75 WorkflowValidator.
  7. Phase G Cross-Check: Stitched Trace Analyzed by Day 76 EntityTracker (Code & Numeric Drift).
  8. Phase G Cross-Check: Stitched Heterogeneous DAG Priced by Day 77 BlastRadiusCalculator.
"""

# ruff: noqa: E402

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fastapi.testclient import TestClient

import agentlens
import dashboard.state as _ds
from analyzers.causal import BlastRadiusCalculator
from analyzers.detection.workflow_validator import WorkflowValidator
from analyzers.semantic import EntityTracker
from api.main import fastapi_app
from config.topology import PipelineTopology
from normalizer.otlp_normalizer import OTLPSpanAggregator, reset_otlp_aggregator
from schema.models import RunTrace


def _otlp_batch(workflow: str, spans: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [{"key": "service.name", "value": {"stringValue": workflow}}]
                },
                "scopeSpans": [{"spans": spans}],
            }
        ]
    }


def _span(
    trace_id: str,
    span_id: str,
    name: str,
    *,
    parent_span_id: str | None = None,
    start_ns: int = 1_700_000_000_000_000_000,
    end_ns: int = 1_700_000_000_200_000_000,
    model: str = "",
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    output_val: str = "",
    error_msg: str = "",
) -> dict[str, Any]:
    attrs: list[dict[str, Any]] = [
        {"key": "openinference.span.kind", "value": {"stringValue": "AGENT"}},
    ]
    if model:
        attrs.append({"key": "llm.model_name", "value": {"stringValue": model}})
    if prompt_tokens:
        attrs.append({"key": "llm.token_count.prompt", "value": {"intValue": prompt_tokens}})
    if completion_tokens:
        attrs.append(
            {"key": "llm.token_count.completion", "value": {"intValue": completion_tokens}}
        )
    if output_val:
        attrs.append({"key": "output.value", "value": {"stringValue": output_val}})
    if error_msg:
        attrs.append({"key": "error.message", "value": {"stringValue": error_msg}})

    raw: dict[str, Any] = {
        "traceId": trace_id,
        "spanId": span_id,
        "name": name,
        "startTimeUnixNano": str(start_ns),
        "endTimeUnixNano": str(end_ns),
        "attributes": attrs,
    }
    if parent_span_id:
        raw["parentSpanId"] = parent_span_id
    if error_msg:
        raw["status"] = {"code": 2, "message": error_msg}
    return raw


def check_1_partitioned_batch_stitching() -> bool:
    """Check 1: Verify multi-batch span stitching by trace_id."""
    print("\n[Check 1/8] Partitioned Multi-Batch OTLP Span Stitching...")

    agg = OTLPSpanAggregator(buffer_timeout_sec=10.0)
    tid = "v78_part_01"
    t0 = 1_700_000_000_000_000_000

    agg.add_payload(_otlp_batch("dag_wf", [_span(tid, "s1", "coord", start_ns=t0)]))
    agg.add_payload(
        _otlp_batch(
            "dag_wf",
            [
                _span(tid, "s2", "branch_a", parent_span_id="s1", start_ns=t0 + 100_000_000),
                _span(tid, "s3", "branch_b", parent_span_id="s1", start_ns=t0 + 120_000_000),
            ],
        )
    )
    agg.add_payload(
        _otlp_batch(
            "dag_wf",
            [_span(tid, "s4", "joiner", parent_span_id="s2,s3", start_ns=t0 + 300_000_000)],
        )
    )

    rt = agg.flush_trace(tid)
    if not rt or len(rt.steps) != 4 or rt.steps[3].parent_step != "2,3":
        print(f"FAIL: Partitioned stitching failed: {rt}")
        return False

    print("PASS: 3 partitioned batches stitched into 1 coherent 4-node diamond DAG.")
    return True


def check_2_out_of_order_reassembly() -> bool:
    """Check 2: Verify child-before-parent arrival re-orders topologically."""
    print("\n[Check 2/8] Out-of-Order Span Re-Assembly...")

    agg = OTLPSpanAggregator(buffer_timeout_sec=10.0)
    tid = "v78_ooo_01"
    t0 = 1_700_000_000_000_000_000

    # Deliver leaf -> middle -> root in reverse order
    agg.add_payload(
        _otlp_batch(
            "ooo_wf", [_span(tid, "s3", "leaf", parent_span_id="s2", start_ns=t0 + 300_000)]
        )
    )
    agg.add_payload(
        _otlp_batch("ooo_wf", [_span(tid, "s2", "mid", parent_span_id="s1", start_ns=t0 + 150_000)])
    )
    agg.add_payload(_otlp_batch("ooo_wf", [_span(tid, "s1", "root", start_ns=t0)]))

    rt = agg.flush_trace(tid)
    if not rt or [s.agent for s in rt.steps] != ["root", "mid", "leaf"]:
        print(f"FAIL: Out-of-order re-assembly order mismatch: {rt}")
        return False

    print("PASS: Reverse-order spans re-assembled into exact topological order [root, mid, leaf].")
    return True


def check_3_span_deduplication() -> bool:
    """Check 3: Verify duplicate/retried spans deduplicate cleanly by spanId."""
    print("\n[Check 3/8] Idempotent Span Deduplication...")

    agg = OTLPSpanAggregator(buffer_timeout_sec=10.0)
    tid = "v78_dedup_01"
    agg.add_payload(_otlp_batch("wf", [_span(tid, "sp_dup", "agent_x", output_val="v1")]))
    agg.add_payload(_otlp_batch("wf", [_span(tid, "sp_dup", "agent_x", output_val="v2")]))

    rt = agg.flush_trace(tid)
    if not rt or len(rt.spans) != 1 or rt.steps[0].output != "v2":
        print(f"FAIL: Span deduplication failed: {rt}")
        return False

    print("PASS: Retried spans deduplicated cleanly with latest attribute merge.")
    return True


def check_4_buffer_timeout_flush() -> bool:
    """Check 4: Verify configurable buffer timeout flushes expired traces only."""
    print("\n[Check 4/8] Configurable Buffer Timeout Expiration...")

    agg = OTLPSpanAggregator(buffer_timeout_sec=2.0)
    agg.add_payload(_otlp_batch("wf", [_span("old_t", "s1", "a1")]), now=10.0)
    agg.add_payload(_otlp_batch("wf", [_span("new_t", "s2", "a2")]), now=11.5)

    flushed = agg.flush_expired(now=12.1)
    if [rt.run_id for rt in flushed] != ["old_t"] or not agg.has_trace("new_t"):
        print(f"FAIL: Buffer timeout expiration failed: {[rt.run_id for rt in flushed]}")
        return False

    print("PASS: Expired trace flushed automatically while active trace remained buffered.")
    return True


def check_5_http_multibatch_persistence() -> bool:
    """Check 5: Verify end-to-end HTTP partitioned OTLP ingestion & flush to SQLite."""
    print("\n[Check 5/8] End-to-End HTTP Multi-Batch Ingestion & Flush...")

    reset_otlp_aggregator(buffer_timeout_sec=10.0)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        agentlens.init(db_path=Path(tmpdir) / "v78_http.db")
        _ds._db = None
        tid = "v78_http_01"
        t0 = 1_700_000_000_000_000_000

        with TestClient(fastapi_app, raise_server_exceptions=False) as client:
            r1 = client.post(
                "/api/v1/traces?buffer=true",
                json=_otlp_batch(
                    "http_wf",
                    [_span(tid, "s2", "child", parent_span_id="s1", start_ns=t0 + 200_000)],
                ),
            )
            r2 = client.post(
                "/api/v1/traces?buffer=true",
                json=_otlp_batch("http_wf", [_span(tid, "s1", "parent", start_ns=t0)]),
            )
            rf = client.post(f"/api/v1/traces/flush?trace_id={tid}")

            if r1.status_code != 200 or r2.status_code != 200 or rf.status_code != 200:
                print(
                    f"FAIL: HTTP status mismatch: {r1.status_code}, {r2.status_code}, {rf.status_code}"
                )
                return False

            db = _ds.get_db()
            row = db.get_run(tid)
            db.close()
            _ds._db = None
            if not row:
                print("FAIL: Stitched trace not persisted to DB")
                return False
            reloaded = RunTrace.model_validate(json.loads(row["trace_json"]))
            if [s.agent for s in reloaded.steps] != ["parent", "child"]:
                print(f"FAIL: Persisted stitched order wrong: {[s.agent for s in reloaded.steps]}")
                return False

    print("PASS: Multi-batch HTTP OTLP spans stitched and persisted cleanly to SQLite.")
    return True


def check_6_phase_g_dag_validation() -> bool:
    """Check 6: Phase G Cross-Check — Stitched parallel DAG validated by Day 75 WorkflowValidator."""
    print("\n[Check 6/8] Phase G Cross-Check: Day 75 WorkflowValidator on Stitched DAG...")

    agg = OTLPSpanAggregator()
    tid = "v78_pg_dag"
    t0 = 1_700_000_000_000_000_000
    agg.add_payload(_otlp_batch("pg_dag", [_span(tid, "s1", "coord", start_ns=t0)]))
    agg.add_payload(
        _otlp_batch(
            "pg_dag",
            [
                _span(tid, "s2", "b1", parent_span_id="s1", start_ns=t0 + 100_000),
                _span(tid, "s3", "b2", parent_span_id="s1", start_ns=t0 + 110_000),
            ],
        )
    )
    agg.add_payload(
        _otlp_batch(
            "pg_dag", [_span(tid, "s4", "join", parent_span_id="s2,s3", start_ns=t0 + 200_000)]
        )
    )
    rt = agg.flush_trace(tid)
    assert rt is not None

    topo = PipelineTopology(
        agents=[
            {"id": "coord", "role": "information_gatherer", "receives_from": []},
            {"id": "b1", "role": "information_gatherer", "receives_from": "coord"},
            {"id": "b2", "role": "information_gatherer", "receives_from": "coord"},
            {"id": "join", "role": "synthesizer", "receives_from": ["b1", "b2"]},
        ],
        pipeline_name="pg_dag",
    )
    res = WorkflowValidator(topology=topo).analyze(rt)
    if res.skipped or res.evidence:
        print(f"FAIL: Day 75 WorkflowValidator failed on stitched DAG: {res}")
        return False

    print("PASS: Stitched parallel DAG validated cleanly by Day 75 Kahn WorkflowValidator.")
    return True


def check_7_phase_g_semantic_drift() -> bool:
    """Check 7: Phase G Cross-Check — Stitched trace analyzed by Day 76 EntityTracker."""
    print("\n[Check 7/8] Phase G Cross-Check: Day 76 Code/Numerical Drift on Stitched Trace...")

    agg = OTLPSpanAggregator()
    tid = "v78_pg_drift"
    t0 = 1_700_000_000_000_000_000
    agg.add_payload(
        _otlp_batch(
            "pg_drift",
            [
                _span(
                    tid,
                    "s1",
                    "researcher",
                    start_ns=t0,
                    output_val="Kubernetes deployment `fetchUserProfile` cost $5M in Q3 2025.",
                )
            ],
        )
    )
    agg.add_payload(
        _otlp_batch(
            "pg_drift",
            [
                _span(
                    tid,
                    "s2",
                    "writer",
                    parent_span_id="s1",
                    start_ns=t0 + 100_000,
                    output_val="Kubernetes deployment `fetchUserProfile` cost $50M in Q4 2026.",
                )
            ],
        )
    )
    rt = agg.flush_trace(tid)
    assert rt is not None

    drifts = EntityTracker.analyze_trace_drift(rt)
    if not drifts or not drifts[0].has_numeric_drift or not drifts[0].has_temporal_drift:
        print(
            f"FAIL: Day 76 drift detection missed stitched numerical/temporal distortion: {drifts}"
        )
        return False

    print(
        "PASS: Day 76 EntityTracker detected $5M->$50M & Q3 2025->Q4 2026 drift on stitched trace."
    )
    return True


def check_8_phase_g_heterogeneous_blast_radius() -> bool:
    """Check 8: Phase G Cross-Check — Stitched heterogeneous DAG priced by Day 77 BlastRadius."""
    print("\n[Check 8/8] Phase G Cross-Check: Day 77 Heterogeneous Costing & Parallel Isolation...")

    agg = OTLPSpanAggregator()
    tid = "v78_pg_br"
    t0 = 1_700_000_000_000_000_000
    agg.add_payload(
        _otlp_batch("pg_br", [_span(tid, "s1", "coord", start_ns=t0, model="gpt-4o-mini")])
    )
    agg.add_payload(
        _otlp_batch(
            "pg_br",
            [
                _span(
                    tid,
                    "s2",
                    "bad_branch",
                    parent_span_id="s1",
                    start_ns=t0 + 100_000,
                    model="llama-3-70b",
                    error_msg="API error",
                ),
                _span(
                    tid,
                    "s3",
                    "good_o1_branch",
                    parent_span_id="s1",
                    start_ns=t0 + 110_000,
                    model="o1",
                    prompt_tokens=1_000_000,
                    completion_tokens=500_000,
                ),
            ],
        )
    )
    agg.add_payload(
        _otlp_batch(
            "pg_br",
            [
                _span(
                    tid,
                    "s4",
                    "join_synth",
                    parent_span_id="s2,s3",
                    start_ns=t0 + 200_000,
                    model="claude-3-5-sonnet",
                    prompt_tokens=1_000_000,
                    completion_tokens=200_000,
                )
            ],
        )
    )
    rt = agg.flush_trace(tid)
    assert rt is not None

    br = BlastRadiusCalculator().calculate(rt)
    if (
        br.impacted_agents != ["join_synth"]
        or br.wasted_cost_usd != 6.0
        or "o1" in br.model_cost_breakdown
    ):
        print(f"FAIL: Day 77 BlastRadius mismatch on stitched DAG: {br}")
        return False

    print("PASS: Phase G End-to-End Sign-Off (Days 75–78) certified cleanly!")
    return True


def run_all_checks() -> bool:
    print("=" * 80)
    print(" AgentLens Day 78 Verification Gate & Phase G Sign-Off")
    print("=" * 80)

    checks = [
        ("Check 1: Partitioned Stitching", check_1_partitioned_batch_stitching),
        ("Check 2: Out-of-Order Re-Assembly", check_2_out_of_order_reassembly),
        ("Check 3: Span Deduplication", check_3_span_deduplication),
        ("Check 4: Buffer Timeout Flush", check_4_buffer_timeout_flush),
        ("Check 5: HTTP Multi-Batch Persistence", check_5_http_multibatch_persistence),
        ("Check 6: Phase G Kahn DAG Validation", check_6_phase_g_dag_validation),
        ("Check 7: Phase G Semantic Drift", check_7_phase_g_semantic_drift),
        ("Check 8: Phase G Heterogeneous Blast Radius", check_8_phase_g_heterogeneous_blast_radius),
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
        print(" [PHASE G SIGN-OFF PASS] All 8 Day 78 OTLP Stitching & Phase G Checks PASSED!")
        print("=" * 80)
        return True
    print(" [GATE FAIL] One or more Day 78 verification checks failed.")
    print("=" * 80)
    return False


if __name__ == "__main__":
    sys.exit(0 if run_all_checks() else 1)
