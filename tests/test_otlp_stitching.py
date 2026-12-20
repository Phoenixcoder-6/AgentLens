"""
tests/test_otlp_stitching.py — Day 78 Out-of-Order & Partitioned OTLP Span Stitching Tests
===========================================================================================
Phase G: True DAG Traversal, Semantic i18n & Costing

Tests:
  1. Partitioned multi-batch span stitching by trace_id into a single complete DAG.
  2. Out-of-order span arrival (leaf/child spans arrive BEFORE root span) -> topologically sorted.
  3. Idempotent span deduplication on duplicate/retried span deliveries.
  4. Configurable buffer timeout expiration (`flush_expired`).
  5. Multi-tenant buffer isolation (same trace_id across two tenants never collides).
  6. Parallel diamond DAG HTTP ingestion across 3 batches (`?buffer=true` + `/v1/traces/flush`).
  7. Implicit merge when a final unbuffered batch arrives for an already-buffered trace_id.
  8. Stitched OTLP DAG interoperates seamlessly with Day 75 WorkflowValidator & Day 77 BlastRadius.
"""

from __future__ import annotations

import json
from collections.abc import Generator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import agentlens
import dashboard.state as _ds
from analyzers.causal import BlastRadiusCalculator
from analyzers.detection.workflow_validator import WorkflowValidator
from api.main import fastapi_app
from config.topology import PipelineTopology
from normalizer.otlp_normalizer import (
    OTLPSpanAggregator,
    get_otlp_aggregator,
    reset_otlp_aggregator,
)
from schema.models import RunTrace


def _otlp_batch(workflow: str, spans: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [
                        {"key": "service.name", "value": {"stringValue": workflow}},
                    ]
                },
                "scopeSpans": [{"spans": spans}],
            }
        ]
    }


def _make_raw_span(
    trace_id: str,
    span_id: str,
    name: str,
    *,
    parent_span_id: str | None = None,
    start_ns: int = 1_700_000_000_000_000_000,
    end_ns: int = 1_700_000_000_200_000_000,
    kind: str = "AGENT",
    model: str = "",
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    input_val: str = "",
    output_val: str = "",
    error_msg: str = "",
) -> dict[str, Any]:
    attrs: list[dict[str, Any]] = [
        {"key": "openinference.span.kind", "value": {"stringValue": kind}},
    ]
    if model:
        attrs.append({"key": "llm.model_name", "value": {"stringValue": model}})
    if prompt_tokens:
        attrs.append({"key": "llm.token_count.prompt", "value": {"intValue": prompt_tokens}})
    if completion_tokens:
        attrs.append(
            {"key": "llm.token_count.completion", "value": {"intValue": completion_tokens}}
        )
    if input_val:
        attrs.append({"key": "input.value", "value": {"stringValue": input_val}})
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


@pytest.fixture(autouse=True)
def clean_aggregator() -> Generator[None, None, None]:
    reset_otlp_aggregator(buffer_timeout_sec=5.0)
    yield
    reset_otlp_aggregator()


@pytest.fixture
def client(tmp_path: Path) -> Generator[TestClient, None, None]:
    test_db = tmp_path / "otlp_stitch_test.db"
    agentlens.init(db_path=test_db)
    _ds._db = None
    with TestClient(fastapi_app, raise_server_exceptions=False) as c:
        yield c


def test_partitioned_multi_batch_stitching() -> None:
    """Spans arriving across 3 separate batches stitch into 1 unified diamond RunTrace DAG."""
    agg = OTLPSpanAggregator(buffer_timeout_sec=10.0)
    tid = "trace_partitioned_01"
    t0 = 1_700_000_000_000_000_000

    # Batch 1: Root coordinator
    agg.add_payload(
        _otlp_batch(
            "diamond_pipeline",
            [_make_raw_span(tid, "sp_coord", "coordinator", start_ns=t0, end_ns=t0 + 100_000_000)],
        )
    )
    # Batch 2: Two parallel branches
    agg.add_payload(
        _otlp_batch(
            "diamond_pipeline",
            [
                _make_raw_span(
                    tid,
                    "sp_mkt",
                    "market_analyst",
                    parent_span_id="sp_coord",
                    start_ns=t0 + 100_000_000,
                    end_ns=t0 + 400_000_000,
                ),
                _make_raw_span(
                    tid,
                    "sp_fin",
                    "financial_analyst",
                    parent_span_id="sp_coord",
                    start_ns=t0 + 120_000_000,
                    end_ns=t0 + 450_000_000,
                ),
            ],
        )
    )
    # Batch 3: Multi-parent join synthesizer
    agg.add_payload(
        _otlp_batch(
            "diamond_pipeline",
            [
                _make_raw_span(
                    tid,
                    "sp_syn",
                    "synthesizer",
                    parent_span_id="sp_mkt,sp_fin",
                    start_ns=t0 + 500_000_000,
                    end_ns=t0 + 800_000_000,
                )
            ],
        )
    )

    assert agg.pending_trace_count() == 1
    assert agg.pending_span_count(tid) == 4

    rt = agg.flush_trace(tid)
    assert rt is not None
    assert agg.pending_trace_count() == 0
    assert rt.run_id == tid
    assert len(rt.spans) == 4
    assert [s.agent for s in rt.steps] == [
        "coordinator",
        "market_analyst",
        "financial_analyst",
        "synthesizer",
    ]
    assert rt.steps[0].parent_step is None
    assert rt.steps[1].parent_step == "1"
    assert rt.steps[2].parent_step == "1"
    assert rt.steps[3].parent_step == "2,3"


def test_out_of_order_child_before_parent_reassembly() -> None:
    """Leaf and child spans arriving BEFORE root span are re-ordered topologically."""
    agg = OTLPSpanAggregator(buffer_timeout_sec=10.0)
    tid = "trace_ooo_01"
    t0 = 1_700_000_000_000_000_000

    # Batch 1: Leaf arrives FIRST!
    agg.add_payload(
        _otlp_batch(
            "ooo_pipeline",
            [
                _make_raw_span(
                    tid,
                    "sp_3",
                    "verifier",
                    parent_span_id="sp_2",
                    start_ns=t0 + 600_000_000,
                    end_ns=t0 + 800_000_000,
                )
            ],
        )
    )
    # Batch 2: Middle arrives SECOND!
    agg.add_payload(
        _otlp_batch(
            "ooo_pipeline",
            [
                _make_raw_span(
                    tid,
                    "sp_2",
                    "writer",
                    parent_span_id="sp_1",
                    start_ns=t0 + 300_000_000,
                    end_ns=t0 + 550_000_000,
                )
            ],
        )
    )
    # Batch 3: Root arrives LAST!
    agg.add_payload(
        _otlp_batch(
            "ooo_pipeline",
            [
                _make_raw_span(
                    tid,
                    "sp_1",
                    "researcher",
                    start_ns=t0,
                    end_ns=t0 + 250_000_000,
                )
            ],
        )
    )

    rt = agg.flush_trace(tid)
    assert rt is not None
    assert [sp.span_id for sp in rt.spans] == ["sp_1", "sp_2", "sp_3"]
    assert [st.agent for st in rt.steps] == ["researcher", "writer", "verifier"]
    assert [st.parent_step for st in rt.steps] == [None, "1", "2"]


def test_idempotent_span_deduplication() -> None:
    """Retried/duplicate OTLP span deliveries with the same spanId deduplicate cleanly."""
    agg = OTLPSpanAggregator(buffer_timeout_sec=10.0)
    tid = "trace_dedup_01"

    sp_initial = _make_raw_span(tid, "sp_a", "planner", input_val="task")
    sp_retry = _make_raw_span(tid, "sp_a", "planner", output_val="completed plan")

    agg.add_payload(_otlp_batch("dedup_wf", [sp_initial]))
    agg.add_payload(_otlp_batch("dedup_wf", [sp_retry]))

    rt = agg.flush_trace(tid)
    assert rt is not None
    assert len(rt.spans) == 1
    assert len(rt.steps) == 1
    assert rt.steps[0].input == "task"
    assert rt.steps[0].output == "completed plan"


def test_buffer_timeout_expiration_flushes_stale_traces() -> None:
    """`flush_expired` stitches and returns only traces whose inactivity exceeded buffer_timeout_sec."""
    agg = OTLPSpanAggregator(buffer_timeout_sec=2.0)

    agg.add_payload(
        _otlp_batch("wf", [_make_raw_span("trace_old", "s1", "a1")]),
        now=100.0,
    )
    agg.add_payload(
        _otlp_batch("wf", [_make_raw_span("trace_fresh", "s2", "a2")]),
        now=101.5,
    )

    # At t=102.1 -> trace_old expired (2.1s >= 2.0s), trace_fresh still active (0.6s < 2.0s)
    flushed = agg.flush_expired(now=102.1)
    assert [rt.run_id for rt in flushed] == ["trace_old"]
    assert agg.pending_trace_count() == 1
    assert agg.has_trace("trace_fresh") is True

    # At t=104.0 -> trace_fresh also expires
    flushed_2 = agg.flush_expired(now=104.0)
    assert [rt.run_id for rt in flushed_2] == ["trace_fresh"]
    assert agg.pending_trace_count() == 0


def test_multitenant_aggregator_isolation() -> None:
    """Same trace_id buffered concurrently by two tenants stays completely isolated."""
    agg = OTLPSpanAggregator(buffer_timeout_sec=10.0)
    shared_tid = "shared_trace_99"

    agg.add_payload(
        _otlp_batch("alpha_wf", [_make_raw_span(shared_tid, "sp_alpha", "alpha_agent")]),
        tenant_id="tenant_alpha",
        org_id="org_alpha",
    )
    agg.add_payload(
        _otlp_batch("beta_wf", [_make_raw_span(shared_tid, "sp_beta", "beta_agent")]),
        tenant_id="tenant_beta",
        org_id="org_beta",
    )

    assert agg.pending_trace_count() == 2
    rt_a = agg.flush_trace(shared_tid, tenant_id="tenant_alpha")
    rt_b = agg.flush_trace(shared_tid, tenant_id="tenant_beta")

    assert rt_a is not None and rt_b is not None
    assert rt_a.tenant_id == "tenant_alpha"
    assert [s.agent for s in rt_a.steps] == ["alpha_agent"]
    assert rt_b.tenant_id == "tenant_beta"
    assert [s.agent for s in rt_b.steps] == ["beta_agent"]


def test_http_partitioned_batches_and_explicit_flush(client: TestClient) -> None:
    """Send 3 partitioned HTTP batches to /api/v1/traces?buffer=true then flush to SQLite."""
    tid = "http_stitch_01"
    t0 = 1_700_000_000_000_000_000

    # Batch 1 (child arrives out-of-order first!)
    r1 = client.post(
        "/api/v1/traces?buffer=true",
        json=_otlp_batch(
            "http_dag_wf",
            [
                _make_raw_span(
                    tid,
                    "sp_child_b",
                    "branch_b",
                    parent_span_id="sp_root",
                    start_ns=t0 + 200_000_000,
                    end_ns=t0 + 500_000_000,
                    model="o1",
                    prompt_tokens=1_000_000,
                    completion_tokens=500_000,
                )
            ],
        ),
    )
    assert r1.status_code == 200
    assert r1.json()["traces_ingested"] == 0
    assert r1.json()["partialSuccess"]["buffered"] is True

    # Batch 2 (root + failing branch_a)
    r2 = client.post(
        "/api/v1/traces?buffer=true",
        json=_otlp_batch(
            "http_dag_wf",
            [
                _make_raw_span(
                    tid,
                    "sp_root",
                    "coordinator",
                    start_ns=t0,
                    end_ns=t0 + 100_000_000,
                    model="gpt-4o-mini",
                ),
                _make_raw_span(
                    tid,
                    "sp_child_a",
                    "branch_a",
                    parent_span_id="sp_root",
                    start_ns=t0 + 150_000_000,
                    end_ns=t0 + 400_000_000,
                    model="llama-3-70b",
                    error_msg="Rate limit 429",
                ),
            ],
        ),
    )
    assert r2.status_code == 200
    assert get_otlp_aggregator().pending_span_count(tid) == 3

    # Batch 3 (join node) + explicit flush endpoint
    r3 = client.post(
        "/api/v1/traces?buffer=true",
        json=_otlp_batch(
            "http_dag_wf",
            [
                _make_raw_span(
                    tid,
                    "sp_join",
                    "synthesizer",
                    parent_span_id="sp_child_a,sp_child_b",
                    start_ns=t0 + 600_000_000,
                    end_ns=t0 + 900_000_000,
                    model="claude-3-5-sonnet",
                    prompt_tokens=1_000_000,
                    completion_tokens=200_000,
                )
            ],
        ),
    )
    assert r3.status_code == 200

    # Trigger flush endpoint
    r_flush = client.post(f"/api/v1/traces/flush?trace_id={tid}")
    assert r_flush.status_code == 200
    assert r_flush.json()["traces_ingested"] == 1
    assert r_flush.json()["run_ids"] == [tid]

    # Verify stitched RunTrace in SQLite + Day 75 WorkflowValidator + Day 77 BlastRadius!
    row = _ds.get_db().get_run(tid)
    assert row is not None
    reloaded = RunTrace.model_validate(json.loads(row["trace_json"]))
    assert len(reloaded.spans) == 4
    assert [s.agent for s in reloaded.steps] == [
        "coordinator",
        "branch_a",
        "branch_b",
        "synthesizer",
    ]

    # Day 75 Kahn DAG validation passes cleanly (0 workflow violations)
    topo = PipelineTopology(
        agents=[
            {"id": "coordinator", "role": "information_gatherer", "receives_from": []},
            {"id": "branch_a", "role": "information_gatherer", "receives_from": "coordinator"},
            {"id": "branch_b", "role": "information_gatherer", "receives_from": "coordinator"},
            {"id": "synthesizer", "role": "synthesizer", "receives_from": ["branch_a", "branch_b"]},
        ],
        pipeline_name="http_dag_wf",
    )
    wf_res = WorkflowValidator(topology=topo).analyze(reloaded)
    assert wf_res.skipped is False
    assert wf_res.evidence == []

    # Day 77 Heterogeneous Blast Radius isolates healthy o1 branch_b ($0.00) and prices synthesizer ($6.00)
    br = BlastRadiusCalculator().calculate(reloaded)
    assert br.root_cause_agent == "branch_a"
    assert br.impacted_agents == ["synthesizer"]
    assert "branch_b" not in br.impacted_agents
    assert br.wasted_cost_usd == 6.0


def test_http_final_unbuffered_batch_auto_stitches_buffered_trace(client: TestClient) -> None:
    """Sending batch 1 with ?buffer=true and batch 2 normally auto-stitches & persists both."""
    tid = "http_autostitch_01"
    t0 = 1_700_000_000_000_000_000

    client.post(
        "/api/v1/traces?buffer=true",
        json=_otlp_batch(
            "auto_wf",
            [_make_raw_span(tid, "s1", "step_one", start_ns=t0, end_ns=t0 + 100_000_000)],
        ),
    )
    resp = client.post(
        "/api/v1/traces",
        json=_otlp_batch(
            "auto_wf",
            [
                _make_raw_span(
                    tid,
                    "s2",
                    "step_two",
                    parent_span_id="s1",
                    start_ns=t0 + 200_000_000,
                    end_ns=t0 + 400_000_000,
                )
            ],
        ),
    )
    assert resp.status_code == 200
    assert resp.json()["traces_ingested"] == 1

    row = _ds.get_db().get_run(tid)
    assert row is not None
    reloaded = RunTrace.model_validate(json.loads(row["trace_json"]))
    assert [s.agent for s in reloaded.steps] == ["step_one", "step_two"]
