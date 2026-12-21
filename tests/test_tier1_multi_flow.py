"""
tests/test_tier1_multi_flow.py — Tier 1 Multi-Flow Integration Hardening Tests
==============================================================================
Certifies all 5 Tier 1 multi-flow integration upgrades:
  1. SDK Remote HTTP Trace Shipping (`agentlens.init(endpoint=..., api_key=..., local_persist=False)`)
     and unified `POST /api/traces` native RunTrace ingestion.
  2. Per-Workflow Topologies (`pipelines:` in config.yaml) + Auto-Role Inference from
     `@agentlens.trace_agent(role=...)` span attributes on arbitrary custom workflows.
  3. Full 6-Analyzer `agentlens.evaluate_run()` (GroundTruth P1, RuleEngine P2,
     InformationLoss P3, WorkflowValidator P3, ConsistencyValidator P2, StatisticalDetector P4,
     plus optional `include_causal=True`).
  4. Automatic `hydrate_blobs=True` & `get_storage_adapter()` wiring in `dashboard/state.py`
     (plus adapter blob hydration parity).
  5. Thin-client isolation for `AgentLensCrewHook` & `AgentLensAutoGenHook` (zero eager
     `storage` / `normalizer` / server imports).
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

import agentlens
import dashboard.state as _state
from analyzers.detection.workflow_validator import WorkflowValidator
from api.main import fastapi_app
from config.topology import ROLE_CHECKER, ROLE_GATHERER, ROLE_SYNTHESIZER, get_topology
from normalizer.normalizer import Normalizer
from schema.models import (
    AgentStep,
    FailureCategory,
    PriorityLevel,
    RunTrace,
    StepStatus,
    TokenUsage,
)
from storage.blob_store import LocalBlobStore, set_blob_store
from storage.db import DatabaseManager
from storage.postgres_adapter import PostgreSQLStorageAdapter
from storage.writer import StorageWriter

ROOT = Path(__file__).resolve().parent.parent


def test_sdk_remote_http_shipping_and_local_persist_disable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """agentlens.init(endpoint=..., local_persist=False) ships RunTrace via httpx and skips disk/DB."""
    captured_requests: list[dict[str, Any]] = []

    def _fake_post(url: str, *, content: bytes, headers: dict[str, str], timeout: float) -> Any:
        captured_requests.append(
            {
                "url": url,
                "payload": json.loads(content.decode("utf-8")),
                "headers": headers,
                "timeout": timeout,
            }
        )
        resp = MagicMock()
        resp.status_code = 200
        return resp

    monkeypatch.setenv("AGENTLENS_ASYNC_LOGGING", "false")
    monkeypatch.setenv("AGENTLENS_ENDPOINT", "")
    monkeypatch.setenv("AGENTLENS_API_KEY", "")
    monkeypatch.setenv("AGENTLENS_TENANT_ID", "")
    monkeypatch.setenv("AGENTLENS_LOCAL_PERSIST", "")

    agentlens.init(
        endpoint="https://agentlens.example.com",
        api_key="al_secret_token",
        tenant_id="tenant_remote_01",
        local_persist=False,
    )

    with (
        patch("httpx.post", side_effect=_fake_post),
        patch("capture.session.CaptureSession._save_trace_to_disk") as mock_disk,
        patch("capture.session.CaptureSession._save_trace_to_db") as mock_db,
    ):

        @agentlens.trace_agent(role="retriever")
        def fetch_kb(q: str) -> dict[str, Any]:
            return {"docs": f"KB results for {q} [1]"}

        @agentlens.trace_agent(role="responder")
        def answer(data: dict[str, Any]) -> dict[str, Any]:
            return {"reply": f"Answer based on {data['docs']}"}

        with agentlens.trace_run("remote_support_flow", sync=True) as run:
            answer(fetch_kb("billing"))

        assert mock_disk.call_count == 0
        assert mock_db.call_count == 0

    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert req["url"] == "https://agentlens.example.com/api/traces"
    assert req["headers"]["Authorization"] == "Bearer al_secret_token"
    assert req["headers"]["X-API-Key"] == "al_secret_token"
    assert req["headers"]["X-Tenant-ID"] == "tenant_remote_01"
    assert req["payload"]["run_id"] == run.run_id
    assert req["payload"]["tenant_id"] == "tenant_remote_01"
    assert [s["agent"] for s in req["payload"]["steps"]] == ["fetch_kb", "answer"]


def test_api_traces_accepts_native_runtrace_json(tmp_path: Path) -> None:
    """POST /api/traces ingests native thin-client RunTrace JSON, scrubs PII, and persists to DB."""
    db_path = tmp_path / "ingest_native.db"
    test_db = DatabaseManager(db_path=db_path)
    test_db.initialize()
    orig_db = _state._db
    _state._db = test_db

    try:
        trace = RunTrace(
            run_id="native_http_run_01",
            workflow="remote_support_flow",
            status=StepStatus.SUCCESS,
            timestamp=datetime.now(UTC),
            steps=[
                AgentStep(
                    run_id="native_http_run_01",
                    step=1,
                    agent="kb_retriever",
                    input="Customer email: secret.user@corp.example",
                    output="Found billing guide [1].",
                )
            ],
        )

        with TestClient(fastapi_app) as client:
            resp = client.post("/api/traces", json=trace.model_dump(mode="json"))
            assert resp.status_code == 200
            body = resp.json()
            assert body["traces_ingested"] == 1
            assert body["run_ids"] == ["native_http_run_01"]

        stored = test_db.get_run("native_http_run_01")
        assert stored is not None
        assert "[REDACTED_EMAIL]" in str(stored["trace_json"])
        assert "secret.user@corp.example" not in str(stored["trace_json"])
    finally:
        _state._db = orig_db
        test_db.close()


def test_per_workflow_topologies_from_config() -> None:
    """Multiple workflows resolve their own distinct topologies under `pipelines:` in config.yaml."""
    code_topo = get_topology(workflow="code_review_pipeline")
    support_topo = get_topology(workflow="support_triage_pipeline")

    assert [n.id for n in code_topo.nodes] == ["planner", "coder", "reviewer"]
    assert code_topo.primary_agent_for_role(ROLE_GATHERER) == "planner"
    assert code_topo.primary_agent_for_role(ROLE_SYNTHESIZER) == "coder"
    assert code_topo.primary_agent_for_role(ROLE_CHECKER) == "reviewer"

    assert [n.id for n in support_topo.nodes] == ["kb_retriever", "responder", "qa_auditor"]

    # WorkflowValidator automatically uses `code_review_pipeline` topology and catches skipped `coder`
    broken_code_trace = RunTrace(
        run_id="wf_code_skip_01",
        workflow="code_review_pipeline",
        status=StepStatus.FAILURE,
        steps=[
            AgentStep(run_id="wf_code_skip_01", step=1, agent="planner", output="Design spec"),
            AgentStep(
                run_id="wf_code_skip_01",
                step=2,
                agent="reviewer",
                parent_step="1",
                output="Reviewed nothing",
            ),
        ],
    )
    res = WorkflowValidator().analyze(broken_code_trace)
    assert not res.skipped
    assert any(
        e.rule_match and e.rule_match.rule_id == "skipped_step_v1" and e.agent == "coder"
        for e in res.evidence
    )


def test_auto_role_inference_for_arbitrary_custom_workflow() -> None:
    """Custom unconfigured workflow with @trace_agent(role=...) auto-infers roles & detects hallucinations."""

    @agentlens.trace_agent(role="retriever")
    def fetch_policy(topic: str) -> dict[str, Any]:
        return {
            "policy": f"PostgreSQL 16 backup policy for {topic} [1].",
            "extracted_evidence": {
                "source_count": 1,
                "entity_count": 1,
                "claims": [],
                "references": ["[1]"],
                "numbers": ["16"],
                "dates": [],
            },
        }

    @agentlens.trace_agent(role="summarizer")
    def draft_memo(ctx: dict[str, Any]) -> dict[str, Any]:
        return {
            "memo": "PostgreSQL 16 partnered with ZephyrCorp, NovaCloud, and HyperionLabs [1].",
            "extracted_evidence": {
                "source_count": 1,
                "entity_count": 5,
                "claims": [],
                "references": ["[1]"],
                "numbers": ["16"],
                "dates": [],
            },
        }

    with agentlens.trace_run("unconfigured_custom_flow", sync=True) as run:
        draft_memo(fetch_policy("backups"))

    # Auto-role inference resolves custom agents cleanly without config.yaml changes
    inferred = get_topology(workflow=run.workflow, trace=run, infer_from_trace=True)
    assert inferred.primary_agent_for_role(ROLE_GATHERER) == "fetch_policy"
    assert inferred.primary_agent_for_role(ROLE_SYNTHESIZER) == "draft_memo"

    # Full evaluate_run detects hallucination on custom `draft_memo` agent
    bundle = agentlens.evaluate_run(run)
    assert bundle.priority_level == PriorityLevel.P2
    assert bundle.primary_cause == FailureCategory.REASONING
    assert bundle.primary_agent == "draft_memo"


def test_evaluate_run_full_six_analyzer_pipeline_and_causal() -> None:
    """agentlens.evaluate_run runs GroundTruth (P1), InformationLoss, Workflow, and optional causal/patch."""
    gt_trace = RunTrace(
        run_id="eval_p1_01",
        workflow="custom_qa",
        status=StepStatus.FAILURE,
        expected_output="Exact approved revenue for Q4 2025 is $14.2M across 3 regions.",
        steps=[
            AgentStep(
                run_id="eval_p1_01",
                step=1,
                agent="data_loader",
                output="Q4 2025 revenue is $14.2M across 3 regions.",
                tokens=TokenUsage(prompt=300, completion=100, total=400),
                model="gpt-4o-mini",
            ),
            AgentStep(
                run_id="eval_p1_01",
                step=2,
                agent="report_drafter",
                parent_step="1",
                output="No revenue figures were reported this year.",
                tokens=TokenUsage(prompt=500, completion=200, total=700),
                model="gpt-4o",
            ),
        ],
    )

    bundle = agentlens.evaluate_run(gt_trace, include_causal=True)
    assert bundle.priority_level == PriorityLevel.P1
    assert bundle.grounded is True
    assert bundle.primary_cause == FailureCategory.REASONING
    assert bundle.primary_agent == "report_drafter"
    assert bundle.blast_radius is not None
    assert bundle.remediation_patch is not None


def test_dashboard_state_blob_hydration_and_storage_adapter_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """dashboard/state transparently hydrates >64KB offloaded blobs and honors AGENTLENS_DB_URL."""
    db_file = tmp_path / "hydrated_state.db"
    blob_dir = tmp_path / "blobs"
    test_db = DatabaseManager(db_path=db_file)
    test_db.initialize()
    store = LocalBlobStore(base_dir=blob_dir)
    set_blob_store(store)

    orig_db = _state._db
    orig_adapter = _state._adapter
    _state._db = test_db

    try:
        giant_output = "HYDRATED_PAYLOAD::" + ("K" * 80_000)
        rt = RunTrace(
            run_id="state_blob_run_01",
            workflow="giant_rag",
            status=StepStatus.SUCCESS,
            timestamp=datetime.now(UTC),
            steps=[AgentStep(run_id="state_blob_run_01", step=1, agent="rag", output=giant_output)],
        )
        StorageWriter(test_db, blob_store=store, offload_threshold_bytes=65_536).write_run(
            Normalizer().normalize_run(rt),
            trace_json=rt.model_dump_json(),
        )

        # Raw DB row stores lightweight blob:// URI
        raw_row = test_db.get_run("state_blob_run_01", hydrate_blobs=False)
        assert raw_row is not None and "blob://local/" in str(raw_row["trace_json"])

        # dashboard.state readers transparently hydrate back to exact >80KB payload
        steps = _state.get_trace_steps("state_blob_run_01")
        assert len(steps) == 1
        assert steps[0]["output"] == giant_output

        loaded_trace = _state._load_run_trace("state_blob_run_01")
        assert loaded_trace is not None
        assert loaded_trace.steps[0].output == giant_output

        # Verify PostgreSQL adapter also supports hydrate_blobs=True in mock_mode
        pg_mock = PostgreSQLStorageAdapter(
            connection_url="postgresql://user:pass@localhost:5432/agentlens",
            mock_mode=True,
        )
        pg_mock.initialize()
        pg_mock.save_run(
            Normalizer().normalize_run(rt),
            trace_json=str(raw_row["trace_json"]),
        )
        pg_hydrated = pg_mock.get_run("state_blob_run_01", hydrate_blobs=True, blob_store=store)
        assert pg_hydrated is not None
        assert giant_output in str(pg_hydrated["trace_json"])

        # Verify reset_db + DB_PATH resolves via get_storage_adapter
        _state.reset_db()
        monkeypatch.setenv("DB_PATH", str(db_file))
        monkeypatch.delenv("AGENTLENS_DB_URL", raising=False)
        monkeypatch.delenv("DATABASE_URL", raising=False)
        resolved_db = _state.get_db()
        assert Path(resolved_db.db_path) == db_file
    finally:
        set_blob_store(None)
        _state._db = orig_db
        _state._adapter = orig_adapter
        test_db.close()


def test_crewai_and_autogen_hooks_work_without_storage_or_server_libs() -> None:
    """CrewAI & AutoGen hooks import and trace cleanly in an isolated thin-client subprocess."""
    script = f"""
import json
import sys
from importlib.abc import MetaPathFinder

BLOCKED = (
    "nicegui", "fastapi", "sqlalchemy", "alembic", "langchain", "langgraph",
    "numpy", "dashboard", "api", "analyzers", "storage", "normalizer",
)

class _Blocker(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in BLOCKED:
            raise ModuleNotFoundError(f"Blocked: {{fullname}}", name=fullname)
        return None

sys.meta_path.insert(0, _Blocker())
sys.path.insert(0, {str(ROOT)!r})

from agentlens.integrations.crewai import AgentLensCrewHook
from agentlens.integrations.autogen import AgentLensAutoGenHook

crew_hook = AgentLensCrewHook(workflow="thin_crew", save_to_db=True)
crew_hook.task_callback({{"raw": "Crew finding [1]", "description": "Research"}})
crew_trace = crew_hook.get_trace()

ag_hook = AgentLensAutoGenHook(workflow="thin_autogen", save_to_db=True)
ag_hook.record_message(sender="planner", recipient="coder", message="Implement feature X")
ag_trace = ag_hook.get_trace()

print(json.dumps({{
    "crew_steps": len(crew_trace.steps),
    "ag_steps": len(ag_trace.steps),
    "storage_loaded": "storage" in sys.modules,
}}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["crew_steps"] == 1
    assert payload["ag_steps"] == 1
    assert payload["storage_loaded"] is False
