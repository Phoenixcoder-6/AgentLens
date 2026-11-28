"""
tests/test_multitenancy.py — Multi-Tenant Schema and Storage Isolation Tests
=============================================================================
Day 71: Verifies multi-tenancy contracts across schema models, converters,
normalizers, SQLite database manager, and PostgreSQL storage adapter.
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime

from normalizer.normalizer import Normalizer
from schema.models import (
    AgentStep,
    AnalysisBundle,
    FailureCategory,
    NodeType,
    PriorityLevel,
    RunTrace,
    StepStatus,
)
from schema.span import SpanType, TraceSpan, spans_to_steps, steps_to_spans
from storage.db import DatabaseManager
from storage.postgres_adapter import PostgreSQLStorageAdapter
from storage.sqlite_adapter import SQLiteStorageAdapter


def test_default_tenant_assignment() -> None:
    """Verify default tenant_id and org_id are 'default' on schema models."""
    step = AgentStep(
        run_id="run_test",
        step=1,
        agent="agent_a",
        node_type=NodeType.LLM,
        input="hello",
        output="world",
    )
    assert step.tenant_id == "default"
    assert step.org_id == "default"

    run = RunTrace(
        run_id="run_test",
        workflow="wf_test",
        timestamp=datetime.now(UTC),
        status=StepStatus.SUCCESS,
        total_latency_ms=12.5,
        total_tokens=100,
        steps=[step],
    )
    assert run.tenant_id == "default"
    assert run.org_id == "default"

    analysis = AnalysisBundle(
        run_id="run_test",
        primary_cause=FailureCategory.UNKNOWN,
        priority_level=PriorityLevel.P5,
        grounded=False,
    )
    assert analysis.tenant_id == "default"
    assert analysis.org_id == "default"

    span = TraceSpan(
        span_id="span_1",
        trace_id="run_test",
        name="agent_a",
        span_type=SpanType.AGENT,
    )
    assert span.tenant_id == "default"
    assert span.org_id == "default"


def test_span_converters_tenant_propagation() -> None:
    """Verify bidirectional converters preserve tenant_id and org_id across spans and steps."""
    step = AgentStep(
        run_id="run_custom",
        step=1,
        agent="planner",
        node_type=NodeType.LLM,
        input="plan",
        output="done",
        tenant_id="tenant_acme",
        org_id="org_acme_engineering",
        tool_calls=[{"name": "calculator", "args": {"expr": "1+1"}}],
    )

    # steps -> spans
    spans = steps_to_spans([step], run_id="run_custom")
    assert len(spans) == 2  # agent span + child tool span
    for s in spans:
        assert s.tenant_id == "tenant_acme"
        assert s.org_id == "org_acme_engineering"

    # spans -> steps
    reconstructed_steps = spans_to_steps(spans, run_id="run_custom")
    assert len(reconstructed_steps) == 1
    rec_step = reconstructed_steps[0]
    assert rec_step.tenant_id == "tenant_acme"
    assert rec_step.org_id == "org_acme_engineering"
    assert len(rec_step.tool_calls) == 1


def test_normalizer_tenant_propagation() -> None:
    """Verify Normalizer propagates tenant_id and org_id to NormalizedStep and NormalizedRun."""
    step = AgentStep(
        run_id="run_norm",
        step=1,
        agent="worker",
        node_type=NodeType.LLM,
        input="task",
        output="result",
        tenant_id="tenant_cyber",
        org_id="org_security",
    )
    run = RunTrace(
        run_id="run_norm",
        workflow="audit",
        timestamp=datetime.now(UTC),
        status=StepStatus.SUCCESS,
        total_latency_ms=25.0,
        total_tokens=200,
        steps=[step],
        tenant_id="tenant_cyber",
        org_id="org_security",
    )

    normalizer = Normalizer()
    norm_step = normalizer.normalize_step(step)
    assert norm_step.tenant_id == "tenant_cyber"
    assert norm_step.org_id == "org_security"

    norm_run = normalizer.normalize_run(run)
    assert norm_run.tenant_id == "tenant_cyber"
    assert norm_run.org_id == "org_security"
    assert norm_run.steps[0].tenant_id == "tenant_cyber"
    assert norm_run.steps[0].org_id == "org_security"


def test_database_row_level_isolation_list_runs() -> None:
    """Verify list_runs strictly partitions results by tenant_id."""
    db = DatabaseManager(":memory:")
    db.initialize()

    # Seed runs for tenant_alpha and tenant_beta
    db.insert_run(
        run_id="run_alpha_1",
        workflow="wf_alpha",
        timestamp="2026-01-01T00:00:00Z",
        status="success",
        total_latency_ms=10.0,
        total_tokens=100,
        schema_version="2.1",
        tenant_id="tenant_alpha",
        org_id="org_alpha",
    )
    db.insert_run(
        run_id="run_alpha_2",
        workflow="wf_alpha",
        timestamp="2026-01-01T00:01:00Z",
        status="success",
        total_latency_ms=12.0,
        total_tokens=150,
        schema_version="2.1",
        tenant_id="tenant_alpha",
        org_id="org_alpha",
    )
    db.insert_run(
        run_id="run_beta_1",
        workflow="wf_beta",
        timestamp="2026-01-01T00:02:00Z",
        status="success",
        total_latency_ms=15.0,
        total_tokens=200,
        schema_version="2.1",
        tenant_id="tenant_beta",
        org_id="org_beta",
    )

    alpha_runs = db.list_runs(tenant_id="tenant_alpha")
    assert len(alpha_runs) == 2
    assert {r["run_id"] for r in alpha_runs} == {"run_alpha_1", "run_alpha_2"}
    assert all(r["tenant_id"] == "tenant_alpha" for r in alpha_runs)

    beta_runs = db.list_runs(tenant_id="tenant_beta")
    assert len(beta_runs) == 1
    assert beta_runs[0]["run_id"] == "run_beta_1"
    assert beta_runs[0]["tenant_id"] == "tenant_beta"

    gamma_runs = db.list_runs(tenant_id="tenant_gamma")
    assert len(gamma_runs) == 0

    all_runs = db.list_runs()
    assert len(all_runs) == 3


def test_database_point_lookup_security_get_run() -> None:
    """Verify get_run prevents cross-tenant access when tenant_id is specified."""
    db = DatabaseManager(":memory:")
    db.initialize()

    db.insert_run(
        run_id="run_private",
        workflow="secret_agent",
        timestamp="2026-01-01T00:00:00Z",
        status="success",
        total_latency_ms=5.0,
        total_tokens=50,
        schema_version="2.1",
        tenant_id="tenant_corp_a",
        org_id="org_a",
    )

    # Valid tenant access
    record_valid = db.get_run("run_private", tenant_id="tenant_corp_a")
    assert record_valid is not None
    assert record_valid["run_id"] == "run_private"
    assert record_valid["tenant_id"] == "tenant_corp_a"

    # Cross-tenant intrusion attempt
    record_unauthorized = db.get_run("run_private", tenant_id="tenant_corp_b")
    assert record_unauthorized is None

    # Global lookup without tenant constraint
    record_global = db.get_run("run_private")
    assert record_global is not None
    assert record_global["run_id"] == "run_private"


def test_database_step_isolation() -> None:
    """Verify get_steps_for_run filters by tenant_id."""
    db = DatabaseManager(":memory:")
    db.initialize()

    db.insert_run(
        run_id="run_100",
        workflow="wf",
        timestamp="2026-01-01T00:00:00Z",
        status="success",
        total_latency_ms=10.0,
        total_tokens=100,
        schema_version="2.1",
        tenant_id="tenant_one",
    )
    db.insert_step(
        run_id="run_100",
        step=1,
        agent="agent_1",
        status="success",
        latency_ms=10.0,
        tokens_prompt=50,
        tokens_completion=50,
        tokens_total=100,
        diff_summary="",
        timestamp="2026-01-01T00:00:00Z",
        schema_version="2.1",
        tenant_id="tenant_one",
    )

    # Authorized query
    steps_auth = db.get_steps_for_run("run_100", tenant_id="tenant_one")
    assert len(steps_auth) == 1
    assert steps_auth[0]["agent"] == "agent_1"
    assert steps_auth[0]["tenant_id"] == "tenant_one"

    # Unauthorized tenant query
    steps_unauth = db.get_steps_for_run("run_100", tenant_id="tenant_two")
    assert len(steps_unauth) == 0


def test_database_analysis_and_metrics_isolation() -> None:
    """Verify analysis and metrics tables support tenant scoping."""
    db = DatabaseManager(":memory:")
    db.initialize()

    db.insert_run(
        run_id="run_anal",
        workflow="analysis_wf",
        timestamp="2026-01-01T00:00:00Z",
        status="success",
        total_latency_ms=20.0,
        total_tokens=200,
        schema_version="2.1",
        tenant_id="tenant_anal",
    )
    db.insert_analysis(
        run_id="run_anal",
        analyzer="rule_engine",
        timestamp="2026-01-01T00:00:00Z",
        schema_version="2.1",
        verdict="PASS",
        confidence=1.0,
        tenant_id="tenant_anal",
    )
    db.insert_metric(
        run_id="run_anal",
        metric_name="latency_ms",
        metric_value=20.0,
        timestamp="2026-01-01T00:00:00Z",
        schema_version="2.1",
        tenant_id="tenant_anal",
    )

    # Analysis isolation
    analysis_auth = db.get_analysis_for_run("run_anal", tenant_id="tenant_anal")
    assert len(analysis_auth) == 1
    assert analysis_auth[0]["analyzer"] == "rule_engine"

    analysis_unauth = db.get_analysis_for_run("run_anal", tenant_id="other_tenant")
    assert len(analysis_unauth) == 0

    # Metrics isolation
    metrics_auth = db.get_metrics_for_run("run_anal", tenant_id="tenant_anal")
    assert len(metrics_auth) == 1
    assert metrics_auth[0]["metric_name"] == "latency_ms"

    metrics_unauth = db.get_metrics_for_run("run_anal", tenant_id="other_tenant")
    assert len(metrics_unauth) == 0


def test_sqlite_adapter_multitenant_workflow() -> None:
    """Verify SQLiteStorageAdapter end-to-end persists and queries with tenant_id."""
    adapter = SQLiteStorageAdapter(":memory:")
    adapter.initialize()

    step = AgentStep(
        run_id="run_sqla",
        step=1,
        agent="worker",
        node_type=NodeType.LLM,
        input="in",
        output="out",
        tenant_id="tenant_corp",
        org_id="org_corp",
    )
    run = RunTrace(
        run_id="run_sqla",
        workflow="flow",
        timestamp=datetime.now(UTC),
        status=StepStatus.SUCCESS,
        total_latency_ms=50.0,
        total_tokens=120,
        steps=[step],
        tenant_id="tenant_corp",
        org_id="org_corp",
    )

    norm_run = Normalizer().normalize_run(run)
    adapter.save_run(norm_run)

    # Query with tenant_id
    rec = adapter.get_run("run_sqla", tenant_id="tenant_corp")
    assert rec is not None
    assert rec["tenant_id"] == "tenant_corp"

    rec_wrong = adapter.get_run("run_sqla", tenant_id="intruder")
    assert rec_wrong is None

    runs_scoped = adapter.list_runs(tenant_id="tenant_corp")
    assert len(runs_scoped) == 1

    runs_empty = adapter.list_runs(tenant_id="intruder")
    assert len(runs_empty) == 0

    steps = adapter.get_steps("run_sqla", tenant_id="tenant_corp")
    assert len(steps) == 1
    assert steps[0]["tenant_id"] == "tenant_corp"


def test_postgres_adapter_multitenant_mock() -> None:
    """Verify PostgreSQLStorageAdapter enforces tenant_id in mock mode."""
    adapter = PostgreSQLStorageAdapter(
        "postgresql://user:pass@localhost:5432/agentlens", mock_mode=True
    )
    adapter.initialize()

    step = AgentStep(
        run_id="pg_run_1",
        step=1,
        agent="pg_agent",
        node_type=NodeType.LLM,
        input="req",
        output="resp",
        tenant_id="tenant_pg",
        org_id="org_pg",
    )
    run = RunTrace(
        run_id="pg_run_1",
        workflow="pg_wf",
        timestamp=datetime.now(UTC),
        status=StepStatus.SUCCESS,
        total_latency_ms=30.0,
        total_tokens=150,
        steps=[step],
        tenant_id="tenant_pg",
        org_id="org_pg",
    )
    norm_run = Normalizer().normalize_run(run)
    adapter.save_run(norm_run)

    # get_run tenant isolation
    assert adapter.get_run("pg_run_1", tenant_id="tenant_pg") is not None
    assert adapter.get_run("pg_run_1", tenant_id="other_tenant") is None

    # list_runs tenant isolation
    assert len(adapter.list_runs(tenant_id="tenant_pg")) == 1
    assert len(adapter.list_runs(tenant_id="other_tenant")) == 0

    # get_steps tenant isolation
    assert len(adapter.get_steps("pg_run_1", tenant_id="tenant_pg")) == 1
    assert len(adapter.get_steps("pg_run_1", tenant_id="other_tenant")) == 0


def test_sqlite_backward_compatibility_migration() -> None:
    """Verify existing database without tenant columns is seamlessly migrated upon initialize()."""
    conn = sqlite3.connect(":memory:")
    # Create legacy table structure without tenant_id or org_id
    conn.execute(
        """
        CREATE TABLE runs (
            run_id           TEXT PRIMARY KEY,
            workflow         TEXT NOT NULL,
            timestamp        TEXT NOT NULL,
            status           TEXT NOT NULL,
            total_latency_ms REAL DEFAULT 0.0,
            total_tokens     INTEGER DEFAULT 0,
            schema_version   TEXT NOT NULL,
            trace_path       TEXT,
            trace_json       TEXT,
            expected_output  TEXT
        );
        """
    )
    conn.execute(
        """
        INSERT INTO runs (run_id, workflow, timestamp, status, schema_version)
        VALUES ('legacy_run_01', 'legacy_wf', '2025-12-01T00:00:00Z', 'SUCCESS', '1.0');
        """
    )

    db = DatabaseManager(":memory:")
    # Run migration on the existing connection
    db._migrate_tenant_columns(conn)

    cursor = conn.execute("SELECT tenant_id, org_id FROM runs WHERE run_id = 'legacy_run_01';")
    row = cursor.fetchone()
    assert row[0] == "default"
    assert row[1] == "default"

    # Verify indices were created in db.initialize()
    db.initialize()
    with db.connection() as c:
        idx_rows = c.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index' AND name LIKE '%tenant%';"
        ).fetchall()
        idx_names = {r["name"] for r in idx_rows}
        assert "idx_runs_tenant_timestamp" in idx_names
        assert "idx_runs_tenant_run_id" in idx_names
