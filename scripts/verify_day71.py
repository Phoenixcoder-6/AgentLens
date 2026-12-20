"""
scripts/verify_day71.py — Day 71 Multi-Tenant Schema & Storage Isolation Release Gate
=====================================================================================
Phase E: Data Durability, Storage Reliability & SRE Final Release Gate

Checks:
  1. Canonical Schema Multi-Tenant Contracts (tenant_id and org_id default to 'default').
  2. Hierarchical Span & Step Bidirectional Converters propagate tenant_id and org_id.
  3. Normalizer preserves tenant_id and org_id across step and run normalization.
  4. SQLite DDL & Compound Indices (idx_runs_tenant_timestamp, idx_runs_tenant_run_id, etc.).
  5. DatabaseManager Multi-Tenant Row-Level Isolation in list_runs and point-lookup get_run.
  6. DatabaseManager Step, Analysis & Metrics Multi-Tenant Isolation.
  7. Seamless SQLite Auto-Migration for Legacy Single-Tenant Databases.
  8. PostgreSQL Storage Adapter Multi-Tenant Partitioning (Mock Engine).
"""

# ruff: noqa: E402

from __future__ import annotations

import sqlite3
import sys
from datetime import UTC, datetime
from pathlib import Path

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from normalizer.normalizer import NormalizedRun, NormalizedStep, Normalizer
from schema.models import (
    AgentStep,
    AnalysisBundle,
    FailureCategory,
    NodeType,
    PriorityLevel,
    RunTrace,
    StepStatus,
    TokenUsage,
)
from schema.span import SpanType, TraceSpan, spans_to_steps, steps_to_spans
from storage.db import DatabaseManager
from storage.postgres_adapter import PostgreSQLStorageAdapter


def check_1_canonical_schema_contracts() -> bool:
    """Check 1: Verify tenant_id and org_id exist and default to 'default' on all models."""
    print("\n[Check 1/8] Canonical Schema Multi-Tenant Contracts...")

    step = AgentStep(
        run_id="run_c1",
        step=1,
        agent="agent_1",
        node_type=NodeType.LLM,
        input="in",
        output="out",
    )
    if step.tenant_id != "default" or step.org_id != "default":
        print(f"FAIL: AgentStep defaults incorrect: tenant={step.tenant_id}, org={step.org_id}")
        return False

    run = RunTrace(
        run_id="run_c1",
        workflow="wf_c1",
        timestamp=datetime.now(UTC),
        status=StepStatus.SUCCESS,
        total_latency_ms=10.0,
        total_tokens=50,
        steps=[step],
    )
    if run.tenant_id != "default" or run.org_id != "default":
        print(f"FAIL: RunTrace defaults incorrect: tenant={run.tenant_id}, org={run.org_id}")
        return False

    bundle = AnalysisBundle(
        run_id="run_c1",
        primary_cause=FailureCategory.UNKNOWN,
        priority_level=PriorityLevel.P5,
        grounded=False,
    )
    if bundle.tenant_id != "default" or bundle.org_id != "default":
        print(
            f"FAIL: AnalysisBundle defaults incorrect: tenant={bundle.tenant_id}, org={bundle.org_id}"
        )
        return False

    span = TraceSpan(
        span_id="span_c1",
        trace_id="run_c1",
        name="agent_1",
        span_type=SpanType.AGENT,
    )
    if span.tenant_id != "default" or span.org_id != "default":
        print(f"FAIL: TraceSpan defaults incorrect: tenant={span.tenant_id}, org={span.org_id}")
        return False

    norm_step = NormalizedStep(
        schema_version="2.1",
        run_id="run_c1",
        step=1,
        agent="agent_1",
        input_state={},
        filtered_state={},
        output_state={},
        latency_ms=10.0,
        tokens=TokenUsage(),
        status=StepStatus.SUCCESS,
        error=None,
        timestamp=datetime.now(UTC),
        diff_summary="",
        raw_input="",
        raw_output="",
    )
    if norm_step.tenant_id != "default" or norm_step.org_id != "default":
        print(
            f"FAIL: NormalizedStep defaults incorrect: tenant={norm_step.tenant_id}, org={norm_step.org_id}"
        )
        return False

    norm_run = NormalizedRun(
        schema_version="2.1",
        run_id="run_c1",
        workflow="wf_c1",
        timestamp=datetime.now(UTC),
        status=StepStatus.SUCCESS,
        total_latency_ms=10.0,
        total_tokens=50,
    )
    if norm_run.tenant_id != "default" or norm_run.org_id != "default":
        print(
            f"FAIL: NormalizedRun defaults incorrect: tenant={norm_run.tenant_id}, org={norm_run.org_id}"
        )
        return False

    print(
        "PASS: All canonical schema models uphold tenant_id='default' and org_id='default' contracts."
    )
    return True


def check_2_span_converters_propagation() -> bool:
    """Check 2: Verify bidirectional span converters propagate tenant_id and org_id."""
    print("\n[Check 2/8] Hierarchical Span & Step Bidirectional Converters...")

    step = AgentStep(
        run_id="run_conv",
        step=1,
        agent="orchestrator",
        node_type=NodeType.LLM,
        input="initiate",
        output="dispatched",
        tenant_id="tenant_enterprise_x",
        org_id="org_devops",
        tool_calls=[{"name": "deploy_tool", "args": {"env": "prod"}}],
    )

    spans = steps_to_spans([step], run_id="run_conv")
    if len(spans) != 2:
        print(f"FAIL: Expected 2 spans (agent + tool), got {len(spans)}")
        return False

    for s in spans:
        if s.tenant_id != "tenant_enterprise_x" or s.org_id != "org_devops":
            print(
                f"FAIL: Span {s.span_id} has wrong tenant/org: tenant={s.tenant_id}, org={s.org_id}"
            )
            return False

    reconstructed_steps = spans_to_steps(spans, run_id="run_conv")
    if len(reconstructed_steps) != 1:
        print(f"FAIL: Expected 1 reconstructed step, got {len(reconstructed_steps)}")
        return False

    r_step = reconstructed_steps[0]
    if r_step.tenant_id != "tenant_enterprise_x" or r_step.org_id != "org_devops":
        print(
            f"FAIL: Reconstructed step lost tenant/org: tenant={r_step.tenant_id}, org={r_step.org_id}"
        )
        return False

    print(
        "PASS: Bidirectional span converters cleanly propagate tenant_id and org_id without data loss."
    )
    return True


def check_3_normalizer_propagation() -> bool:
    """Check 3: Verify Normalizer propagates tenant_id and org_id."""
    print("\n[Check 3/8] Normalizer Multi-Tenant Propagation...")

    step = AgentStep(
        run_id="run_norm_gate",
        step=1,
        agent="auditor",
        node_type=NodeType.LLM,
        input="audit",
        output="clean",
        tenant_id="tenant_fintech",
        org_id="org_compliance",
    )
    run = RunTrace(
        run_id="run_norm_gate",
        workflow="compliance_wf",
        timestamp=datetime.now(UTC),
        status=StepStatus.SUCCESS,
        total_latency_ms=15.0,
        total_tokens=80,
        steps=[step],
        tenant_id="tenant_fintech",
        org_id="org_compliance",
    )

    norm = Normalizer()
    norm_step = norm.normalize_step(step)
    if norm_step.tenant_id != "tenant_fintech" or norm_step.org_id != "org_compliance":
        print(f"FAIL: Normalizer step tenant mismatch: {norm_step.tenant_id}, {norm_step.org_id}")
        return False

    norm_run = norm.normalize_run(run)
    if norm_run.tenant_id != "tenant_fintech" or norm_run.org_id != "org_compliance":
        print(f"FAIL: Normalizer run tenant mismatch: {norm_run.tenant_id}, {norm_run.org_id}")
        return False

    print(
        "PASS: Normalizer preserves tenant_id and org_id on both NormalizedStep and NormalizedRun."
    )
    return True


def check_4_sqlite_ddl_and_indices() -> bool:
    """Check 4: Verify SQLite tables and compound tenant indices."""
    print("\n[Check 4/8] SQLite Table DDL & Compound Tenant Indices...")

    db = DatabaseManager(":memory:")
    db.initialize()

    with db.connection() as conn:
        # Check column presence
        for table in ("runs", "steps", "analysis", "metrics"):
            cols = {r["name"] for r in conn.execute(f"PRAGMA table_info({table});").fetchall()}
            if "tenant_id" not in cols or "org_id" not in cols:
                print(f"FAIL: Table {table} missing tenant columns: {cols}")
                return False

        # Check indices
        idx_rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index' AND name LIKE '%tenant%';"
        ).fetchall()
        idx_names = {r["name"] for r in idx_rows}
        required_indices = {
            "idx_runs_tenant_timestamp",
            "idx_runs_tenant_run_id",
            "idx_steps_tenant_run_id",
            "idx_analysis_tenant_run_id",
            "idx_metrics_tenant_run_id",
        }
        missing = required_indices - idx_names
        if missing:
            print(f"FAIL: Missing compound tenant indices: {missing}")
            return False

    print("PASS: All SQLite tables and compound tenant indices are initialized properly.")
    return True


def check_5_database_row_level_isolation() -> bool:
    """Check 5: Verify DatabaseManager row-level isolation for runs."""
    print("\n[Check 5/8] DatabaseManager Multi-Tenant Row-Level Isolation (list_runs & get_run)...")

    db = DatabaseManager(":memory:")
    db.initialize()

    # Seed 3 runs across 2 tenants
    db.insert_run(
        "run_a1", "wf_a", "2026-01-01T00:00:00Z", "success", 10.0, 100, "2.1", tenant_id="tenant_a"
    )
    db.insert_run(
        "run_a2", "wf_a", "2026-01-01T00:01:00Z", "success", 12.0, 120, "2.1", tenant_id="tenant_a"
    )
    db.insert_run(
        "run_b1", "wf_b", "2026-01-01T00:02:00Z", "success", 14.0, 140, "2.1", tenant_id="tenant_b"
    )

    # list_runs isolation
    runs_a = db.list_runs(tenant_id="tenant_a")
    if len(runs_a) != 2 or not all(r["tenant_id"] == "tenant_a" for r in runs_a):
        print(f"FAIL: list_runs(tenant_id='tenant_a') returned invalid count: {len(runs_a)}")
        return False

    runs_b = db.list_runs(tenant_id="tenant_b")
    if len(runs_b) != 1 or runs_b[0]["tenant_id"] != "tenant_b":
        print(f"FAIL: list_runs(tenant_id='tenant_b') returned invalid result: {runs_b}")
        return False

    runs_c = db.list_runs(tenant_id="tenant_c")
    if len(runs_c) != 0:
        print(f"FAIL: list_runs(tenant_id='tenant_c') should be empty, got {len(runs_c)}")
        return False

    # Point-lookup isolation
    if db.get_run("run_a1", tenant_id="tenant_a") is None:
        print("FAIL: get_run failed for authorized tenant")
        return False

    if db.get_run("run_a1", tenant_id="tenant_b") is not None:
        print("FAIL: get_run leaked record to unauthorized tenant_b!")
        return False

    print("PASS: list_runs and get_run strictly enforce multi-tenant row-level boundaries.")
    return True


def check_6_steps_analysis_metrics_isolation() -> bool:
    """Check 6: Verify DatabaseManager step, analysis, and metric isolation."""
    print("\n[Check 6/8] DatabaseManager Step, Analysis & Metrics Multi-Tenant Isolation...")

    db = DatabaseManager(":memory:")
    db.initialize()

    db.insert_run(
        "run_shared", "wf", "2026-01-01T00:00:00Z", "success", 10.0, 50, "2.1", tenant_id="tenant_x"
    )
    db.insert_step(
        "run_shared",
        1,
        "agent_x",
        "success",
        10.0,
        25,
        25,
        50,
        "",
        "2026-01-01T00:00:00Z",
        "2.1",
        tenant_id="tenant_x",
    )
    db.insert_analysis(
        "run_shared",
        "diff_engine",
        "2026-01-01T00:00:00Z",
        "2.1",
        verdict="PASS",
        confidence=1.0,
        tenant_id="tenant_x",
    )
    db.insert_metric(
        "run_shared", "latency_ms", 10.0, "2026-01-01T00:00:00Z", "2.1", tenant_id="tenant_x"
    )

    # Authorized checks
    if len(db.get_steps_for_run("run_shared", tenant_id="tenant_x")) != 1:
        print("FAIL: Steps retrieval failed for authorized tenant")
        return False
    if len(db.get_analysis_for_run("run_shared", tenant_id="tenant_x")) != 1:
        print("FAIL: Analysis retrieval failed for authorized tenant")
        return False
    if len(db.get_metrics_for_run("run_shared", tenant_id="tenant_x")) != 1:
        print("FAIL: Metrics retrieval failed for authorized tenant")
        return False

    # Cross-tenant intrusion checks
    if len(db.get_steps_for_run("run_shared", tenant_id="intruder")) != 0:
        print("FAIL: Steps leaked to unauthorized tenant!")
        return False
    if len(db.get_analysis_for_run("run_shared", tenant_id="intruder")) != 0:
        print("FAIL: Analysis leaked to unauthorized tenant!")
        return False
    if len(db.get_metrics_for_run("run_shared", tenant_id="intruder")) != 0:
        print("FAIL: Metrics leaked to unauthorized tenant!")
        return False

    print("PASS: Steps, analyses, and metrics are strictly isolated by tenant_id.")
    return True


def check_7_backward_compatible_auto_migration() -> bool:
    """Check 7: Verify SQLite auto-migration upgrades legacy single-tenant databases."""
    print("\n[Check 7/8] Seamless SQLite Auto-Migration for Legacy Single-Tenant Databases...")

    conn = sqlite3.connect(":memory:")
    # Legacy tables without tenant_id or org_id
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
        VALUES ('legacy_run_v1', 'legacy_flow', '2025-11-01T00:00:00Z', 'SUCCESS', '1.0');
        """
    )

    db = DatabaseManager(":memory:")
    db._migrate_tenant_columns(conn)

    row = conn.execute(
        "SELECT tenant_id, org_id FROM runs WHERE run_id = 'legacy_run_v1';"
    ).fetchone()
    if row[0] != "default" or row[1] != "default":
        print(f"FAIL: Legacy row default values incorrect: {row}")
        return False

    print(
        "PASS: Legacy SQLite database upgraded seamlessly with tenant_id='default' and org_id='default'."
    )
    return True


def check_8_postgres_adapter_multitenancy() -> bool:
    """Check 8: Verify PostgreSQL Storage Adapter multi-tenant partitioning in mock mode."""
    print("\n[Check 8/8] PostgreSQL Storage Adapter Multi-Tenant Partitioning (Mock Mode)...")

    adapter = PostgreSQLStorageAdapter(
        "postgresql://user:pass@localhost:5432/agentlens", mock_mode=True
    )
    adapter.initialize()

    step = AgentStep(
        run_id="pg_test_run",
        step=1,
        agent="pg_worker",
        node_type=NodeType.LLM,
        input="input",
        output="output",
        tenant_id="tenant_cloud_9",
        org_id="org_cloud_infra",
    )
    run = RunTrace(
        run_id="pg_test_run",
        workflow="pg_cloud_flow",
        timestamp=datetime.now(UTC),
        status=StepStatus.SUCCESS,
        total_latency_ms=45.0,
        total_tokens=90,
        steps=[step],
        tenant_id="tenant_cloud_9",
        org_id="org_cloud_infra",
    )
    norm_run = Normalizer().normalize_run(run)
    adapter.save_run(norm_run)

    # get_run check
    if adapter.get_run("pg_test_run", tenant_id="tenant_cloud_9") is None:
        print("FAIL: PG adapter get_run failed for authorized tenant")
        return False
    if adapter.get_run("pg_test_run", tenant_id="other_tenant") is not None:
        print("FAIL: PG adapter leaked run to unauthorized tenant")
        return False

    # list_runs check
    if len(adapter.list_runs(tenant_id="tenant_cloud_9")) != 1:
        print("FAIL: PG adapter list_runs failed for authorized tenant")
        return False
    if len(adapter.list_runs(tenant_id="other_tenant")) != 0:
        print("FAIL: PG adapter list_runs returned records for wrong tenant")
        return False

    # get_steps check
    if len(adapter.get_steps("pg_test_run", tenant_id="tenant_cloud_9")) != 1:
        print("FAIL: PG adapter get_steps failed for authorized tenant")
        return False
    if len(adapter.get_steps("pg_test_run", tenant_id="other_tenant")) != 0:
        print("FAIL: PG adapter get_steps leaked steps to wrong tenant")
        return False

    print("PASS: PostgreSQL Storage Adapter correctly isolates tenants across all operations.")
    return True


def main() -> int:
    print("=" * 80)
    print("AGENTLENS DAY 71 VERIFICATION GATE: MULTI-TENANT SCHEMA & STORAGE ISOLATION")
    print("=" * 80)

    checks = [
        check_1_canonical_schema_contracts,
        check_2_span_converters_propagation,
        check_3_normalizer_propagation,
        check_4_sqlite_ddl_and_indices,
        check_5_database_row_level_isolation,
        check_6_steps_analysis_metrics_isolation,
        check_7_backward_compatible_auto_migration,
        check_8_postgres_adapter_multitenancy,
    ]

    passed = 0
    for idx, check_fn in enumerate(checks, 1):
        try:
            if check_fn():
                passed += 1
            else:
                print(f"\nABORTING: Check {idx} failed.")
                return 1
        except Exception as exc:
            print(f"\nCRITICAL ERROR in Check {idx} ({check_fn.__name__}): {exc}")
            import traceback

            traceback.print_exc()
            return 1

    print("\n" + "=" * 80)
    print(f"DAY 71 VERIFICATION GATE COMPLETE: {passed}/{len(checks)} CHECKS PASSED.")
    print("STATUS: RELEASE READY - Multi-Tenant Schema & Storage Isolation Certified.")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    sys.exit(main())
