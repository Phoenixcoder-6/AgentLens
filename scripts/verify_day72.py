"""
scripts/verify_day72.py — Day 72 Scoped API Authentication & JWT Token Engine Release Gate
========================================================================================
Phase E: Data Durability, Storage Reliability & SRE Final Release Gate

Checks:
  1. Zero-Dependency RFC 7519 HMAC-SHA256 JWT Token Engine (creation, claims & decoding).
  2. Granular Permission Scopes & Evaluator (ApiScope enum, exact matching, wildcard *).
  3. HTTP 401 Unauthorized Enforcement (missing credentials, expired tokens, forged signatures).
  4. HTTP 403 Forbidden Scope Enforcement (RBAC on analyze, metrics, traces, and runs).
  5. API Key Header Authentication (X-API-Key / X-AgentLens-Key validation & lookup).
  6. Multi-Tenant Context Injection & Row-Level Run Isolation via API.
  7. Frictionless Zero-Downtime Development Bypass Mode (backward-compatible fallback).
  8. OTLP Ingestion Tenant Tagging & Security Pipeline Integration.
"""

# ruff: noqa: E402

from __future__ import annotations

import os
import sys
from datetime import UTC, datetime
from pathlib import Path

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fastapi import FastAPI
from fastapi.testclient import TestClient

import dashboard.state as _state
from api.auth import (
    DEFAULT_DEV_PRINCIPAL,
    ApiScope,
    InvalidTokenError,
    SecurityPrincipal,
    clear_api_keys,
    create_access_token,
    decode_access_token,
    is_auth_enabled,
    register_api_key,
)
from api.router import otlp_router, router


def _create_test_app() -> TestClient:
    """Create a FastAPI TestClient mounting the AgentLens router and otlp router."""
    app = FastAPI(title="AgentLens Verification App")
    app.include_router(router, prefix="/api")
    app.include_router(otlp_router, prefix="/api")
    return TestClient(app)


def check_1_jwt_token_engine() -> bool:
    """Check 1: Verify RFC 7519 HMAC-SHA256 token creation, encoding, and claims decoding."""
    print("\n[Check 1/8] Zero-Dependency RFC 7519 HMAC-SHA256 JWT Token Engine...")

    secret = "day72-verification-secret-32-chars-ok"
    token = create_access_token(
        user_id="alice_admin",
        tenant_id="tenant_aerospace",
        org_id="org_defense",
        scopes=[ApiScope.RUNS_READ, ApiScope.ANALYSIS_WRITE],
        expires_in=3600,
        secret_key=secret,
    )

    parts = token.split(".")
    if len(parts) != 3:
        print(f"FAIL: JWT must have 3 dot-separated parts, got {len(parts)}")
        return False

    principal = decode_access_token(token, secret_key=secret)
    if principal.user_id != "alice_admin":
        print(f"FAIL: Expected user_id alice_admin, got {principal.user_id}")
        return False
    if principal.tenant_id != "tenant_aerospace":
        print(f"FAIL: Expected tenant_id tenant_aerospace, got {principal.tenant_id}")
        return False
    if principal.org_id != "org_defense":
        print(f"FAIL: Expected org_id org_defense, got {principal.org_id}")
        return False
    if ApiScope.RUNS_READ.value not in principal.scopes:
        print(f"FAIL: Missing runs:read in scopes: {principal.scopes}")
        return False

    # Check tampering rejection
    tampered_token = parts[0] + "." + parts[1] + ".invalidSignatureB64"
    try:
        decode_access_token(tampered_token, secret_key=secret)
        print("FAIL: Tampered signature did not raise InvalidTokenError")
        return False
    except InvalidTokenError:
        pass

    # Check wrong secret rejection
    try:
        decode_access_token(token, secret_key="wrong-secret-key-00000000000")
        print("FAIL: Decoding with wrong secret did not raise InvalidTokenError")
        return False
    except InvalidTokenError:
        pass

    print("PASS: HMAC-SHA256 JWT tokens encode, sign, decode, and verify correctly.")
    return True


def check_2_granular_scopes() -> bool:
    """Check 2: Verify ApiScope definitions and SecurityPrincipal permission evaluation."""
    print("\n[Check 2/8] Granular Permission Scopes & SecurityPrincipal Evaluator...")

    # Test individual scopes
    principal = SecurityPrincipal(
        user_id="analyst_bob",
        tenant_id="tenant_finance",
        scopes=["runs:read", "analysis:read"],
    )

    if not principal.has_scope("runs:read"):
        print("FAIL: principal should have runs:read")
        return False
    if not principal.has_scope("analysis:read"):
        print("FAIL: principal should have analysis:read")
        return False
    if principal.has_scope("analysis:write"):
        print("FAIL: principal should NOT have analysis:write")
        return False
    if principal.has_scope("traces:write"):
        print("FAIL: principal should NOT have traces:write")
        return False

    # Test wildcard *
    admin_principal = SecurityPrincipal(
        user_id="root",
        tenant_id="default",
        scopes=["*"],
    )
    for scope in [
        ApiScope.TRACES_WRITE,
        ApiScope.RUNS_READ,
        ApiScope.ANALYSIS_WRITE,
        ApiScope.METRICS_READ,
    ]:
        if not admin_principal.has_scope(scope.value):
            print(f"FAIL: Wildcard principal must have scope {scope.value}")
            return False

    print("PASS: ApiScope and wildcard permission evaluators operate accurately.")
    return True


def check_3_http_401_unauthorized() -> bool:
    """Check 3: Verify HTTP 401 on missing auth, expired tokens, and forged headers."""
    print("\n[Check 3/8] HTTP 401 Unauthorized Enforcement...")

    os.environ["AGENTLENS_AUTH_ENABLED"] = "true"
    client = _create_test_app()

    try:
        # 1. Missing Authorization header
        resp = client.get("/api/runs")
        if resp.status_code != 401:
            print(f"FAIL: Missing auth expected 401, got {resp.status_code}")
            return False

        # 2. Expired token
        expired_token = create_access_token(
            user_id="ghost",
            expires_in=-300,  # 5 minutes in the past
        )
        resp_exp = client.get(
            "/api/runs",
            headers={"Authorization": f"Bearer {expired_token}"},
        )
        if resp_exp.status_code != 401 or "expired" not in resp_exp.json()["detail"].lower():
            print(
                f"FAIL: Expired token expected 401 with 'expired', got {resp_exp.status_code}: {resp_exp.text}"
            )
            return False

        # 3. Forged token
        forged_token = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiJmb3JnZWQifQ.invalidsig"
        resp_forged = client.get(
            "/api/runs",
            headers={"Authorization": f"Bearer {forged_token}"},
        )
        if resp_forged.status_code != 401:
            print(f"FAIL: Forged token expected 401, got {resp_forged.status_code}")
            return False

        # 4. Malformed Authorization header
        resp_malformed = client.get(
            "/api/runs",
            headers={"Authorization": "Basic invalid_format"},
        )
        if resp_malformed.status_code != 401:
            print(f"FAIL: Malformed header expected 401, got {resp_malformed.status_code}")
            return False

    finally:
        os.environ.pop("AGENTLENS_AUTH_ENABLED", None)

    print("PASS: HTTP 401 enforced on missing, expired, forged, and malformed auth.")
    return True


def check_4_http_403_forbidden_scopes() -> bool:
    """Check 4: Verify HTTP 403 on insufficient scope across diverse endpoints."""
    print("\n[Check 4/8] HTTP 403 Forbidden Scope-Based Access Control...")

    os.environ["AGENTLENS_AUTH_ENABLED"] = "true"
    client = _create_test_app()

    try:
        # Token with ONLY runs:read
        read_only_token = create_access_token(
            user_id="reader_1",
            scopes=[ApiScope.RUNS_READ],
        )
        headers = {"Authorization": f"Bearer {read_only_token}"}

        # 1. Accessing runs:read should succeed (HTTP 200)
        resp_read = client.get("/api/runs", headers=headers)
        if resp_read.status_code != 200:
            print(
                f"FAIL: runs:read token should access /api/runs (200), got {resp_read.status_code}"
            )
            return False

        # 2. Accessing analysis:write on /api/analyze/{run_id} should return 403 Forbidden
        resp_write = client.post("/api/analyze/mock_run_999", headers=headers)
        if (
            resp_write.status_code != 403
            or "insufficient" not in resp_write.json()["detail"].lower()
        ):
            print(
                f"FAIL: runs:read token on analyze expected 403 Insufficient, got {resp_write.status_code}: {resp_write.text}"
            )
            return False

        # 3. Accessing traces:write on /api/v1/traces should return 403 Forbidden
        resp_otlp = client.post("/api/v1/traces", json={"resourceSpans": []}, headers=headers)
        if resp_otlp.status_code != 403:
            print(f"FAIL: runs:read token on /v1/traces expected 403, got {resp_otlp.status_code}")
            return False

        # 4. Token WITH analysis:write should not get 403 on analyze
        writer_token = create_access_token(
            user_id="writer_1",
            scopes=[ApiScope.ANALYSIS_WRITE],
        )
        resp_allowed = client.post(
            "/api/analyze/mock_run_999",
            headers={"Authorization": f"Bearer {writer_token}"},
        )
        # Should be 200, 202, or 404 (if run not found), but definitely NOT 403
        if resp_allowed.status_code == 403:
            print(
                f"FAIL: analysis:write token received 403 Forbidden unexpectedly: {resp_allowed.text}"
            )
            return False

    finally:
        os.environ.pop("AGENTLENS_AUTH_ENABLED", None)

    print("PASS: HTTP 403 enforced on all unauthorized scope attempts.")
    return True


def check_5_api_key_auth() -> bool:
    """Check 5: Verify API key header authentication and registry."""
    print("\n[Check 5/8] API Key Header Authentication & Registry...")

    os.environ["AGENTLENS_AUTH_ENABLED"] = "true"
    clear_api_keys()
    client = _create_test_app()

    try:
        # Register a valid API key
        register_api_key(
            key="ak_live_health_corp_secret_777",
            user_id="health_svc",
            tenant_id="tenant_healthcare",
            scopes=[ApiScope.METRICS_READ, ApiScope.RUNS_READ],
        )

        # 1. Unregistered API key -> 401
        resp_bad = client.get(
            "/api/metrics",
            headers={"X-API-Key": "ak_invalid_bogus_key"},
        )
        if resp_bad.status_code != 401:
            print(f"FAIL: Invalid API key expected 401, got {resp_bad.status_code}")
            return False

        # 2. Valid API key with X-API-Key header -> 200
        resp_valid = client.get(
            "/api/metrics",
            headers={"X-API-Key": "ak_live_health_corp_secret_777"},
        )
        if resp_valid.status_code != 200:
            print(
                f"FAIL: Valid X-API-Key expected 200, got {resp_valid.status_code}: {resp_valid.text}"
            )
            return False

        # 3. Valid API key with X-AgentLens-Key header -> 200
        resp_alt = client.get(
            "/api/metrics",
            headers={"X-AgentLens-Key": "ak_live_health_corp_secret_777"},
        )
        if resp_alt.status_code != 200:
            print(
                f"FAIL: Valid X-AgentLens-Key expected 200, got {resp_alt.status_code}: {resp_alt.text}"
            )
            return False

        # 4. Valid API key attempting write without scope -> 403
        resp_denied = client.post(
            "/api/analyze/r1",
            headers={"X-API-Key": "ak_live_health_corp_secret_777"},
        )
        if resp_denied.status_code != 403:
            print(
                f"FAIL: API key without analysis:write expected 403, got {resp_denied.status_code}"
            )
            return False

    finally:
        clear_api_keys()
        os.environ.pop("AGENTLENS_AUTH_ENABLED", None)

    print("PASS: API keys authenticate and enforce permissions via X-API-Key and X-AgentLens-Key.")
    return True


def check_6_multitenant_context_isolation() -> bool:
    """Check 6: Verify authenticated tenant_id propagation and cross-tenant row-level isolation."""
    print("\n[Check 6/8] Multi-Tenant Context Injection & Row-Level Run Isolation...")

    db = _state.get_db()
    db.initialize()

    # Seed runs for two distinct tenants with current timestamps
    now_str = datetime.now(UTC).isoformat()
    db.insert_run(
        run_id="run_iso_alpha_1",
        workflow="wf_alpha",
        timestamp=now_str,
        status="success",
        total_latency_ms=12.0,
        total_tokens=100,
        schema_version="2.1",
        tenant_id="tenant_alpha",
    )
    db.insert_run(
        run_id="run_iso_beta_1",
        workflow="wf_beta",
        timestamp=now_str,
        status="success",
        total_latency_ms=18.0,
        total_tokens=150,
        schema_version="2.1",
        tenant_id="tenant_beta",
    )

    os.environ["AGENTLENS_AUTH_ENABLED"] = "true"
    client = _create_test_app()

    try:
        token_alpha = create_access_token(
            user_id="user_alpha",
            tenant_id="tenant_alpha",
            scopes=[ApiScope.RUNS_READ],
        )

        # Tenant Alpha lists runs -> sees ONLY run_alpha
        resp_a = client.get("/api/runs", headers={"Authorization": f"Bearer {token_alpha}"})
        if resp_a.status_code != 200:
            print(f"FAIL: List runs for tenant_alpha failed: {resp_a.status_code}")
            return False
        runs_a = resp_a.json() if isinstance(resp_a.json(), list) else resp_a.json().get("runs", [])
        alpha_ids = [r["run_id"] for r in runs_a]
        if "run_iso_alpha_1" not in alpha_ids or "run_iso_beta_1" in alpha_ids:
            print(f"FAIL: Tenant Alpha saw incorrect runs: {alpha_ids}")
            return False

        # Tenant Alpha attempts to point-lookup Tenant Beta's run -> 404 Not Found
        resp_lookup_cross = client.get(
            "/api/runs/run_iso_beta_1",
            headers={"Authorization": f"Bearer {token_alpha}"},
        )
        if resp_lookup_cross.status_code != 404:
            print(
                f"FAIL: Cross-tenant lookup should return 404, got {resp_lookup_cross.status_code}"
            )
            return False

        # Tenant Alpha point-looks up own run -> 200 OK
        resp_lookup_own = client.get(
            "/api/runs/run_iso_alpha_1",
            headers={"Authorization": f"Bearer {token_alpha}"},
        )
        if resp_lookup_own.status_code != 200:
            print(f"FAIL: Own run lookup should return 200, got {resp_lookup_own.status_code}")
            return False

        # Superuser / Admin token sees across tenants
        token_admin = create_access_token(
            user_id="super_admin",
            tenant_id="default",
            scopes=[ApiScope.WILDCARD],
        )
        resp_admin = client.get("/api/runs", headers={"Authorization": f"Bearer {token_admin}"})
        admin_runs = (
            resp_admin.json()
            if isinstance(resp_admin.json(), list)
            else resp_admin.json().get("runs", [])
        )
        admin_run_ids = [r["run_id"] for r in admin_runs]
        if "run_iso_alpha_1" not in admin_run_ids or "run_iso_beta_1" not in admin_run_ids:
            print(f"FAIL: Superuser admin did not see runs from all tenants: {admin_run_ids}")
            return False

    finally:
        os.environ.pop("AGENTLENS_AUTH_ENABLED", None)

    print("PASS: Multi-tenant context is properly isolated at list and point-lookup levels.")
    return True


def check_7_zero_downtime_dev_bypass() -> bool:
    """Check 7: Verify development bypass mode provides seamless backward compatibility."""
    print("\n[Check 7/8] Frictionless Zero-Downtime Development Bypass Mode...")

    # Ensure auth is disabled
    os.environ["AGENTLENS_AUTH_ENABLED"] = "false"
    client = _create_test_app()

    try:
        if is_auth_enabled():
            print("FAIL: is_auth_enabled() returned True when AGENTLENS_AUTH_ENABLED=false")
            return False

        # Request with zero headers succeeds with 200
        resp = client.get("/api/runs")
        if resp.status_code != 200:
            print(f"FAIL: Bypass mode should return 200 without headers, got {resp.status_code}")
            return False

        # Metrics with zero headers succeeds with 200
        resp_metrics = client.get("/api/metrics")
        if resp_metrics.status_code != 200:
            print(f"FAIL: Bypass mode metrics should return 200, got {resp_metrics.status_code}")
            return False

        # Verify DEFAULT_DEV_PRINCIPAL attributes
        if not DEFAULT_DEV_PRINCIPAL.has_scope("anything:allowed"):
            print("FAIL: DEFAULT_DEV_PRINCIPAL must have wildcard scope")
            return False
        if DEFAULT_DEV_PRINCIPAL.tenant_id != "default":
            print(
                f"FAIL: DEFAULT_DEV_PRINCIPAL tenant should be 'default', got {DEFAULT_DEV_PRINCIPAL.tenant_id}"
            )
            return False

    finally:
        os.environ.pop("AGENTLENS_AUTH_ENABLED", None)

    print(
        "PASS: Development bypass allows zero-friction local testing and complete backward compatibility."
    )
    return True


def check_8_otlp_tenant_tagging() -> bool:
    """Check 8: Verify OTLP ingestion stamps authenticated caller's tenant context."""
    print("\n[Check 8/8] OTLP Ingestion Tenant Tagging & Security Pipeline Integration...")

    os.environ["AGENTLENS_AUTH_ENABLED"] = "true"
    client = _create_test_app()

    try:
        # Ingestion token with traces:write
        token_otlp = create_access_token(
            user_id="collector_agent",
            tenant_id="tenant_cloud_telemetry",
            org_id="org_telemetry",
            scopes=[ApiScope.TRACES_WRITE],
        )

        trace_payload = {
            "resourceSpans": [
                {
                    "resource": {
                        "attributes": [
                            {"key": "service.name", "value": {"stringValue": "telemetry_svc"}}
                        ]
                    },
                    "scopeSpans": [
                        {
                            "spans": [
                                {
                                    "traceId": "4bf92f3577b34da6a3ce929d0e0e4736",
                                    "spanId": "00f067aa0ba902b7",
                                    "name": "llm_completion",
                                    "startTimeUnixNano": 1700000000000000000,
                                    "endTimeUnixNano": 1700000000100000000,
                                    "attributes": [
                                        {
                                            "key": "openinference.span.kind",
                                            "value": {"stringValue": "AGENT"},
                                        },
                                        {"key": "input.value", "value": {"stringValue": "hello"}},
                                        {"key": "output.value", "value": {"stringValue": "world"}},
                                    ],
                                }
                            ]
                        }
                    ],
                }
            ]
        }

        resp = client.post(
            "/api/v1/traces",
            json=trace_payload,
            headers={"Authorization": f"Bearer {token_otlp}"},
        )
        if resp.status_code not in (200, 202):
            print(f"FAIL: Authenticated OTLP ingestion failed: {resp.status_code}: {resp.text}")
            return False

        body = resp.json()
        if not body.get("run_ids"):
            print(f"FAIL: Ingestion response missing run_ids: {body}")
            return False
        run_id = body["run_ids"][0]

        # Verify that the saved trace/run in db was stamped with tenant_cloud_telemetry
        db = _state.get_db()
        row = db.get_run(run_id, tenant_id="tenant_cloud_telemetry")
        if not row:
            print(f"FAIL: Ingested run {run_id} not found under tenant_cloud_telemetry in db")
            return False
        if row.get("tenant_id") != "tenant_cloud_telemetry":
            print(f"FAIL: Expected tenant_id tenant_cloud_telemetry, got {row.get('tenant_id')}")
            return False

    finally:
        os.environ.pop("AGENTLENS_AUTH_ENABLED", None)

    print("PASS: OTLP trace ingestion automatically inherits and persists caller's tenant context.")
    return True


def run_all_checks() -> bool:
    """Execute all Day 72 verification checks."""
    print("=" * 80)
    print(" AgentLens Day 72 Verification Gate: Scoped API Authentication & JWT")
    print("=" * 80)

    checks = [
        ("Check 1: JWT Token Engine", check_1_jwt_token_engine),
        ("Check 2: Granular Scopes & Evaluator", check_2_granular_scopes),
        ("Check 3: HTTP 401 Unauthorized", check_3_http_401_unauthorized),
        ("Check 4: HTTP 403 Forbidden Scopes", check_4_http_403_forbidden_scopes),
        ("Check 5: API Key Authentication", check_5_api_key_auth),
        ("Check 6: Multi-Tenant Context Isolation", check_6_multitenant_context_isolation),
        ("Check 7: Zero-Downtime Dev Bypass", check_7_zero_downtime_dev_bypass),
        ("Check 8: OTLP Ingestion Tenant Tagging", check_8_otlp_tenant_tagging),
    ]

    all_passed = True
    for name, check_fn in checks:
        try:
            passed = check_fn()
            if not passed:
                all_passed = False
                print(f"--> {name}: FAILED")
                break
        except Exception as e:
            all_passed = False
            print(f"--> {name}: EXCEPTION: {e}")
            import traceback

            traceback.print_exc()
            break

    print("\n" + "=" * 80)
    if all_passed:
        print(" [GATE PASS] All 8 Day 72 Scoped API Auth Checks PASSED Successfully!")
        print("=" * 80)
        return True
    else:
        print(" [GATE FAIL] One or more Day 72 verification checks failed.")
        print("=" * 80)
        return False


if __name__ == "__main__":
    success = run_all_checks()
    sys.exit(0 if success else 1)
