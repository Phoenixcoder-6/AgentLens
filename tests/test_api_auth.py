"""
tests/test_api_auth.py — Scoped API Authentication & JWT Token Verification Tests
==================================================================================
Day 72: Verifies JWT token creation/decoding, expiration, forged signatures,
scope enforcement, API keys, multi-tenant context injection, and dev bypass.
"""

from __future__ import annotations

import os
from collections.abc import Generator
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import dashboard.state as _state
from api.auth import (
    ApiScope,
    InvalidTokenError,
    TokenExpiredError,
    clear_api_keys,
    create_access_token,
    decode_access_token,
    register_api_key,
)
from api.router import otlp_router, router


@pytest.fixture(autouse=True)
def reset_auth_env() -> Generator[None, None, None]:
    """Ensure AGENTLENS_AUTH_ENABLED is cleanly handled per test."""
    orig_env = os.environ.get("AGENTLENS_AUTH_ENABLED")
    clear_api_keys()
    yield
    clear_api_keys()
    if orig_env is not None:
        os.environ["AGENTLENS_AUTH_ENABLED"] = orig_env
    else:
        os.environ.pop("AGENTLENS_AUTH_ENABLED", None)


@pytest.fixture
def auth_client() -> TestClient:
    """Create a FastAPI test client mounting the api router and otlp router."""
    app = FastAPI()
    app.include_router(router, prefix="/api")
    app.include_router(otlp_router, prefix="/api")
    return TestClient(app)


def test_jwt_creation_and_claims_verification() -> None:
    """Verify create_access_token encodes claims and decode_access_token reconstructs principal."""
    token = create_access_token(
        user_id="alice",
        tenant_id="tenant_acme",
        org_id="org_sec",
        scopes=[ApiScope.RUNS_READ, ApiScope.ANALYSIS_READ],
        expires_delta_seconds=1800,
    )
    principal = decode_access_token(token)

    assert principal.user_id == "alice"
    assert principal.tenant_id == "tenant_acme"
    assert principal.org_id == "org_sec"
    assert ApiScope.RUNS_READ in principal.scopes
    assert ApiScope.ANALYSIS_READ in principal.scopes
    assert principal.has_scope(ApiScope.RUNS_READ) is True
    assert principal.has_scope(ApiScope.TRACES_WRITE) is False


def test_expired_token_rejected_401(auth_client: TestClient) -> None:
    """Verify expired token raises TokenExpiredError and returns HTTP 401."""
    os.environ["AGENTLENS_AUTH_ENABLED"] = "1"

    expired_token = create_access_token(
        user_id="bob",
        tenant_id="tenant_acme",
        scopes=[ApiScope.RUNS_READ],
        expires_delta_seconds=-10,  # Expired 10s ago
    )

    with pytest.raises(TokenExpiredError):
        decode_access_token(expired_token)

    resp = auth_client.get(
        "/api/runs",
        headers={"Authorization": f"Bearer {expired_token}"},
    )
    assert resp.status_code == 401
    assert "expired" in resp.json()["detail"].lower()


def test_forged_token_signature_rejected_401(auth_client: TestClient) -> None:
    """Verify token with forged/tampered signature raises InvalidTokenError and returns HTTP 401."""
    os.environ["AGENTLENS_AUTH_ENABLED"] = "1"

    token = create_access_token(user_id="charlie", tenant_id="tenant_acme")
    parts = token.split(".")
    # Tamper with signature
    tampered_sig = parts[2][:-4] + "wxyz"
    tampered_token = f"{parts[0]}.{parts[1]}.{tampered_sig}"

    with pytest.raises(InvalidTokenError):
        decode_access_token(tampered_token)

    resp = auth_client.get(
        "/api/runs",
        headers={"Authorization": f"Bearer {tampered_token}"},
    )
    assert resp.status_code == 401
    assert "signature mismatch" in resp.json()["detail"].lower()


def test_missing_auth_header_when_enabled_401(auth_client: TestClient) -> None:
    """When AGENTLENS_AUTH_ENABLED=1, unauthenticated requests are rejected with HTTP 401."""
    os.environ["AGENTLENS_AUTH_ENABLED"] = "1"

    resp = auth_client.get("/api/runs")
    assert resp.status_code == 401
    assert "credentials required" in resp.json()["detail"].lower()


def test_insufficient_scope_rejected_403(auth_client: TestClient) -> None:
    """Verify principal without required scope is rejected with HTTP 403 Forbidden."""
    os.environ["AGENTLENS_AUTH_ENABLED"] = "1"

    # Token has only runs:read, but endpoint requires analysis:write
    read_only_token = create_access_token(
        user_id="dave",
        scopes=[ApiScope.RUNS_READ],
    )

    resp = auth_client.post(
        "/api/analyze/run_123",
        headers={"Authorization": f"Bearer {read_only_token}"},
    )
    assert resp.status_code == 403
    assert "insufficient permissions" in resp.json()["detail"].lower()


def test_authorized_request_with_valid_scope_200(auth_client: TestClient) -> None:
    """Verify principal with matching scope successfully accesses endpoint."""
    os.environ["AGENTLENS_AUTH_ENABLED"] = "1"

    token = create_access_token(
        user_id="eve",
        tenant_id="tenant_ok",
        scopes=[ApiScope.RUNS_READ],
    )

    resp = auth_client.get(
        "/api/runs",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 200
    assert isinstance(resp.json(), list)


def test_programmatic_api_key_authentication(auth_client: TestClient) -> None:
    """Verify X-API-Key programmatic authentication and permission scoping."""
    os.environ["AGENTLENS_AUTH_ENABLED"] = "1"

    register_api_key(
        api_key="agt_live_key_999",
        user_id="ci_worker",
        tenant_id="tenant_ci",
        scopes=[ApiScope.RUNS_READ, ApiScope.METRICS_READ],
    )

    # Valid key for runs:read
    resp = auth_client.get(
        "/api/runs",
        headers={"X-API-Key": "agt_live_key_999"},
    )
    assert resp.status_code == 200

    # Invalid key
    resp_bad = auth_client.get(
        "/api/runs",
        headers={"X-API-Key": "agt_invalid_key"},
    )
    assert resp_bad.status_code == 401

    # Insufficient scope via API key (has runs:read, lacks traces:write)
    resp_forbidden = auth_client.post(
        "/api/traces",
        json={"spans": []},
        headers={"X-API-Key": "agt_live_key_999"},
    )
    assert resp_forbidden.status_code == 403


def test_multi_tenant_api_isolation(auth_client: TestClient) -> None:
    """Verify API callers only see and access runs belonging to their authenticated tenant."""
    os.environ["AGENTLENS_AUTH_ENABLED"] = "1"

    db = _state.get_db()
    db.initialize()

    # Seed runs for tenant_alpha and tenant_beta
    db.insert_run(
        run_id="run_auth_alpha",
        workflow="alpha_wf",
        timestamp="2026-01-01T00:00:00Z",
        status="success",
        total_latency_ms=10.0,
        total_tokens=100,
        schema_version="2.1",
        tenant_id="tenant_alpha",
    )
    db.insert_run(
        run_id="run_auth_beta",
        workflow="beta_wf",
        timestamp="2026-01-01T00:01:00Z",
        status="success",
        total_latency_ms=12.0,
        total_tokens=120,
        schema_version="2.1",
        tenant_id="tenant_beta",
    )

    token_alpha = create_access_token(
        user_id="user_alpha",
        tenant_id="tenant_alpha",
        scopes=[ApiScope.RUNS_READ],
    )

    # 1. list_runs returns only tenant_alpha runs
    resp_list = auth_client.get(
        "/api/runs",
        headers={"Authorization": f"Bearer {token_alpha}"},
    )
    assert resp_list.status_code == 200
    runs = resp_list.json()
    assert len(runs) >= 1
    assert all(r["run_id"] != "run_auth_beta" for r in runs)
    assert any(r["run_id"] == "run_auth_alpha" for r in runs)

    # 2. get_run for own run succeeds
    resp_get_own = auth_client.get(
        "/api/runs/run_auth_alpha",
        headers={"Authorization": f"Bearer {token_alpha}"},
    )
    assert resp_get_own.status_code == 200
    assert resp_get_own.json()["run_id"] == "run_auth_alpha"

    # 3. get_run for other tenant's run returns 404 (prevent ID enumeration)
    resp_get_other = auth_client.get(
        "/api/runs/run_auth_beta",
        headers={"Authorization": f"Bearer {token_alpha}"},
    )
    assert resp_get_other.status_code == 404


def test_otlp_trace_ingestion_tenant_propagation(auth_client: TestClient) -> None:
    """Verify OTLP trace ingestion tags incoming runs with the caller's tenant_id."""
    os.environ["AGENTLENS_AUTH_ENABLED"] = "1"

    token_gamma = create_access_token(
        user_id="service_account_gamma",
        tenant_id="tenant_gamma",
        org_id="org_gamma",
        scopes=[ApiScope.TRACES_WRITE],
    )

    # OTLP Payload
    payload: dict[str, Any] = {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [
                        {"key": "service.name", "value": {"stringValue": "gamma_service"}}
                    ]
                },
                "scopeSpans": [
                    {
                        "spans": [
                            {
                                "traceId": "11223344556677889900aabbccddeeff",
                                "spanId": "0011223344556677",
                                "name": "gamma_agent_step",
                                "startTimeUnixNano": 1700000000000000000,
                                "endTimeUnixNano": 1700000000100000000,
                                "attributes": [
                                    {
                                        "key": "openinference.span.kind",
                                        "value": {"stringValue": "AGENT"},
                                    },
                                    {"key": "input.value", "value": {"stringValue": "do task"}},
                                    {"key": "output.value", "value": {"stringValue": "done"}},
                                ],
                            }
                        ]
                    }
                ],
            }
        ]
    }

    resp = auth_client.post(
        "/api/v1/traces",
        json=payload,
        headers={"Authorization": f"Bearer {token_gamma}"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["traces_ingested"] >= 1
    run_id = body["run_ids"][0]

    # Verify database persistence with tenant_gamma
    db = _state.get_db()
    row = db.get_run(run_id, tenant_id="tenant_gamma")
    assert row is not None
    assert row["tenant_id"] == "tenant_gamma"
    assert row["org_id"] == "org_gamma"


def test_dev_bypass_when_auth_disabled(auth_client: TestClient) -> None:
    """When AGENTLENS_AUTH_ENABLED=0, unauthenticated requests succeed with default permissions."""
    os.environ["AGENTLENS_AUTH_ENABLED"] = "0"

    resp = auth_client.get("/api/runs")
    assert resp.status_code == 200
    assert isinstance(resp.json(), list)
