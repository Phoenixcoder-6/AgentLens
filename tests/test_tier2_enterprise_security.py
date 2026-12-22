"""
tests/test_tier2_enterprise_security.py — Tier 2 Multi-Tenant Production Security Tests
========================================================================================
Verifies all four Tier 2 pillars:
  1. PostgreSQL Row-Level Security (RLS) DDL, session tenant binding, & full DatabaseManager parity
  2. Persistent DB-backed API Key management (hashed storage, expiry, revocation, rotation, CRUD)
  3. Real OAuth2 / OIDC Dashboard SSO (discovery, PKCE S256, CSRF state, claim mapping, demo-user lock)
  4. Pluggable Distributed Rate Limiting (Memory, SQL, Redis) & Durable Tenant-Scoped Async Jobs
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import dashboard.state as _state
from analyzers.worker import (
    AnalysisJob,
    AnalysisJobManager,
    JobStatus,
    RedisJobStore,
    SQLJobStore,
    get_job_manager,
    reset_job_manager,
)
from api.auth import (
    ApiScope,
    clear_api_keys,
    create_access_token,
    create_persisted_api_key,
    hash_api_key,
    validate_production_security_config,
)
from api.rate_limiter import (
    InMemoryRateLimiter,
    RedisRateLimiter,
    SQLRateLimiter,
    reset_rate_limiter,
)
from api.router import otlp_router, router
from dashboard.auth import (
    DashboardRole,
    OIDCConfig,
    OIDCProvider,
    auth_router,
    authenticate_user,
    register_dashboard_user,
    reset_dashboard_users,
    reset_oidc_provider,
    set_oidc_provider,
)
from normalizer.normalizer import Normalizer
from schema.models import AgentStep, RunTrace, StepStatus
from storage.postgres_adapter import PostgreSQLStorageAdapter


class _FakeRedis:
    """Minimal in-memory fake Redis client implementing incr/expire/ttl/get/setex/keys/delete."""

    def __init__(self, fail_mode: bool = False) -> None:
        self.fail_mode = fail_mode
        self._kv: dict[str, str] = {}
        self._ttls: dict[str, int] = {}

    def _guard(self) -> None:
        if self.fail_mode:
            raise ConnectionError("Simulated Redis outage")

    def incr(self, key: str) -> int:
        self._guard()
        val = int(self._kv.get(key, "0")) + 1
        self._kv[key] = str(val)
        return val

    def expire(self, key: str, seconds: int) -> bool:
        self._guard()
        self._ttls[key] = int(seconds)
        return True

    def ttl(self, key: str) -> int:
        self._guard()
        return self._ttls.get(key, -1)

    def setex(self, key: str, ttl: int, value: str) -> bool:
        self._guard()
        self._kv[key] = value
        self._ttls[key] = int(ttl)
        return True

    def get(self, key: str) -> str | None:
        self._guard()
        return self._kv.get(key)

    def keys(self, pattern: str) -> list[str]:
        self._guard()
        prefix = pattern.rstrip("*")
        return [k for k in self._kv if k.startswith(prefix)]

    def delete(self, *keys: str) -> int:
        self._guard()
        removed = 0
        for k in keys:
            if k in self._kv:
                del self._kv[k]
                self._ttls.pop(k, None)
                removed += 1
        return removed


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide an isolated SQLite DB, fresh FastAPI TestClient, and clean Tier 2 singletons."""
    db_file = tmp_path / "tier2_test.db"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("AGENTLENS_DB_URL", "")
    monkeypatch.setenv("AGENTLENS_AUTH_ENABLED", "1")
    monkeypatch.setenv("AGENTLENS_RATE_LIMIT_ENABLED", "0")
    monkeypatch.setenv("AGENTLENS_JOB_STORE", "sql")

    _state.reset_db()
    clear_api_keys()
    reset_rate_limiter()
    reset_job_manager()
    reset_oidc_provider()
    reset_dashboard_users()

    db = _state.get_db()
    db.initialize()

    app = FastAPI()
    app.include_router(router, prefix="/api")
    app.include_router(otlp_router)
    app.include_router(auth_router)

    yield TestClient(app), db

    clear_api_keys()
    reset_rate_limiter()
    reset_job_manager()
    reset_oidc_provider()
    reset_dashboard_users()
    _state.reset_db()


def _make_hs256_id_token(claims: dict[str, Any], secret: str) -> str:
    def _b64(data: bytes) -> str:
        return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")

    hdr = _b64(json.dumps({"alg": "HS256", "typ": "JWT"}).encode("utf-8"))
    pld = _b64(json.dumps(claims).encode("utf-8"))
    sig = _b64(hmac.new(secret.encode("utf-8"), f"{hdr}.{pld}".encode(), hashlib.sha256).digest())
    return f"{hdr}.{pld}.{sig}"


# ─────────────────────────────────────────────────────────────────────────────
# 1. PostgreSQL Tenant Isolation, RLS DDL & DatabaseManager Parity
# ─────────────────────────────────────────────────────────────────────────────


def test_postgres_rls_ddl_and_full_tenant_parity() -> None:
    """PostgreSQL adapter exposes RLS policies, session tenant binding, and full DB parity."""
    pg = PostgreSQLStorageAdapter("postgresql://user:pass@localhost:5432/agentlens", mock_mode=True)
    pg.initialize()

    rls_ddl = pg.get_rls_ddl()
    joined_rls = "\n".join(rls_ddl)
    for table in ("runs", "steps", "analysis", "metrics", "api_keys", "analysis_jobs"):
        assert f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY;" in joined_rls
        assert f"CREATE POLICY {table}_tenant_isolation ON {table}" in joined_rls

    norm = Normalizer()
    for tid, rid, agent in (
        ("tenant_alpha", "pg_run_alpha", "alpha_worker"),
        ("tenant_beta", "pg_run_beta", "beta_worker"),
    ):
        trace = RunTrace(
            run_id=rid,
            workflow="pg_flow",
            tenant_id=tid,
            org_id=f"org_{tid}",
            status=StepStatus.SUCCESS,
            steps=[
                AgentStep(
                    run_id=rid,
                    step=1,
                    agent=agent,
                    tenant_id=tid,
                    org_id=f"org_{tid}",
                    output=f"output for {tid}",
                )
            ],
        )
        pg.save_run(norm.normalize_run(trace), trace_json=trace.model_dump_json())
        pg.save_blast_radius(
            {
                "run_id": rid,
                "tenant_id": tid,
                "org_id": f"org_{tid}",
                "wasted_cost_usd": 0.42,
            }
        )
        pg.save_remediation_patch(
            {
                "run_id": rid,
                "tenant_id": tid,
                "org_id": f"org_{tid}",
                "agent": agent,
                "diff": "+ rule",
            }
        )

    # Bind session tenant via RLS helper
    pg.set_session_tenant("tenant_alpha")
    assert len(pg.list_runs()) == 1
    assert pg.list_runs()[0]["run_id"] == "pg_run_alpha"
    assert pg.get_run("pg_run_beta") is None
    assert len(pg.get_steps_for_run("pg_run_alpha")) == 1
    assert pg.get_steps_for_run("pg_run_beta") == []
    assert pg.get_blast_radius("pg_run_alpha") is not None
    assert pg.get_blast_radius("pg_run_beta") is None
    assert pg.get_remediation_patch("pg_run_alpha") is not None
    assert pg.get_remediation_patch("pg_run_beta") is None

    # Clear session tenant -> global admin visibility restored
    pg.set_session_tenant(None)
    assert len(pg.list_runs()) == 2


# ─────────────────────────────────────────────────────────────────────────────
# 2. Persistent Database-Backed API Key Management & CRUD
# ─────────────────────────────────────────────────────────────────────────────


def test_db_api_key_lifecycle_crud_auth_rotation_and_revocation(isolated_env) -> None:
    """Create, list (no secret leak), authenticate, rotate, revoke, and enforce tenant isolation."""
    client, db = isolated_env

    admin_token = create_access_token(
        user_id="root_admin",
        tenant_id="default",
        scopes=[ApiScope.ALL],
    )
    admin_hdr = {"Authorization": f"Bearer {admin_token}"}

    # 1. Create a persistent key for tenant_acme
    create_resp = client.post(
        "/api/keys",
        json={
            "name": "acme-ci-reader",
            "user_id": "ci_bot",
            "tenant_id": "tenant_acme",
            "scopes": [ApiScope.RUNS_READ.value],
            "expires_in_days": 30,
        },
        headers=admin_hdr,
    )
    assert create_resp.status_code == 201
    created = create_resp.json()
    raw_key = created["api_key"]
    key_id = created["key_id"]
    assert raw_key.startswith("al_live_")
    assert created["tenant_id"] == "tenant_acme"

    # 2. Verify raw secret is NEVER stored in DB or returned by GET /api/keys
    list_resp = client.get("/api/keys", headers=admin_hdr)
    assert list_resp.status_code == 200
    keys = list_resp.json()
    assert len(keys) == 1
    assert "api_key" not in keys[0]
    assert "key_hash" not in keys[0]
    db_row = db.get_api_key_by_hash(hash_api_key(raw_key))
    assert db_row is not None
    assert db_row["key_hash"] != raw_key

    # 3. Authenticate with persisted X-API-Key -> succeeds & records last_used_at
    run_resp = client.get("/api/runs", headers={"X-API-Key": raw_key})
    assert run_resp.status_code == 200
    meta_after = db.get_api_key(key_id)
    assert meta_after is not None and meta_after["last_used_at"] is not None

    # Scope enforcement still applies (lacks traces:write -> 403)
    forbid_resp = client.post(
        "/api/traces",
        json={"resourceSpans": []},
        headers={"X-API-Key": raw_key},
    )
    assert forbid_resp.status_code == 403

    # 4. Tenant-beta admin cannot revoke tenant_acme's key (404)
    beta_admin = create_access_token(
        user_id="beta_admin",
        tenant_id="tenant_beta",
        scopes=[ApiScope.ADMIN],
    )
    cross_del = client.delete(
        f"/api/keys/{key_id}",
        headers={"Authorization": f"Bearer {beta_admin}"},
    )
    assert cross_del.status_code == 404

    # 5. Rotate key -> old key revoked immediately, new key works
    rot_resp = client.post(f"/api/keys/{key_id}/rotate", headers=admin_hdr)
    assert rot_resp.status_code == 200
    rotated = rot_resp.json()
    new_raw_key = rotated["api_key"]
    new_key_id = rotated["key_id"]
    assert new_raw_key != raw_key
    assert rotated["tenant_id"] == "tenant_acme"

    old_try = client.get("/api/runs", headers={"X-API-Key": raw_key})
    assert old_try.status_code == 401
    assert "revoked" in old_try.json()["detail"].lower()

    new_try = client.get("/api/runs", headers={"X-API-Key": new_raw_key})
    assert new_try.status_code == 200

    # 6. Explicit revocation
    del_resp = client.delete(f"/api/keys/{new_key_id}", headers=admin_hdr)
    assert del_resp.status_code == 200
    revoked_try = client.get("/api/runs", headers={"X-API-Key": new_raw_key})
    assert revoked_try.status_code == 401


def test_db_api_key_expiration_rejected(isolated_env) -> None:
    """Expired DB-backed API keys are rejected with HTTP 401."""
    client, db = isolated_env
    created = create_persisted_api_key(
        name="expired-key",
        tenant_id="tenant_exp",
        scopes=[ApiScope.RUNS_READ.value],
        db=db,
    )
    past = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
    with db.connection() as conn:
        conn.execute(
            "UPDATE api_keys SET expires_at = ? WHERE key_id = ?",
            (past, created["key_id"]),
        )

    resp = client.get("/api/runs", headers={"X-API-Key": created["api_key"]})
    assert resp.status_code == 401
    assert "expired" in resp.json()["detail"].lower()


# ─────────────────────────────────────────────────────────────────────────────
# 3. Real OAuth2 / OIDC SSO with PKCE + State CSRF + Demo-User Hardening
# ─────────────────────────────────────────────────────────────────────────────


def test_oidc_pkce_discovery_callback_and_csrf_replay_protection(isolated_env) -> None:
    """End-to-end OIDC discovery, PKCE S256 challenge/verifier, HS256 id_token, & claim mapping."""
    client, _ = isolated_env
    secret = "oidc-super-secret-client-key"
    issuer = "https://idp.enterprise.example"

    captured_token_post: dict[str, Any] = {}
    captured_nonce: list[str] = []

    class _MockResp:
        def __init__(self, payload: dict[str, Any], status_code: int = 200) -> None:
            self._payload = payload
            self.status_code = status_code

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self) -> dict[str, Any]:
            return self._payload

    class _MockHttp:
        def get(self, url: str, **kwargs: Any) -> _MockResp:
            if url.endswith("/.well-known/openid-configuration"):
                return _MockResp(
                    {
                        "issuer": issuer,
                        "authorization_endpoint": f"{issuer}/oauth2/authorize",
                        "token_endpoint": f"{issuer}/oauth2/token",
                        "userinfo_endpoint": f"{issuer}/oauth2/userinfo",
                    }
                )
            if url.endswith("/oauth2/userinfo"):
                return _MockResp(
                    {
                        "email": "priya@acme.io",
                        "name": "Priya Patel",
                        "tenant_id": "tenant_acme",
                        "groups": ["agentlens-analyst"],
                    }
                )
            raise AssertionError(f"Unexpected GET {url}")

        def post(self, url: str, data: dict[str, Any], **kwargs: Any) -> _MockResp:
            captured_token_post.update(data)
            id_token = _make_hs256_id_token(
                {
                    "iss": issuer,
                    "aud": "agentlens-web",
                    "sub": "usr_9981",
                    "preferred_username": "priya.patel",
                    "nonce": captured_nonce[0],
                    "exp": int(time.time()) + 300,
                },
                secret,
            )
            return _MockResp({"access_token": "at_xyz", "id_token": id_token})

    mock_http = _MockHttp()
    cfg = OIDCConfig(
        enabled=True,
        provider_name="Okta",
        issuer=issuer,
        client_id="agentlens-web",
        client_secret=secret,
        redirect_uri="http://localhost:8080/auth/oidc/callback",
    )
    provider = OIDCProvider(cfg)
    # Pre-warm discovery with mock_http and bind provider
    provider.discover(http_client=mock_http)
    set_oidc_provider(provider)

    # 1. Build auth URL via /auth/oidc/login?mode=json
    login_resp = client.get("/auth/oidc/login?mode=json&next=/runs")
    assert login_resp.status_code == 200
    login_body = login_resp.json()
    parsed = urlparse(login_body["authorization_url"])
    qs = parse_qs(parsed.query)
    assert qs["code_challenge_method"] == ["S256"]
    assert qs["client_id"] == ["agentlens-web"]
    state = login_body["state"]
    captured_nonce.append(qs["nonce"][0])

    # 2. Exchange authorization code + verify PKCE S256 verifier matches challenge
    user, next_path = provider.exchange_code_for_user(
        code="auth_code_123",
        state=state,
        http_client=mock_http,
    )
    assert next_path == "/runs"
    assert user.username == "priya.patel"
    assert user.role == DashboardRole.ANALYST
    assert user.tenant_id == "tenant_acme"
    verifier = captured_token_post["code_verifier"]
    expected_challenge = OIDCProvider._pkce_challenge(verifier)
    assert expected_challenge == qs["code_challenge"][0]

    # 3. Replaying the exact same state fails (single-use anti-CSRF)
    cb_replay = client.get(f"/auth/oidc/callback?code=auth_code_123&state={state}&mode=json")
    assert cb_replay.status_code == 401


def test_production_demo_user_lock_and_security_audit(monkeypatch: pytest.MonkeyPatch) -> None:
    """AGENTLENS_DISABLE_DEMO_USERS=1 blocks seeded demo creds & audit flags default secrets."""
    reset_dashboard_users()
    assert authenticate_user("admin", "admin123") is not None

    monkeypatch.setenv("AGENTLENS_DISABLE_DEMO_USERS", "1")
    assert authenticate_user("admin", "admin123") is None

    # Explicitly registered production user still authenticates
    register_dashboard_user("real_ops", "S3cur3!Pass99", DashboardRole.ADMIN, tenant_id="default")
    assert authenticate_user("real_ops", "S3cur3!Pass99") is not None

    monkeypatch.setenv("AGENTLENS_ENV", "production")
    monkeypatch.delenv("AGENTLENS_JWT_SECRET", raising=False)
    monkeypatch.delenv("AGENTLENS_DASHBOARD_SECRET", raising=False)
    issues = validate_production_security_config(strict=False)
    assert any("AGENTLENS_JWT_SECRET" in m for m in issues)
    with pytest.raises(RuntimeError, match="Production security audit failed"):
        validate_production_security_config(strict=True)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Pluggable Distributed Rate Limiting & Durable Tenant-Scoped Async Jobs
# ─────────────────────────────────────────────────────────────────────────────


def test_rate_limiters_memory_sql_redis_and_fastapi_429(
    isolated_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Memory, SQL (SQLite + Postgres), Redis (including fallback), and HTTP 429 headers."""
    client, db = isolated_env

    # Unit checks across all 3 backends
    mem = InMemoryRateLimiter()
    assert mem.check("k1", limit=2, window_seconds=60).allowed is True
    assert mem.check("k1", limit=2, window_seconds=60).allowed is True
    d3 = mem.check("k1", limit=2, window_seconds=60)
    assert d3.allowed is False and d3.remaining == 0

    pg = PostgreSQLStorageAdapter("postgresql://u:p@localhost/db", mock_mode=True)
    pg.initialize()
    sql_pg = SQLRateLimiter(db=pg)
    assert sql_pg.check("tenant_a:bot", limit=1, window_seconds=60).allowed is True
    assert sql_pg.check("tenant_a:bot", limit=1, window_seconds=60).allowed is False

    fake_redis = _FakeRedis()
    rl_redis = RedisRateLimiter(client=fake_redis)
    assert rl_redis.check("tenant_r:bot", limit=2, window_seconds=60).allowed is True
    assert rl_redis.check("tenant_r:bot", limit=2, window_seconds=60).allowed is True
    assert rl_redis.check("tenant_r:bot", limit=2, window_seconds=60).allowed is False
    # Graceful fallback on transient Redis failure
    fake_redis.fail_mode = True
    assert rl_redis.check("tenant_r:fallback", limit=1, window_seconds=60).allowed is True

    # End-to-end FastAPI rate-limit enforcement backed by SQL
    monkeypatch.setenv("AGENTLENS_RATE_LIMIT_ENABLED", "1")
    monkeypatch.setenv("AGENTLENS_RATE_LIMIT_BACKEND", "sql")
    monkeypatch.setenv("AGENTLENS_RATE_LIMIT_REQUESTS", "2")
    monkeypatch.setenv("AGENTLENS_RATE_LIMIT_WINDOW_SECONDS", "60")
    reset_rate_limiter()

    tok_a = create_access_token(user_id="alice", tenant_id="tenant_a", scopes=[ApiScope.RUNS_READ])
    tok_b = create_access_token(user_id="bob", tenant_id="tenant_b", scopes=[ApiScope.RUNS_READ])

    r1 = client.get("/api/runs", headers={"Authorization": f"Bearer {tok_a}"})
    r2 = client.get("/api/runs", headers={"Authorization": f"Bearer {tok_a}"})
    r3 = client.get("/api/runs", headers={"Authorization": f"Bearer {tok_a}"})
    assert r1.status_code == 200 and r1.headers["X-RateLimit-Remaining"] == "1"
    assert r2.status_code == 200 and r2.headers["X-RateLimit-Remaining"] == "0"
    assert r3.status_code == 429
    assert "Retry-After" in r3.headers

    # Independent tenant bucket is unaffected
    rb = client.get("/api/runs", headers={"Authorization": f"Bearer {tok_b}"})
    assert rb.status_code == 200


def test_durable_jobs_survive_restart_and_enforce_tenant_isolation(isolated_env) -> None:
    """Jobs persist across manager restarts and cannot be polled across tenant boundaries."""
    client, db = isolated_env

    # Seed runs for tenant_alpha and tenant_beta
    norm = Normalizer()
    for tid, rid, agent in (
        ("tenant_alpha", "dur_run_alpha", "alpha_agent"),
        ("tenant_beta", "dur_run_beta", "beta_agent"),
    ):
        trace = RunTrace(
            run_id=rid,
            workflow="dur_wf",
            tenant_id=tid,
            status=StepStatus.SUCCESS,
            steps=[
                AgentStep(
                    run_id=rid,
                    step=1,
                    agent=agent,
                    tenant_id=tid,
                    latency_ms=42.0,
                    output=f"ok {tid}",
                )
            ],
        )
        db.insert_run(
            run_id=rid,
            workflow="dur_wf",
            timestamp=datetime.now(UTC).isoformat(),
            status="success",
            total_latency_ms=42.0,
            total_tokens=10,
            schema_version="2.1",
            trace_json=trace.model_dump_json(),
            tenant_id=tid,
        )
        norm_run = norm.normalize_run(trace)
        db.insert_step(
            run_id=rid,
            step=1,
            agent=agent,
            status="success",
            latency_ms=42.0,
            tokens_prompt=5,
            tokens_completion=5,
            tokens_total=10,
            diff_summary="",
            error=None,
            timestamp=norm_run.steps[0].timestamp.isoformat(),
            schema_version="2.1",
            tenant_id=tid,
        )

    tok_alpha = create_access_token(
        user_id="u_alpha",
        tenant_id="tenant_alpha",
        scopes=[ApiScope.ANALYSIS_WRITE, ApiScope.ANALYSIS_READ, ApiScope.METRICS_READ],
    )
    tok_beta = create_access_token(
        user_id="u_beta",
        tenant_id="tenant_beta",
        scopes=[ApiScope.ANALYSIS_WRITE, ApiScope.ANALYSIS_READ, ApiScope.METRICS_READ],
    )

    # 1. Submit async job as tenant_alpha
    sub = client.post(
        "/api/analyze/dur_run_alpha",
        headers={"Authorization": f"Bearer {tok_alpha}"},
    )
    assert sub.status_code == 202
    job_id = sub.json()["job_id"]
    done_job = get_job_manager().wait_for_job(job_id, timeout=15.0)
    assert done_job is not None and done_job.status == JobStatus.COMPLETED

    # 2. Simulate full server restart (brand-new AnalysisJobManager with empty RAM cache)
    reset_job_manager()
    restarted_mgr = AnalysisJobManager(store=SQLJobStore(db=db))
    recovered = restarted_mgr.get_job(job_id, tenant_id="tenant_alpha")
    assert recovered is not None
    assert recovered.job_id == job_id
    assert recovered.status == JobStatus.COMPLETED
    assert recovered.tenant_id == "tenant_alpha"
    # Cross-tenant lookup returns None
    assert restarted_mgr.get_job(job_id, tenant_id="tenant_beta") is None
    restarted_mgr.shutdown(wait=True)

    # 3. API endpoints enforce tenant isolation on jobs & metrics
    poll_alpha = client.get(
        f"/api/jobs/{job_id}",
        headers={"Authorization": f"Bearer {tok_alpha}"},
    )
    assert poll_alpha.status_code == 200
    assert poll_alpha.json()["tenant_id"] == "tenant_alpha"

    poll_beta = client.get(
        f"/api/jobs/{job_id}",
        headers={"Authorization": f"Bearer {tok_beta}"},
    )
    assert poll_beta.status_code == 404

    list_beta = client.get("/api/jobs", headers={"Authorization": f"Bearer {tok_beta}"})
    assert list_beta.status_code == 200
    assert all(j["job_id"] != job_id for j in list_beta.json())

    # 4. /api/metrics is strictly tenant-scoped
    metrics_alpha = client.get("/api/metrics", headers={"Authorization": f"Bearer {tok_alpha}"})
    assert metrics_alpha.status_code == 200
    agent_names = {a["agent"] for a in metrics_alpha.json()["agents"]}
    assert "alpha_agent" in agent_names
    assert "beta_agent" not in agent_names

    # 5. RedisJobStore also persists & isolates by tenant
    redis_store = RedisJobStore(client=_FakeRedis())
    redis_job = AnalysisJob(
        job_id="job_redis_01",
        run_id="r_redis",
        tenant_id="tenant_alpha",
        status=JobStatus.COMPLETED,
        created_at=datetime.now(UTC).isoformat(),
    )
    redis_store.save(redis_job)
    assert redis_store.get("job_redis_01", tenant_id="tenant_alpha") is not None
    assert redis_store.get("job_redis_01", tenant_id="tenant_beta") is None
    assert len(redis_store.list(tenant_id="tenant_alpha")) == 1
    assert len(redis_store.list(tenant_id="tenant_beta")) == 0
