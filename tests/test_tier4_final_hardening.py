"""
tests/test_tier4_final_hardening.py — Tier 4 Final Production Hardening Tests
==============================================================================
Verifies all 6 final hardening fixes:
  1. Zero-LangChain server/analyzer imports (`langchain_core` & `langchain_groq` blocked)
  2. Webhook SSRF protection (non-HTTP schemes, cloud metadata IPs, private IPs in prod)
  3. OIDC RS256 JWKS cryptographic verification, `alg: none` rejection & cross-pod state cookie
  4. Standalone API security headers + `auth_router`, dashboard `otlp_router` mount & `storage_secret`
  5. Bounded LRU `_analysis_cache` eviction & tenant-scoped dashboard state helpers
  6. Alembic migration chain for `api_keys`, `analysis_jobs`, `rate_limit_buckets`, `otlp_span_buffer`
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi.testclient import TestClient

import dashboard.state as _state
from analyzers.worker import WebhookSecurityError, validate_webhook_url
from api.main import fastapi_app
from dashboard.auth import (
    _PKCS1_SHA256_PREFIX,
    OIDC_STATE_COOKIE_NAME,
    DashboardRole,
    DashboardUser,
    OIDCAuthError,
    OIDCConfig,
    OIDCProvider,
    reset_oidc_provider,
    set_current_user,
    set_oidc_provider,
    verify_rs256_signature,
)
from schema.models import (
    AgentStep,
    AnalysisBundle,
    FailureCategory,
    PriorityLevel,
    RunTrace,
    StepStatus,
)

ROOT = Path(__file__).resolve().parent.parent


def _b64u(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _generate_test_rsa_keypair() -> tuple[int, int, int]:
    """Deterministic 512-bit RSA keypair (n, e, d) from two 256-bit primes for pure-Python RS256 test."""
    # Two verified 256-bit primes (p, q) -> 512-bit modulus (64 bytes, plenty for PKCS#1 v1.5 SHA-256)
    p = (1 << 255) - 19
    q = (1 << 255) - 31
    # Verify primality via Fermat check and adjust if needed
    for candidate_name, start in (("p", p), ("q", q)):
        c = start
        while pow(2, c - 1, c) != 1 or pow(3, c - 1, c) != 1 or pow(5, c - 1, c) != 1:
            c -= 2
        if candidate_name == "p":
            p = c
        else:
            q = c
    n = p * q
    phi = (p - 1) * (q - 1)
    e = 65537
    d = pow(e, -1, phi)
    return n, e, d


def _sign_rs256_jwt(header: dict[str, Any], claims: dict[str, Any], n: int, d: int) -> str:
    hdr_b64 = _b64u(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    pld_b64 = _b64u(json.dumps(claims, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{hdr_b64}.{pld_b64}".encode("ascii")
    k = (n.bit_length() + 7) // 8
    digest = hashlib.sha256(signing_input).digest()
    t = _PKCS1_SHA256_PREFIX + digest
    ps_len = k - len(t) - 3
    em = b"\x00\x01" + (b"\xff" * ps_len) + b"\x00" + t
    sig_int = pow(int.from_bytes(em, "big"), d, n)
    sig_bytes = sig_int.to_bytes(k, "big")
    return f"{hdr_b64}.{pld_b64}.{_b64u(sig_bytes)}"


# ─────────────────────────────────────────────────────────────────────────────
# 1. Zero-LangChain Server & Analyzer Import Purity
# ─────────────────────────────────────────────────────────────────────────────


def test_server_and_analyzers_import_without_langchain_packages() -> None:
    """Block langchain_core & langchain_groq in a fresh subprocess and verify server/analyzers load."""
    script = """
import sys

class _BlockLangChain:
    def find_spec(self, fullname, path, target=None):
        if fullname.startswith(("langchain_core", "langchain_groq", "langchain")):
            raise ModuleNotFoundError(f"Blocked optional package: {fullname}")
        return None

sys.meta_path.insert(0, _BlockLangChain())

from analyzers.evidence_extraction.extractor import EvidenceExtractor
from analyzers.explainer import LLMExplainer
from analyzers.arbiter import Arbiter
from api.main import fastapi_app
assert EvidenceExtractor is not None
assert LLMExplainer is not None
assert Arbiter is not None
assert fastapi_app is not None
print("NO_LANGCHAIN_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\n{proc.stderr}"
    assert "NO_LANGCHAIN_OK" in proc.stdout


# ─────────────────────────────────────────────────────────────────────────────
# 2. Webhook SSRF Protection
# ─────────────────────────────────────────────────────────────────────────────


def test_webhook_ssrf_protection_schemes_metadata_and_private_ips(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Block non-HTTP schemes, cloud metadata IPs always, and private/loopback IPs in production."""
    # Non-HTTP schemes always blocked
    with pytest.raises(WebhookSecurityError, match="scheme"):
        validate_webhook_url("file:///etc/passwd")
    with pytest.raises(WebhookSecurityError, match="scheme"):
        validate_webhook_url("ftp://example.com/hook")

    # Cloud metadata always blocked even in dev mode
    monkeypatch.setenv("AGENTLENS_ENV", "development")
    with pytest.raises(WebhookSecurityError, match="metadata|link-local"):
        validate_webhook_url("http://169.254.169.254/latest/meta-data/")
    with pytest.raises(WebhookSecurityError, match="metadata"):
        validate_webhook_url("http://metadata.google.internal/computeMetadata/v1/")

    # Private / loopback blocked in production
    monkeypatch.setenv("AGENTLENS_ENV", "production")
    monkeypatch.delenv("AGENTLENS_WEBHOOK_ALLOW_PRIVATE", raising=False)
    with pytest.raises(WebhookSecurityError, match="private|loopback"):
        validate_webhook_url("http://127.0.0.1:8080/hook")
    with pytest.raises(WebhookSecurityError, match="private|loopback"):
        validate_webhook_url("http://10.0.0.5:5432/hook")
    with pytest.raises(WebhookSecurityError, match="private|loopback"):
        validate_webhook_url("http://192.168.1.10/hook")

    # Eager API rejection (400 Bad Request)
    monkeypatch.setenv("AGENTLENS_AUTH_ENABLED", "0")
    client = TestClient(fastapi_app)
    resp = client.post(
        "/api/analyze/any_run_id",
        json={"webhook_url": "http://169.254.169.254/latest/meta-data/"},
    )
    assert resp.status_code == 400
    assert "webhook_url" in resp.json()["detail"].lower()


# ─────────────────────────────────────────────────────────────────────────────
# 3. OIDC RS256 JWKS Verification, alg=none Rejection & Cross-Pod State Cookie
# ─────────────────────────────────────────────────────────────────────────────


def test_oidc_rs256_jwks_alg_none_and_cross_pod_stateless_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify real RS256 JWKS math, alg:none rejection, and Pod1->Pod2 stateless state cookie."""
    n, e, d = _generate_test_rsa_keypair()
    n_b64 = _b64u(n.to_bytes((n.bit_length() + 7) // 8, "big"))
    e_b64 = _b64u(e.to_bytes((e.bit_length() + 7) // 8, "big"))
    jwks_doc = {"keys": [{"kty": "RSA", "kid": "key-1", "use": "sig", "n": n_b64, "e": e_b64}]}

    issuer = "https://idp.k8s.example"
    cfg = OIDCConfig(
        enabled=True,
        provider_name="EntraID",
        issuer=issuer,
        client_id="agentlens-k8s",
        authorization_endpoint=f"{issuer}/authorize",
        token_endpoint=f"{issuer}/token",
        jwks_uri=f"{issuer}/jwks.json",
    )

    # Pod 1 handles /auth/oidc/login -> issues signed state cookie
    pod1 = OIDCProvider(cfg)
    auth_url, state = pod1.build_authorization_url(next_path="/metrics")
    state_cookie = pod1.get_state_cookie_value(state)
    assert state_cookie is not None
    qs = parse_qs(urlparse(auth_url).query)
    nonce = qs["nonce"][0]

    # Build valid RS256 id_token
    valid_claims = {
        "iss": issuer,
        "aud": "agentlens-k8s",
        "sub": "usr_rs256",
        "preferred_username": "maya@corp.io",
        "tenant_id": "tenant_rs256",
        "roles": ["admin"],
        "nonce": nonce,
        "exp": int(time.time()) + 300,
    }
    valid_rs256_token = _sign_rs256_jwt({"alg": "RS256", "kid": "key-1"}, valid_claims, n, d)

    # Verify direct helper succeeds on valid signature & fails on tampered signature
    p0, p1, p2 = valid_rs256_token.split(".")
    assert (
        verify_rs256_signature(
            f"{p0}.{p1}".encode("ascii"),
            base64.urlsafe_b64decode(p2 + "=" * ((4 - len(p2) % 4) % 4)),
            n_b64,
            e_b64,
        )
        is True
    )
    assert verify_rs256_signature(b"tampered.payload", b"\x01" * 64, n_b64, e_b64) is False

    class _MockResp:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._p = payload
            self.status_code = 200

        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict[str, Any]:
            return self._p

    class _MockIdP:
        def __init__(self, id_token: str) -> None:
            self.id_token = id_token

        def get(self, url: str, **kwargs: Any) -> _MockResp:
            assert url.endswith("/jwks.json")
            return _MockResp(jwks_doc)

        def post(self, url: str, **kwargs: Any) -> _MockResp:
            return _MockResp({"access_token": "tok", "id_token": self.id_token})

    # Pod 2 is a completely fresh instance with EMPTY _pending_states!
    pod2 = OIDCProvider(cfg)
    assert state not in pod2._pending_states

    # Cross-pod callback succeeds using stateless signed cookie + RS256 JWKS verification!
    user, next_path = pod2.exchange_code_for_user(
        code="code_xyz",
        state=state,
        http_client=_MockIdP(valid_rs256_token),
        state_cookie=state_cookie,
    )
    assert user.username == "maya@corp.io"
    assert user.role == DashboardRole.ADMIN
    assert user.tenant_id == "tenant_rs256"
    assert next_path == "/metrics"

    # alg: none token MUST be rejected
    alg_none_hdr = _b64u(b'{"alg":"none"}')
    alg_none_pld = _b64u(json.dumps(valid_claims).encode("utf-8"))
    alg_none_token = f"{alg_none_hdr}.{alg_none_pld}."
    with pytest.raises(OIDCAuthError, match="none"):
        pod2.exchange_code_for_user(
            code="code_xyz",
            state=state,
            http_client=_MockIdP(alg_none_token),
            state_cookie=state_cookie,
        )

    # Tampered RS256 signature MUST be rejected
    bad_sig_bytes = b"\x02" * ((n.bit_length() + 7) // 8)
    tampered_token = f"{p0}.{p1}.{_b64u(bad_sig_bytes)}"
    with pytest.raises(OIDCAuthError, match="RS256"):
        pod2.exchange_code_for_user(
            code="code_xyz",
            state=state,
            http_client=_MockIdP(tampered_token),
            state_cookie=state_cookie,
        )

    # HTTP route /auth/oidc/login sets OIDC_STATE_COOKIE_NAME cookie
    set_oidc_provider(pod1)
    try:
        client = TestClient(fastapi_app)
        resp = client.get("/auth/oidc/login?mode=json")
        assert resp.status_code == 200
        assert OIDC_STATE_COOKIE_NAME in resp.cookies
    finally:
        reset_oidc_provider()


# ─────────────────────────────────────────────────────────────────────────────
# 4. Security Headers, Dashboard Root OTLP Mount & storage_secret
# ─────────────────────────────────────────────────────────────────────────────


def test_api_security_headers_and_dashboard_mount_hardening() -> None:
    """Verify security headers on FastAPI responses and dashboard/app.py OTLP + storage_secret."""
    client = TestClient(fastapi_app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.headers.get("X-Content-Type-Options") == "nosniff"
    assert resp.headers.get("X-Frame-Options") == "DENY"
    assert "strict-origin" in (resp.headers.get("Referrer-Policy") or "")
    assert "Permissions-Policy" in resp.headers

    # auth_router mounted on standalone API app
    oidc_resp = client.get("/auth/oidc/config")
    assert oidc_resp.status_code == 200

    # dashboard/app.py mounts otlp_router and passes storage_secret to ui.run
    dash_src = (ROOT / "dashboard" / "app.py").read_text(encoding="utf-8")
    assert "app.include_router(otlp_router)" in dash_src
    assert "storage_secret=_get_dashboard_secret()" in dash_src


# ─────────────────────────────────────────────────────────────────────────────
# 5. Bounded LRU Cache & Tenant-Scoped Dashboard Helpers
# ─────────────────────────────────────────────────────────────────────────────


def test_bounded_lru_cache_and_tenant_scoped_dashboard_helpers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _BoundedLRUDict evicts oldest keys and dashboard helpers isolate tenants."""
    lru = _state._BoundedLRUDict(max_size=3)
    for idx in range(5):
        lru[f"run_{idx}"] = _state.AnalysisState(done=True)
    assert len(lru) == 3
    assert list(lru.keys()) == ["run_2", "run_3", "run_4"]
    # Touch run_2 so run_3 becomes oldest
    _ = lru.get("run_2")
    lru["run_5"] = _state.AnalysisState(done=True)
    assert "run_2" in lru and "run_3" not in lru

    # Tenant-scoped dashboard helpers
    db_file = tmp_path / "dash_tenant.db"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("AGENTLENS_DB_URL", "")
    monkeypatch.setenv("AGENTLENS_DASHBOARD_AUTH_ENABLED", "1")
    _state.reset_db()
    _state._analysis_cache.clear()

    db = _state.get_db()
    db.initialize()
    ts = datetime.now(UTC).isoformat()

    for tid, rid, tok, cause in (
        ("tenant_alpha", "dash_r_alpha", 1000, FailureCategory.WORKFLOW),
        ("tenant_beta", "dash_r_beta", 5000, FailureCategory.REASONING),
    ):
        trace = RunTrace(
            run_id=rid,
            workflow="wf",
            tenant_id=tid,
            status=StepStatus.SUCCESS,
            steps=[AgentStep(run_id=rid, step=1, agent="worker", output="ok", tenant_id=tid)],
        )
        db.insert_run(
            run_id=rid,
            workflow="wf",
            timestamp=ts,
            status="success",
            total_latency_ms=10.0,
            total_tokens=tok,
            schema_version="2.1",
            trace_json=trace.model_dump_json(),
            tenant_id=tid,
        )
        db.insert_step(
            run_id=rid,
            step=1,
            agent="worker",
            status="success",
            latency_ms=10.0,
            tokens_prompt=tok // 2,
            tokens_completion=tok // 2,
            tokens_total=tok,
            diff_summary="",
            error=None,
            timestamp=ts,
            schema_version="2.1",
            tenant_id=tid,
        )
        _state._analysis_cache[rid] = _state.AnalysisState(
            bundle=AnalysisBundle(
                run_id=rid,
                priority_level=PriorityLevel.P2,
                primary_cause=cause,
                primary_agent="worker",
                grounded=False,
                tenant_id=tid,
            ),
            done=True,
        )

    set_current_user(
        DashboardUser(username="alice", role=DashboardRole.ANALYST, tenant_id="tenant_alpha")
    )
    try:
        # Cost estimate reflects ONLY tenant_alpha's 1000 tokens (not beta's 5000)
        alpha_cost = _state.total_cost_estimate()
        assert alpha_cost == pytest.approx(1000 * _state.get_cost_per_token())

        # Cause breakdown reflects ONLY tenant_alpha's WORKFLOW
        causes = _state.get_cause_breakdown()
        assert causes == [{"cause": FailureCategory.WORKFLOW.value, "count": 1}]

        # Causal graph blocks cross-tenant access to dash_r_beta
        assert _state.get_causal_graph("dash_r_alpha") is not None
        assert _state.get_causal_graph("dash_r_beta") is None
    finally:
        set_current_user(None)
        _state._analysis_cache.clear()
        _state.reset_db()


# ─────────────────────────────────────────────────────────────────────────────
# 6. Alembic Migration Chain Verification
# ─────────────────────────────────────────────────────────────────────────────


def test_alembic_enterprise_migration_revision_chain() -> None:
    """Verify new Alembic migration chains off ec1ab42def9b and creates all 4 Tier 2-3 tables."""
    mig_path = (
        ROOT / "alembic" / "versions" / "f4a9c82d10e3_add_enterprise_security_and_otlp_tables.py"
    )
    assert mig_path.exists()
    spec = importlib.util.spec_from_file_location("alembic_tier4_mig", mig_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert mod.revision == "f4a9c82d10e3"
    assert mod.down_revision == "ec1ab42def9b"
    assert callable(mod.upgrade)
    assert callable(mod.downgrade)

    src = mig_path.read_text(encoding="utf-8")
    for tbl in ("api_keys", "analysis_jobs", "rate_limit_buckets", "otlp_span_buffer"):
        assert f"CREATE TABLE IF NOT EXISTS {tbl}" in src
        assert f"DROP TABLE IF EXISTS {tbl}" in src
