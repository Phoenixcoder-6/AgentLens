"""
tests/test_dashboard_auth.py — Day 73: NiceGUI Dashboard RBAC, Login & Session Tests
=====================================================================================
Phase F: Enterprise Security, Multi-Tenancy & Compliance

Tests:
  1. PBKDF2 password hashing, salt uniqueness, and verification.
  2. In-memory credential store and user authentication (admin, analyst, viewer).
  3. Role-Based Access Control (RBAC) hierarchy and capability properties.
  4. Session token generation, structure, and claims decoding.
  5. Session token cryptographic signature tampering detection.
  6. Session token expiration enforcement.
  7. FastAPI /auth endpoints (login, cookie issuance, me, logout).
  8. NiceGUI page access guard and unauthenticated redirection.
  9. Multi-tenant dashboard scoping and tenant-filtering isolation.
  10. Frictionless development bypass mode when auth is disabled.
"""

from __future__ import annotations

import os
from collections.abc import Generator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from dashboard.auth import (
    DEFAULT_DEV_USER,
    SESSION_COOKIE_NAME,
    DashboardRole,
    DashboardUser,
    auth_router,
    authenticate_user,
    check_page_access,
    create_session_token,
    get_current_user,
    get_dashboard_user,
    hash_password,
    is_dashboard_auth_enabled,
    register_dashboard_user,
    reset_dashboard_users,
    set_current_user,
    verify_password,
    verify_session_token,
)


@pytest.fixture(autouse=True)
def reset_auth_state() -> Generator[None, None, None]:
    """Ensure clean auth environment and user store per test."""
    orig_env = os.environ.get("AGENTLENS_DASHBOARD_AUTH_ENABLED")
    set_current_user(None)
    reset_dashboard_users()
    yield
    set_current_user(None)
    reset_dashboard_users()
    if orig_env is not None:
        os.environ["AGENTLENS_DASHBOARD_AUTH_ENABLED"] = orig_env
    else:
        os.environ.pop("AGENTLENS_DASHBOARD_AUTH_ENABLED", None)


@pytest.fixture
def auth_client() -> TestClient:
    """FastAPI TestClient mounting the dashboard auth_router."""
    app = FastAPI(title="Test Auth App")
    app.include_router(auth_router)
    return TestClient(app)


def test_password_hashing_and_verification() -> None:
    """Verify PBKDF2 password hashing, unique salts, and constant-time verification."""
    pwd = "EnterpriseSecurePassword!99"
    hash1, salt1 = hash_password(pwd)
    hash2, salt2 = hash_password(pwd)

    # Different salts should produce distinct hashes
    assert salt1 != salt2
    assert hash1 != hash2

    # Verification must succeed for original password and fail for wrong password
    assert verify_password(pwd, hash1, salt1) is True
    assert verify_password("WrongPassword123", hash1, salt1) is False
    assert verify_password(pwd, hash2, salt2) is True


def test_user_registry_and_authentication() -> None:
    """Verify default seeded users and custom user registration/authentication."""
    # 1. Default admin
    admin = authenticate_user("admin", "admin123")
    assert admin is not None
    assert admin.username == "admin"
    assert admin.role == DashboardRole.ADMIN

    # 2. Default analyst
    analyst = authenticate_user("analyst", "analyst123")
    assert analyst is not None
    assert analyst.role == DashboardRole.ANALYST

    # 3. Default viewer
    viewer = authenticate_user("viewer", "viewer123")
    assert viewer is not None
    assert viewer.role == DashboardRole.VIEWER

    # 4. Invalid credentials
    assert authenticate_user("admin", "wrong_pass") is None
    assert authenticate_user("nonexistent", "admin123") is None

    # 5. Register custom user
    custom = register_dashboard_user(
        username="charlie",
        password="charlie_password",
        role=DashboardRole.ANALYST,
        tenant_id="tenant_charlie",
    )
    assert custom.username == "charlie"
    assert authenticate_user("charlie", "charlie_password") is not None


def test_role_hierarchy_and_permissions() -> None:
    """Verify 3-tier RBAC hierarchy and permission predicates."""
    viewer = DashboardUser(username="v", role=DashboardRole.VIEWER)
    analyst = DashboardUser(username="a", role=DashboardRole.ANALYST)
    admin = DashboardUser(username="adm", role=DashboardRole.ADMIN, tenant_id="default")

    # Viewer
    assert viewer.has_role(DashboardRole.VIEWER) is True
    assert viewer.has_role(DashboardRole.ANALYST) is False
    assert viewer.has_role(DashboardRole.ADMIN) is False
    assert viewer.can_analyze is False
    assert viewer.can_export_patches is False
    assert viewer.can_edit_rules is False
    assert viewer.can_manage_config is False

    # Analyst
    assert analyst.has_role(DashboardRole.VIEWER) is True
    assert analyst.has_role(DashboardRole.ANALYST) is True
    assert analyst.has_role(DashboardRole.ADMIN) is False
    assert analyst.can_analyze is True
    assert analyst.can_export_patches is True
    assert analyst.can_edit_rules is False
    assert analyst.can_manage_config is False

    # Admin
    assert admin.has_role(DashboardRole.VIEWER) is True
    assert admin.has_role(DashboardRole.ANALYST) is True
    assert admin.has_role(DashboardRole.ADMIN) is True
    assert admin.can_analyze is True
    assert admin.can_export_patches is True
    assert admin.can_edit_rules is True
    assert admin.can_manage_config is True
    assert admin.can_view_all_tenants is True


def test_session_token_creation_and_claims() -> None:
    """Verify HMAC-SHA256 session token generation and claim recovery."""
    user = DashboardUser(
        username="lead_analyst",
        role=DashboardRole.ANALYST,
        tenant_id="tenant_telecom",
        org_id="org_europe",
        display_name="Lead Analyst",
    )
    token = create_session_token(user, expires_in=3600.0)
    assert token.count(".") == 2

    recovered = verify_session_token(token)
    assert recovered is not None
    assert recovered.username == "lead_analyst"
    assert recovered.role == DashboardRole.ANALYST
    assert recovered.tenant_id == "tenant_telecom"
    assert recovered.org_id == "org_europe"
    assert recovered.display_name == "Lead Analyst"


def test_session_token_tampering_and_forgery() -> None:
    """Verify tampered session tokens or wrong secret keys fail signature verification."""
    user = DashboardUser(username="attacker", role=DashboardRole.VIEWER)
    token = create_session_token(user, secret_key="original-secret-key-32-chars-ok")

    parts = token.split(".")
    # Tampered signature
    tampered_sig = f"{parts[0]}.{parts[1]}.badSignatureBase64"
    assert verify_session_token(tampered_sig, secret_key="original-secret-key-32-chars-ok") is None

    # Altered payload (e.g. attempting privilege escalation to admin)
    altered_pld = f"{parts[0]}.eyJyZXBsYWNlZCI6InRydWUifQ.{parts[2]}"
    assert verify_session_token(altered_pld, secret_key="original-secret-key-32-chars-ok") is None

    # Decoding with incorrect secret key
    assert verify_session_token(token, secret_key="different-secret-key-000000000") is None


def test_session_token_expiration() -> None:
    """Verify expired session tokens are rejected immediately."""
    user = DashboardUser(username="timed_out", role=DashboardRole.VIEWER)
    # Token expired 10 minutes ago
    expired_token = create_session_token(user, expires_in=-600.0)
    assert verify_session_token(expired_token) is None


def test_fastapi_auth_router_login_logout(auth_client: TestClient) -> None:
    """Verify /auth/login sets cookie, /auth/me returns profile, and /auth/logout clears cookie."""
    # 1. Valid login
    resp = auth_client.post(
        "/auth/login",
        json={"username": "analyst", "password": "analyst123"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "authenticated"
    assert data["username"] == "analyst"
    assert data["role"] == "analyst"
    assert SESSION_COOKIE_NAME in resp.cookies
    token = resp.cookies[SESSION_COOKIE_NAME]

    # 2. Get profile with session cookie
    resp_me = auth_client.get(
        "/auth/me",
        cookies={SESSION_COOKIE_NAME: token},
    )
    assert resp_me.status_code == 200
    me = resp_me.json()
    assert me["username"] == "analyst"
    assert me["role"] == "analyst"
    assert me["permissions"]["can_analyze"] is True
    assert me["permissions"]["can_edit_rules"] is False

    # 3. Invalid login attempt -> 401
    resp_bad = auth_client.post(
        "/auth/login",
        json={"username": "analyst", "password": "wrong_password"},
    )
    assert resp_bad.status_code == 401

    # 4. Logout
    resp_logout = auth_client.post("/auth/logout")
    assert resp_logout.status_code == 200
    assert resp_logout.json()["status"] == "logged_out"


def test_dashboard_page_access_guard() -> None:
    """Verify check_page_access behavior when auth enabled vs disabled."""
    # When auth disabled (default), returns DEFAULT_DEV_USER
    os.environ["AGENTLENS_DASHBOARD_AUTH_ENABLED"] = "0"
    user = check_page_access()
    assert user == DEFAULT_DEV_USER
    assert user.has_role(DashboardRole.ADMIN) is True

    # When auth enabled
    os.environ["AGENTLENS_DASHBOARD_AUTH_ENABLED"] = "1"
    set_current_user(None)
    # Unauthenticated user returns None
    assert check_page_access() is None

    # Authenticated viewer
    viewer = get_dashboard_user("viewer")
    set_current_user(viewer)
    assert check_page_access() == viewer
    # Viewer requesting admin role returns None
    assert check_page_access(required_role=DashboardRole.ADMIN) is None
    # Viewer requesting viewer role succeeds
    assert check_page_access(required_role=DashboardRole.VIEWER) == viewer


def test_multi_tenant_user_isolation() -> None:
    """Verify tenant scoping properties across users."""
    alice = get_dashboard_user("alice_corp")
    assert alice is not None
    assert alice.tenant_id == "tenant_alpha"
    assert alice.can_view_all_tenants is False

    bob = get_dashboard_user("bob_corp")
    assert bob is not None
    assert bob.tenant_id == "tenant_beta"
    assert bob.can_view_all_tenants is False

    admin = get_dashboard_user("admin")
    assert admin is not None
    assert admin.tenant_id == "default"
    assert admin.can_view_all_tenants is True


def test_zero_friction_dev_bypass() -> None:
    """Verify dashboard runs with zero-config development defaults when auth is disabled."""
    os.environ["AGENTLENS_DASHBOARD_AUTH_ENABLED"] = "0"
    assert is_dashboard_auth_enabled() is False

    curr = get_current_user()
    assert curr is not None
    assert curr.username == "developer"
    assert curr.role == DashboardRole.ADMIN
    assert curr.can_analyze is True
    assert curr.can_edit_rules is True
