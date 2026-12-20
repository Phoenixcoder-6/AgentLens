"""
scripts/verify_day73.py — Day 73 NiceGUI Dashboard RBAC, Login & Session Release Gate
=====================================================================================
Phase F: Enterprise Security, Multi-Tenancy & Compliance

Checks:
  1. PBKDF2 Password Hashing & Constant-Time Verification.
  2. In-Memory User Credential Store & Role Registry.
  3. 3-Tier Role-Based Access Control (RBAC) Hierarchy & Capabilities.
  4. HMAC-SHA256 Session Token Engine (signing, tampering detection & expiration).
  5. FastAPI Session Authentication Router (/auth/login, cookie, /auth/me, /auth/logout).
  6. Dashboard Page Access Guard & Role-Gated Redirection.
  7. Multi-Tenant Dashboard Context Scoping (tenant-filtering vs superuser admin).
  8. Zero-Friction Development Bypass Mode (backward compatibility).
"""

# ruff: noqa: E402

from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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


def _create_test_app() -> TestClient:
    """Create a FastAPI test client with the auth router mounted."""
    app = FastAPI(title="AgentLens Dashboard Auth Verification")
    app.include_router(auth_router)
    return TestClient(app)


def check_1_password_hashing() -> bool:
    """Check 1: Verify PBKDF2-HMAC-SHA256 password hashing, salt uniqueness, and verification."""
    print("\n[Check 1/8] PBKDF2 Password Hashing & Verification...")

    password = "SuperSecretPassword123!"
    h1, s1 = hash_password(password)
    h2, s2 = hash_password(password)

    if s1 == s2:
        print("FAIL: Salts generated for two hashes must be unique")
        return False
    if h1 == h2:
        print("FAIL: Hashes with different salts must not match")
        return False

    if not verify_password(password, h1, s1):
        print("FAIL: Verification of correct password failed")
        return False
    if verify_password("WrongPassword!", h1, s1):
        print("FAIL: Wrong password incorrectly verified")
        return False

    print("PASS: PBKDF2-HMAC-SHA256 hashing and constant-time verification passed.")
    return True


def check_2_user_credential_registry() -> bool:
    """Check 2: Verify in-memory user registry and authentication for default roles."""
    print("\n[Check 2/8] In-Memory User Credential Store & Role Registry...")

    reset_dashboard_users()

    # 1. Admin authentication
    admin = authenticate_user("admin", "admin123")
    if not admin or admin.role != DashboardRole.ADMIN:
        print(f"FAIL: Admin user authentication failed: {admin}")
        return False

    # 2. Analyst authentication
    analyst = authenticate_user("analyst", "analyst123")
    if not analyst or analyst.role != DashboardRole.ANALYST:
        print(f"FAIL: Analyst user authentication failed: {analyst}")
        return False

    # 3. Viewer authentication
    viewer = authenticate_user("viewer", "viewer123")
    if not viewer or viewer.role != DashboardRole.VIEWER:
        print(f"FAIL: Viewer user authentication failed: {viewer}")
        return False

    # 4. Custom user registration
    custom = register_dashboard_user(
        "auditor", "audit123", DashboardRole.VIEWER, tenant_id="tenant_audit"
    )
    if custom.username != "auditor" or authenticate_user("auditor", "audit123") is None:
        print("FAIL: Custom user registration/authentication failed")
        return False

    print("PASS: User credential store and authentication operational for all tiers.")
    return True


def check_3_rbac_hierarchy() -> bool:
    """Check 3: Verify 3-tier RBAC hierarchy and permission capabilities."""
    print("\n[Check 3/8] 3-Tier RBAC Hierarchy & Permissions...")

    viewer = DashboardUser(username="v", role=DashboardRole.VIEWER)
    analyst = DashboardUser(username="a", role=DashboardRole.ANALYST)
    admin = DashboardUser(username="adm", role=DashboardRole.ADMIN, tenant_id="default")

    # Viewer permissions
    if not viewer.has_role(DashboardRole.VIEWER) or viewer.has_role(DashboardRole.ANALYST):
        print("FAIL: Viewer role hierarchy check failed")
        return False
    if viewer.can_analyze or viewer.can_export_patches or viewer.can_edit_rules:
        print("FAIL: Viewer must not have write/analyze/rule capabilities")
        return False

    # Analyst permissions
    if not analyst.has_role(DashboardRole.VIEWER) or not analyst.has_role(DashboardRole.ANALYST):
        print("FAIL: Analyst must satisfy both Viewer and Analyst role checks")
        return False
    if analyst.has_role(DashboardRole.ADMIN):
        print("FAIL: Analyst must not satisfy Admin role check")
        return False
    if not analyst.can_analyze or not analyst.can_export_patches:
        print("FAIL: Analyst must have analyze and export patch capabilities")
        return False
    if analyst.can_edit_rules or analyst.can_manage_config:
        print("FAIL: Analyst must not have rule/config management capabilities")
        return False

    # Admin permissions
    if not admin.has_role(DashboardRole.ADMIN) or not admin.has_role(DashboardRole.ANALYST):
        print("FAIL: Admin must satisfy all role checks")
        return False
    if not admin.can_analyze or not admin.can_export_patches or not admin.can_edit_rules:
        print("FAIL: Admin must have all capabilities")
        return False

    print("PASS: RBAC hierarchy (viewer < analyst < admin) evaluates capabilities accurately.")
    return True


def check_4_session_token_cryptography() -> bool:
    """Check 4: Verify HMAC-SHA256 session token generation, claims, tampering, and expiration."""
    print("\n[Check 4/8] HMAC-SHA256 Session Token Engine...")

    user = DashboardUser(
        username="sec_engineer",
        role=DashboardRole.ANALYST,
        tenant_id="tenant_cloud",
        org_id="org_cyber",
        display_name="Security Engineer",
    )
    secret = "day73-verification-secret-32-chars-ok"

    # 1. Valid token creation and claim recovery
    token = create_session_token(user, expires_in=3600.0, secret_key=secret)
    parts = token.split(".")
    if len(parts) != 3:
        print(f"FAIL: Token must have 3 parts, got {len(parts)}")
        return False

    recovered = verify_session_token(token, secret_key=secret)
    if (
        not recovered
        or recovered.username != "sec_engineer"
        or recovered.role != DashboardRole.ANALYST
    ):
        print(f"FAIL: Token claim recovery failed: {recovered}")
        return False
    if recovered.tenant_id != "tenant_cloud" or recovered.org_id != "org_cyber":
        print(f"FAIL: Tenant claims recovery failed: {recovered}")
        return False

    # 2. Tampered signature rejection
    tampered_sig = parts[0] + "." + parts[1] + ".invalidSignatureB64"
    if verify_session_token(tampered_sig, secret_key=secret) is not None:
        print("FAIL: Tampered token signature was not rejected")
        return False

    # 3. Altered payload rejection
    altered_pld = parts[0] + ".eyJzdWIiOiJhZG1pbiIsInJvbGUiOiJhZG1pbiJ9." + parts[2]
    if verify_session_token(altered_pld, secret_key=secret) is not None:
        print("FAIL: Altered payload was not rejected")
        return False

    # 4. Expired token rejection
    expired_token = create_session_token(user, expires_in=-100.0, secret_key=secret)
    if verify_session_token(expired_token, secret_key=secret) is not None:
        print("FAIL: Expired session token was not rejected")
        return False

    print(
        "PASS: Session token creation, claims verification, tampering detection, and expiration operational."
    )
    return True


def check_5_fastapi_auth_endpoints() -> bool:
    """Check 5: Verify FastAPI session auth endpoints (login, cookie issuance, me, logout)."""
    print(
        "\n[Check 5/8] FastAPI Session Auth Router (/auth/login, cookie, /auth/me, /auth/logout)..."
    )

    client = _create_test_app()

    # 1. Successful login
    resp_login = client.post("/auth/login", json={"username": "analyst", "password": "analyst123"})
    if resp_login.status_code != 200:
        print(f"FAIL: Login expected 200, got {resp_login.status_code}: {resp_login.text}")
        return False
    data = resp_login.json()
    if data.get("status") != "authenticated" or data.get("role") != "analyst":
        print(f"FAIL: Unexpected login response body: {data}")
        return False
    if SESSION_COOKIE_NAME not in resp_login.cookies:
        print("FAIL: Session cookie was not set on login response")
        return False

    cookie_val = resp_login.cookies[SESSION_COOKIE_NAME]

    # 2. Query /auth/me with cookie
    client.cookies.set(SESSION_COOKIE_NAME, cookie_val)
    resp_me = client.get("/auth/me")
    if resp_me.status_code != 200:
        print(f"FAIL: /auth/me expected 200, got {resp_me.status_code}")
        return False
    me = resp_me.json()
    if me.get("username") != "analyst" or me.get("permissions", {}).get("can_analyze") is not True:
        print(f"FAIL: /auth/me returned incorrect permissions: {me}")
        return False

    # 3. Invalid login rejection
    resp_bad = client.post("/auth/login", json={"username": "analyst", "password": "wrong"})
    if resp_bad.status_code != 401:
        print(f"FAIL: Invalid login expected 401, got {resp_bad.status_code}")
        return False

    # 4. Logout
    resp_logout = client.post("/auth/logout")
    if resp_logout.status_code != 200 or resp_logout.json().get("status") != "logged_out":
        print(f"FAIL: Logout failed: {resp_logout.status_code}")
        return False

    print(
        "PASS: Session auth endpoints successfully issue, verify, and invalidate session cookies."
    )
    return True


def check_6_dashboard_page_access_guard() -> bool:
    """Check 6: Verify check_page_access guards routes and enforces role checks."""
    print("\n[Check 6/8] Dashboard Page Access Guard & Role Protection...")

    os.environ["AGENTLENS_DASHBOARD_AUTH_ENABLED"] = "1"
    set_current_user(None)

    try:
        # Unauthenticated user access returns None (triggers redirect)
        user_none = check_page_access()
        if user_none is not None:
            print(f"FAIL: Unauthenticated access expected None, got {user_none}")
            return False

        # Authenticated viewer
        viewer = get_dashboard_user("viewer")
        set_current_user(viewer)
        res_viewer = check_page_access()
        if res_viewer != viewer:
            print(f"FAIL: Expected viewer user, got {res_viewer}")
            return False

        # Viewer attempting admin-restricted page access returns None
        res_denied = check_page_access(required_role=DashboardRole.ADMIN)
        if res_denied is not None:
            print(f"FAIL: Viewer accessing admin page should return None, got {res_denied}")
            return False

        # Authenticated admin
        admin = get_dashboard_user("admin")
        set_current_user(admin)
        res_admin = check_page_access(required_role=DashboardRole.ADMIN)
        if res_admin != admin:
            print(f"FAIL: Admin accessing admin page failed: {res_admin}")
            return False

    finally:
        set_current_user(None)
        os.environ.pop("AGENTLENS_DASHBOARD_AUTH_ENABLED", None)

    print("PASS: Page access guard properly gates unauthenticated and unauthorized requests.")
    return True


def check_7_multitenant_dashboard_isolation() -> bool:
    """Check 7: Verify multi-tenant dashboard scoping based on authenticated user tenant."""
    print("\n[Check 7/8] Multi-Tenant Dashboard Context Scoping...")

    alice = get_dashboard_user("alice_corp")
    bob = get_dashboard_user("bob_corp")
    admin = get_dashboard_user("admin")

    if not alice or alice.tenant_id != "tenant_alpha" or alice.can_view_all_tenants:
        print(f"FAIL: Alice tenant properties incorrect: {alice}")
        return False

    if not bob or bob.tenant_id != "tenant_beta" or bob.can_view_all_tenants:
        print(f"FAIL: Bob tenant properties incorrect: {bob}")
        return False

    if not admin or admin.tenant_id != "default" or not admin.can_view_all_tenants:
        print(f"FAIL: Admin global tenant properties incorrect: {admin}")
        return False

    print(
        "PASS: Multi-tenant dashboard scoping isolates tenant users while granting admin global view."
    )
    return True


def check_8_zero_friction_dev_bypass() -> bool:
    """Check 8: Verify zero-friction development bypass mode when auth is disabled."""
    print("\n[Check 8/8] Zero-Friction Development Bypass Mode...")

    os.environ["AGENTLENS_DASHBOARD_AUTH_ENABLED"] = "0"
    set_current_user(None)

    try:
        if is_dashboard_auth_enabled():
            print("FAIL: is_dashboard_auth_enabled returned True when disabled")
            return False

        dev_user = get_current_user()
        if not dev_user or dev_user.role != DashboardRole.ADMIN or not dev_user.can_analyze:
            print(f"FAIL: Development user missing admin capabilities: {dev_user}")
            return False

        # Page access returns dev user directly without redirection
        guard_user = check_page_access()
        if guard_user != DEFAULT_DEV_USER:
            print(
                f"FAIL: check_page_access in dev mode expected DEFAULT_DEV_USER, got {guard_user}"
            )
            return False

    finally:
        os.environ.pop("AGENTLENS_DASHBOARD_AUTH_ENABLED", None)

    print("PASS: Development bypass provides seamless zero-config local operation.")
    return True


def run_all_checks() -> bool:
    """Execute all Day 73 verification checks."""
    print("=" * 80)
    print(" AgentLens Day 73 Verification Gate: Dashboard RBAC & Session Management")
    print("=" * 80)

    checks = [
        ("Check 1: Password Hashing", check_1_password_hashing),
        ("Check 2: User Credential Registry", check_2_user_credential_registry),
        ("Check 3: RBAC Hierarchy", check_3_rbac_hierarchy),
        ("Check 4: Session Token Cryptography", check_4_session_token_cryptography),
        ("Check 5: FastAPI Auth Endpoints", check_5_fastapi_auth_endpoints),
        ("Check 6: Dashboard Page Access Guard", check_6_dashboard_page_access_guard),
        ("Check 7: Multi-Tenant Scoping", check_7_multitenant_dashboard_isolation),
        ("Check 8: Zero-Friction Dev Bypass", check_8_zero_friction_dev_bypass),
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
        print(" [GATE PASS] All 8 Day 73 Dashboard Auth & RBAC Checks PASSED Successfully!")
        print("=" * 80)
        return True
    else:
        print(" [GATE FAIL] One or more Day 73 verification checks failed.")
        print("=" * 80)
        return False


if __name__ == "__main__":
    success = run_all_checks()
    sys.exit(0 if success else 1)
