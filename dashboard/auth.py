"""
dashboard/auth.py — AgentLens NiceGUI Dashboard Authentication & RBAC Engine
=============================================================================
Day 73: Phase F — Enterprise Security, Multi-Tenancy & Compliance

Features:
  1. Role-Based Access Control (RBAC): viewer, analyst, admin hierarchy.
  2. Zero-dependency HMAC-SHA256 signed session tokens & secure cookies.
  3. PBKDF2-HMAC-SHA256 password hashing and user registry.
  4. NiceGUI /login page and header user profile badges.
  5. Multi-tenant dashboard scoping based on authenticated user tenant.
  6. Zero-friction development bypass mode (AGENTLENS_DASHBOARD_AUTH_ENABLED=0).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from contextvars import ContextVar
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from fastapi import APIRouter, Cookie, HTTPException, Response, status
from pydantic import BaseModel

# ── Secret Key Management ─────────────────────────────────────────────────────
DEFAULT_DASHBOARD_SECRET = "agentlens-default-dashboard-secret-key-32-chars-ok"
SESSION_COOKIE_NAME = "agentlens_session"


def _get_dashboard_secret() -> str:
    """Resolve HMAC secret for signing dashboard session cookies."""
    env_secret = os.getenv("AGENTLENS_DASHBOARD_SECRET") or os.getenv("AGENTLENS_JWT_SECRET")
    if env_secret:
        return env_secret
    try:
        from config.config_loader import get as cfg_get

        cfg_sec = cfg_get("dashboard", "session_secret") or cfg_get("api", "jwt_secret")
        if cfg_sec:
            return str(cfg_sec)
    except Exception:
        pass
    return DEFAULT_DASHBOARD_SECRET


# ── 1. Role Hierarchy & User Model ───────────────────────────────────────────


class DashboardRole(StrEnum):
    """User roles determining access level within the AgentLens Dashboard."""

    VIEWER = "viewer"
    ANALYST = "analyst"
    ADMIN = "admin"


ROLE_HIERARCHY: dict[DashboardRole, int] = {
    DashboardRole.VIEWER: 1,
    DashboardRole.ANALYST: 2,
    DashboardRole.ADMIN: 3,
}


@dataclass
class DashboardUser:
    """Authenticated user profile with role permissions and tenant scoping."""

    username: str
    role: DashboardRole
    tenant_id: str = "default"
    org_id: str = "default"
    display_name: str = ""

    def has_role(self, required_role: str | DashboardRole) -> bool:
        """Return True if user's role meets or exceeds required_role in hierarchy."""
        if isinstance(required_role, str):
            try:
                required_role = DashboardRole(required_role.lower())
            except ValueError:
                return False
        user_level = ROLE_HIERARCHY.get(self.role, 0)
        req_level = ROLE_HIERARCHY.get(required_role, 0)
        return user_level >= req_level

    @property
    def can_analyze(self) -> bool:
        """Whether user can trigger or rerun arbiter analyses."""
        return self.has_role(DashboardRole.ANALYST)

    @property
    def can_export_patches(self) -> bool:
        """Whether user can copy, export, or apply prompt remediation patches."""
        return self.has_role(DashboardRole.ANALYST)

    @property
    def can_edit_rules(self) -> bool:
        """Whether user can add, edit, or toggle rules in the rules catalog."""
        return self.has_role(DashboardRole.ADMIN)

    @property
    def can_manage_config(self) -> bool:
        """Whether user can view or update server configuration."""
        return self.has_role(DashboardRole.ADMIN)

    @property
    def can_manage_api_keys(self) -> bool:
        """Whether user can generate or revoke programmatic API keys."""
        return self.has_role(DashboardRole.ADMIN)

    @property
    def can_view_all_tenants(self) -> bool:
        """Global administrators assigned to 'default' tenant can inspect all tenants."""
        return self.role == DashboardRole.ADMIN and self.tenant_id == "default"


# Default dev user when authentication is disabled
DEFAULT_DEV_USER = DashboardUser(
    username="developer",
    role=DashboardRole.ADMIN,
    tenant_id="default",
    org_id="default",
    display_name="Local Developer",
)

# ContextVar for thread/request local user scoping
_current_user_ctx: ContextVar[DashboardUser | None] = ContextVar("_current_user_ctx", default=None)


def set_current_user(user: DashboardUser | None) -> None:
    """Explicitly set current user in context (useful for testing & middleware)."""
    _current_user_ctx.set(user)


# ── 2. Password Hashing & In-Memory User Registry ────────────────────────────


def hash_password(password: str, salt: bytes | None = None) -> tuple[str, str]:
    """Hash password using PBKDF2-HMAC-SHA256 with 100,000 iterations."""
    if salt is None:
        salt = os.urandom(16)
    key = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 100_000)
    return key.hex(), salt.hex()


def verify_password(password: str, stored_hash: str, stored_salt: str) -> bool:
    """Constant-time password verification against stored PBKDF2 hash and salt."""
    salt = bytes.fromhex(stored_salt)
    expected_key = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 100_000).hex()
    return hmac.compare_digest(expected_key, stored_hash)


@dataclass
class _UserRecord:
    user: DashboardUser
    password_hash: str
    salt: str


_USER_STORE: dict[str, _UserRecord] = {}


def register_dashboard_user(
    username: str,
    password: str,
    role: DashboardRole = DashboardRole.VIEWER,
    tenant_id: str = "default",
    org_id: str = "default",
    display_name: str = "",
) -> DashboardUser:
    """Register or update a dashboard user in the credential store."""
    pwd_hash, salt = hash_password(password)
    user = DashboardUser(
        username=username,
        role=role,
        tenant_id=tenant_id,
        org_id=org_id,
        display_name=display_name or username.capitalize(),
    )
    _USER_STORE[username] = _UserRecord(user=user, password_hash=pwd_hash, salt=salt)
    return user


def authenticate_user(username: str, password: str) -> DashboardUser | None:
    """Verify credentials and return DashboardUser if valid, otherwise None."""
    record = _USER_STORE.get(username)
    if not record:
        return None
    if verify_password(password, record.password_hash, record.salt):
        return record.user
    return None


def get_dashboard_user(username: str) -> DashboardUser | None:
    """Lookup user by username without password check."""
    rec = _USER_STORE.get(username)
    return rec.user if rec else None


def reset_dashboard_users() -> None:
    """Seed standard default users for enterprise testing."""
    _USER_STORE.clear()
    register_dashboard_user(
        "admin", "admin123", DashboardRole.ADMIN, tenant_id="default", display_name="System Admin"
    )
    register_dashboard_user(
        "analyst",
        "analyst123",
        DashboardRole.ANALYST,
        tenant_id="default",
        display_name="Lead Analyst",
    )
    register_dashboard_user(
        "viewer",
        "viewer123",
        DashboardRole.VIEWER,
        tenant_id="default",
        display_name="Read-Only Viewer",
    )
    # Tenant-specific users for multi-tenant isolation testing
    register_dashboard_user(
        "alice_corp",
        "alice123",
        DashboardRole.ANALYST,
        tenant_id="tenant_alpha",
        display_name="Alice (Alpha)",
    )
    register_dashboard_user(
        "bob_corp",
        "bob123",
        DashboardRole.VIEWER,
        tenant_id="tenant_beta",
        display_name="Bob (Beta)",
    )


# Seed initial users on module import
reset_dashboard_users()


# ── 3. Session Token & Cookie Cryptography ────────────────────────────────────


def _b64encode_str(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("utf-8").rstrip("=")


def _b64decode_str(data: str) -> bytes:
    rem = len(data) % 4
    if rem > 0:
        data += "=" * (4 - rem)
    return base64.urlsafe_b64decode(data.encode("utf-8"))


def create_session_token(
    user: DashboardUser,
    expires_in: float = 86400.0,
    secret_key: str | None = None,
) -> str:
    """
    Generate an HMAC-SHA256 signed session token for the user.
    Token structure: base64(header).base64(payload).base64(signature)
    """
    secret = secret_key or _get_dashboard_secret()
    now = time.time()
    header = {"alg": "HS256", "typ": "SESSION"}
    payload = {
        "sub": user.username,
        "role": user.role.value,
        "tenant_id": user.tenant_id,
        "org_id": user.org_id,
        "display_name": user.display_name,
        "iat": int(now),
        "exp": int(now + expires_in),
    }

    hdr_b64 = _b64encode_str(json.dumps(header, separators=(",", ":")).encode())
    pld_b64 = _b64encode_str(json.dumps(payload, separators=(",", ":")).encode())
    signing_input = f"{hdr_b64}.{pld_b64}".encode()
    sig = hmac.new(secret.encode(), signing_input, hashlib.sha256).digest()
    sig_b64 = _b64encode_str(sig)

    return f"{hdr_b64}.{pld_b64}.{sig_b64}"


def verify_session_token(
    token: str,
    secret_key: str | None = None,
) -> DashboardUser | None:
    """
    Verify signature and expiration of a session token, returning DashboardUser.
    Returns None if signature is forged, token malformed, or expired.
    """
    if not token or not isinstance(token, str):
        return None
    parts = token.strip().split(".")
    if len(parts) != 3:
        return None

    hdr_b64, pld_b64, sig_b64 = parts
    secret = secret_key or _get_dashboard_secret()

    # 1. Verify Signature
    signing_input = f"{hdr_b64}.{pld_b64}".encode()
    expected_sig = hmac.new(secret.encode(), signing_input, hashlib.sha256).digest()
    try:
        actual_sig = _b64decode_str(sig_b64)
        if not hmac.compare_digest(actual_sig, expected_sig):
            return None
    except Exception:
        return None

    # 2. Decode Payload
    try:
        payload = json.loads(_b64decode_str(pld_b64).decode("utf-8"))
    except Exception:
        return None

    # 3. Expiration Check
    exp = payload.get("exp", 0)
    if time.time() > exp:
        return None

    # 4. Construct User
    username = payload.get("sub", "")
    role_str = payload.get("role", DashboardRole.VIEWER.value)
    tenant_id = payload.get("tenant_id", "default")
    org_id = payload.get("org_id", "default")
    display_name = payload.get("display_name", "")

    try:
        role = DashboardRole(role_str)
    except ValueError:
        role = DashboardRole.VIEWER

    return DashboardUser(
        username=username,
        role=role,
        tenant_id=tenant_id,
        org_id=org_id,
        display_name=display_name,
    )


# ── 4. Dashboard Auth Status & Access Checks ──────────────────────────────────


def is_dashboard_auth_enabled() -> bool:
    """
    Determine if dashboard requires login authentication.
    Defaults to False for frictionless local dev and legacy tests.
    Enable via AGENTLENS_DASHBOARD_AUTH_ENABLED=1 or config.yaml dashboard.auth_enabled.
    """
    env_flag = os.getenv("AGENTLENS_DASHBOARD_AUTH_ENABLED")
    if env_flag is not None:
        return env_flag.strip().lower() in ("1", "true", "yes", "on")

    try:
        from config.config_loader import get as cfg_get

        cfg_auth = cfg_get("dashboard", "auth_enabled")
        if cfg_auth is not None:
            return bool(cfg_auth)
    except Exception:
        pass

    return False


def get_current_user() -> DashboardUser | None:
    """
    Resolve currently authenticated dashboard user.
    If auth is disabled, returns DEFAULT_DEV_USER.
    Checks thread context, NiceGUI app.storage.user, or session token.
    """
    if not is_dashboard_auth_enabled():
        return DEFAULT_DEV_USER

    # 1. Check thread/request contextvar
    ctx_user = _current_user_ctx.get()
    if ctx_user is not None:
        return ctx_user

    # 2. Check NiceGUI app.storage.user
    try:
        from nicegui import app

        token = app.storage.user.get("session_token")
        if token:
            user = verify_session_token(token)
            if user:
                return user
    except Exception:
        pass

    return None


def check_page_access(
    required_role: DashboardRole | str | None = None,
) -> DashboardUser | None:
    """
    Guard for NiceGUI pages.
    - If auth disabled: returns DEFAULT_DEV_USER.
    - If unauthenticated: redirects browser to /login and returns None.
    - If role insufficient: shows warning, redirects to /, returns None.
    - Otherwise returns authenticated DashboardUser.
    """
    if not is_dashboard_auth_enabled():
        return DEFAULT_DEV_USER

    user = get_current_user()
    if user is None:
        try:
            from nicegui import ui

            ui.navigate.to("/login")
        except Exception:
            pass
        return None

    if required_role is not None and not user.has_role(required_role):
        try:
            from nicegui import ui

            req_str = (
                required_role.value
                if isinstance(required_role, DashboardRole)
                else str(required_role)
            )
            ui.notify(
                f"Access Denied: Requires '{req_str}' role (you are '{user.role.value}')",
                type="warning",
                position="top",
            )
            ui.navigate.to("/")
        except Exception:
            pass
        return None

    return user


# ── 5. NiceGUI UI Components (Login Page & Header Badges) ─────────────────────


def render_user_badge() -> None:
    """Render user identity, role badge, and logout action in the dashboard header."""
    from nicegui import app, ui

    from dashboard.theme import AMBER, CYAN, GREEN, PURPLE, TEXT_MUTED

    user = get_current_user()
    if not user:
        return

    # Role colors
    role_colors = {
        DashboardRole.ADMIN: PURPLE,
        DashboardRole.ANALYST: CYAN,
        DashboardRole.VIEWER: GREEN,
    }
    col = role_colors.get(user.role, AMBER)

    with ui.element("div").style("display:flex;align-items:center;gap:10px;margin-left:12px;"):
        # User name & role tag
        tenant_tag = f" ({user.tenant_id})" if user.tenant_id != "default" else ""
        ui.html(
            f'<div style="font-size:12px;display:flex;align-items:center;gap:6px;">'
            f'<span style="color:#e6edf3;font-weight:600;">{user.display_name or user.username}</span>'
            f'<span style="background:{col}22;color:{col};border:1px solid {col}66;'
            f'padding:2px 6px;border-radius:4px;font-size:10px;font-weight:700;text-transform:uppercase;">'
            f"{user.role.value}{tenant_tag}</span>"
            f"</div>"
        )

        # Logout button if authentication is active
        if is_dashboard_auth_enabled():

            def _logout():
                try:
                    app.storage.user.clear()
                except Exception:
                    pass
                set_current_user(None)
                ui.notify("Logged out successfully", type="info", timeout=1500)
                ui.navigate.to("/login")

            ui.button("Logout", on_click=_logout).props("flat dense").style(
                f"color:{TEXT_MUTED};font-size:11px;padding:2px 8px;border-radius:4px;"
            )


def render_login_page() -> None:
    """Render full-page AgentLens dark-themed Login view."""
    from nicegui import app, ui

    from dashboard.theme import (
        BG,
        BG_SIDEBAR,
        BORDER,
        CYAN,
        GLOBAL_CSS,
        GREEN,
        RED,
        TEXT,
        TEXT_MUTED,
    )

    # Inject global CSS
    ui.add_head_html(GLOBAL_CSS)
    ui.query("body").style(f"background:{BG};color:{TEXT};min-height:100vh;")

    # If already logged in, redirect home
    if is_dashboard_auth_enabled():
        existing_user = get_current_user()
        if existing_user:
            ui.navigate.to("/")
            return

    with ui.element("div").style(
        "display:flex;justify-content:center;align-items:center;min-height:90vh;padding:20px;"
    ):
        with ui.card().style(
            f"width:100%;max-width:420px;background:{BG_SIDEBAR};border:1px solid {BORDER};"
            f"border-radius:12px;padding:32px;box-shadow:0 8px 32px rgba(0,0,0,0.4);"
        ):
            # Brand Header
            ui.html(
                f"""
                <div style="text-align:center;margin-bottom:24px;">
                  <div style="font-size:24px;font-weight:700;color:#fff;letter-spacing:-0.5px;">
                    Agent<span style="color:{CYAN};">Lens</span>
                  </div>
                  <div style="font-size:12px;color:{TEXT_MUTED};margin-top:4px;">
                    Enterprise Multi-Agent Incident Arbiter &amp; Observability
                  </div>
                </div>
                """
            )

            # Error message container
            error_label = ui.label("").style(
                f"color:{RED};font-size:12px;text-align:center;display:none;"
            )

            # Form fields
            username_input = (
                ui.input(label="Username", placeholder="e.g. admin, analyst, viewer")
                .props("outlined dense dark")
                .style("width:100%;margin-bottom:12px;")
            )
            password_input = (
                ui.input(label="Password", placeholder="••••••••", password=True)
                .props("outlined dense dark")
                .style("width:100%;margin-bottom:20px;")
            )

            async def _do_login():
                username = username_input.value.strip() if username_input.value else ""
                password = password_input.value.strip() if password_input.value else ""

                if not username or not password:
                    error_label.set_text("Please enter both username and password.")
                    error_label.style("display:block;")
                    return

                user = authenticate_user(username, password)
                if not user:
                    error_label.set_text("Invalid username or password.")
                    error_label.style("display:block;")
                    ui.notify("Authentication failed", type="negative", position="top")
                    return

                error_label.style("display:none;")

                # Issue token & store in session
                token = create_session_token(user)
                try:
                    app.storage.user["session_token"] = token
                    app.storage.user["username"] = user.username
                    app.storage.user["role"] = user.role.value
                    app.storage.user["tenant_id"] = user.tenant_id
                except Exception:
                    pass
                set_current_user(user)

                ui.notify(f"Welcome back, {user.display_name or user.username}!", type="positive")
                ui.navigate.to("/")

            password_input.on("keydown.enter", _do_login)
            username_input.on("keydown.enter", _do_login)

            # Submit button
            ui.button("Sign In", on_click=_do_login).props("unelevated").style(
                f"width:100%;background:{CYAN};color:#000;font-weight:700;padding:10px;border-radius:6px;cursor:pointer;"
            )

            # Quick helper for testing
            ui.html(
                f"""
                <div style="margin-top:24px;padding-top:16px;border-top:1px solid {BORDER};font-size:11px;color:{TEXT_MUTED};">
                  <div style="font-weight:600;margin-bottom:6px;color:#8b949e;">Demo Credentials:</div>
                  <div style="display:flex;justify-content:space-between;margin-bottom:2px;">
                    <span><b>admin</b> / admin123</span><span style="color:{CYAN};">System Admin</span>
                  </div>
                  <div style="display:flex;justify-content:space-between;margin-bottom:2px;">
                    <span><b>analyst</b> / analyst123</span><span style="color:{GREEN};">Arbiter Analyst</span>
                  </div>
                  <div style="display:flex;justify-content:space-between;">
                    <span><b>viewer</b> / viewer123</span><span style="color:#8b949e;">Read-Only</span>
                  </div>
                </div>
                """
            )


# ── 6. FastAPI Router for Direct Session / API Authentication ─────────────────

auth_router = APIRouter(prefix="/auth", tags=["auth"])


class LoginRequest(BaseModel):
    username: str
    password: str


class LoginResponse(BaseModel):
    status: str
    token: str
    username: str
    role: str
    tenant_id: str
    display_name: str


@auth_router.post("/login", response_model=LoginResponse)
def api_login(req: LoginRequest, response: Response) -> LoginResponse:
    """Authenticate with username and password, setting secure session cookie."""
    user = authenticate_user(req.username, req.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
        )

    token = create_session_token(user)
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=86400,
    )
    return LoginResponse(
        status="authenticated",
        token=token,
        username=user.username,
        role=user.role.value,
        tenant_id=user.tenant_id,
        display_name=user.display_name or user.username,
    )


@auth_router.post("/logout")
def api_logout(response: Response) -> dict[str, str]:
    """Clear session cookie and invalidate current user context."""
    response.delete_cookie(key=SESSION_COOKIE_NAME)
    set_current_user(None)
    return {"status": "logged_out"}


@auth_router.get("/me")
def api_me(
    agentlens_session: str | None = Cookie(default=None),
) -> dict[str, Any]:
    """Return currently authenticated user profile and permissions."""
    user: DashboardUser | None = None
    if agentlens_session:
        user = verify_session_token(agentlens_session)

    if not user:
        user = get_current_user()

    if not user:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Not authenticated")

    return {
        "username": user.username,
        "role": user.role.value,
        "tenant_id": user.tenant_id,
        "org_id": user.org_id,
        "display_name": user.display_name,
        "permissions": {
            "can_analyze": user.can_analyze,
            "can_export_patches": user.can_export_patches,
            "can_edit_rules": user.can_edit_rules,
            "can_manage_config": user.can_manage_config,
            "can_manage_api_keys": user.can_manage_api_keys,
            "can_view_all_tenants": user.can_view_all_tenants,
        },
    }
