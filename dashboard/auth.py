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
import logging
import os
import secrets
import threading
import time
from contextvars import ContextVar
from dataclasses import dataclass
from enum import StrEnum
from typing import Any
from urllib.parse import urlencode

from fastapi import APIRouter, Cookie, HTTPException, Response, status
from fastapi.responses import RedirectResponse
from pydantic import BaseModel

logger = logging.getLogger(__name__)

# ── Secret Key Management ─────────────────────────────────────────────────────
DEFAULT_DASHBOARD_SECRET = "agentlens-default-dashboard-secret-key-32-chars-ok"
SESSION_COOKIE_NAME = "agentlens_session"
OIDC_STATE_COOKIE_NAME = "agentlens_oidc_state"

# RFC 8017 §9.2 ASN.1 DigestInfo prefix for SHA-256 (RSASSA-PKCS1-v1_5)
_PKCS1_SHA256_PREFIX = bytes.fromhex("3031300d060960864801650304020105000420")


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
    is_demo: bool = False


_USER_STORE: dict[str, _UserRecord] = {}


def is_demo_users_disabled() -> bool:
    """Return True if seeded demo dashboard credentials should be disabled."""
    env_flag = os.getenv("AGENTLENS_DISABLE_DEMO_USERS")
    if env_flag is not None:
        return env_flag.strip().lower() in ("1", "true", "yes", "on")
    try:
        from config.config_loader import get as cfg_get

        val = cfg_get("dashboard", "disable_demo_users")
        if val is not None:
            return bool(val)
    except Exception:
        pass
    return False


def is_cookie_secure() -> bool:
    """Return True when session cookies should carry the Secure attribute (HTTPS)."""
    env_flag = os.getenv("AGENTLENS_COOKIE_SECURE")
    if env_flag is not None:
        return env_flag.strip().lower() in ("1", "true", "yes", "on")
    env = (os.getenv("AGENTLENS_ENV") or "").strip().lower()
    return env in ("prod", "production")


def register_dashboard_user(
    username: str,
    password: str,
    role: DashboardRole = DashboardRole.VIEWER,
    tenant_id: str = "default",
    org_id: str = "default",
    display_name: str = "",
    *,
    is_demo: bool = False,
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
    _USER_STORE[username] = _UserRecord(
        user=user,
        password_hash=pwd_hash,
        salt=salt,
        is_demo=is_demo,
    )
    return user


def authenticate_user(username: str, password: str) -> DashboardUser | None:
    """Verify credentials and return DashboardUser if valid, otherwise None."""
    record = _USER_STORE.get(username)
    if not record:
        return None
    if record.is_demo and is_demo_users_disabled():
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
        "admin",
        "admin123",
        DashboardRole.ADMIN,
        tenant_id="default",
        display_name="System Admin",
        is_demo=True,
    )
    register_dashboard_user(
        "analyst",
        "analyst123",
        DashboardRole.ANALYST,
        tenant_id="default",
        display_name="Lead Analyst",
        is_demo=True,
    )
    register_dashboard_user(
        "viewer",
        "viewer123",
        DashboardRole.VIEWER,
        tenant_id="default",
        display_name="Read-Only Viewer",
        is_demo=True,
    )
    # Tenant-specific users for multi-tenant isolation testing
    register_dashboard_user(
        "alice_corp",
        "alice123",
        DashboardRole.ANALYST,
        tenant_id="tenant_alpha",
        display_name="Alice (Alpha)",
        is_demo=True,
    )
    register_dashboard_user(
        "bob_corp",
        "bob123",
        DashboardRole.VIEWER,
        tenant_id="tenant_beta",
        display_name="Bob (Beta)",
        is_demo=True,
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

            # Optional Enterprise OIDC / OAuth2 SSO Button (Tier 2)
            oidc_cfg = get_oidc_config()
            if oidc_cfg.enabled:
                ui.html(
                    f"""
                    <div style="margin-top:16px;text-align:center;">
                      <a href="/auth/oidc/login" style="display:block;width:100%;padding:9px 12px;
                        border:1px solid {BORDER};border-radius:6px;color:{TEXT};text-decoration:none;
                        font-size:12px;font-weight:600;background:#161b22;">
                        Sign in with {oidc_cfg.provider_name} (SSO)
                      </a>
                    </div>
                    """
                )

            # Quick helper for local testing (hidden when AGENTLENS_DISABLE_DEMO_USERS=1)
            if not is_demo_users_disabled():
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


# ── 5b. Enterprise OAuth2 / OIDC SSO Engine with PKCE (Tier 2) ────────────────


class OIDCAuthError(Exception):
    """Raised when OIDC discovery, state verification, or token exchange fails."""


@dataclass
class OIDCConfig:
    """Configuration for OAuth2 / OpenID Connect SSO authentication."""

    enabled: bool = False
    provider_name: str = "SSO"
    issuer: str = ""
    client_id: str = ""
    client_secret: str = ""
    redirect_uri: str = "http://localhost:8080/auth/oidc/callback"
    scopes: str = "openid email profile"
    authorization_endpoint: str = ""
    token_endpoint: str = ""
    userinfo_endpoint: str = ""
    jwks_uri: str = ""
    role_claim: str = "roles"
    tenant_claim: str = "tenant_id"
    admin_groups: tuple[str, ...] = ("admin", "agentlens-admin", "admins")
    analyst_groups: tuple[str, ...] = ("analyst", "agentlens-analyst", "analysts")
    default_role: DashboardRole = DashboardRole.VIEWER
    default_tenant: str = "default"


def _parse_group_list(raw: Any, fallback: tuple[str, ...]) -> tuple[str, ...]:
    if not raw:
        return fallback
    if isinstance(raw, (list, tuple, set)):
        items = [str(x).strip().lower() for x in raw if str(x).strip()]
        return tuple(items) if items else fallback
    items = [p.strip().lower() for p in str(raw).split(",") if p.strip()]
    return tuple(items) if items else fallback


def get_oidc_config() -> OIDCConfig:
    """Resolve OIDC configuration from AGENTLENS_OIDC_* env vars and config.yaml."""
    cfg_dict: dict[str, Any] = {}
    try:
        from config.config_loader import get as cfg_get

        raw = cfg_get("dashboard", "oidc")
        if isinstance(raw, dict):
            cfg_dict = raw
    except Exception:
        pass

    issuer = os.getenv("AGENTLENS_OIDC_ISSUER") or str(cfg_dict.get("issuer") or "")
    client_id = os.getenv("AGENTLENS_OIDC_CLIENT_ID") or str(cfg_dict.get("client_id") or "")
    client_secret = os.getenv("AGENTLENS_OIDC_CLIENT_SECRET") or str(
        cfg_dict.get("client_secret") or ""
    )
    redirect_uri = (
        os.getenv("AGENTLENS_OIDC_REDIRECT_URI")
        or str(cfg_dict.get("redirect_uri") or "")
        or "http://localhost:8080/auth/oidc/callback"
    )
    scopes = (
        os.getenv("AGENTLENS_OIDC_SCOPES")
        or str(cfg_dict.get("scopes") or "")
        or "openid email profile"
    )
    provider_name = (
        os.getenv("AGENTLENS_OIDC_PROVIDER_NAME")
        or str(cfg_dict.get("provider_name") or "")
        or "SSO"
    )
    auth_ep = os.getenv("AGENTLENS_OIDC_AUTHORIZATION_ENDPOINT") or str(
        cfg_dict.get("authorization_endpoint") or ""
    )
    token_ep = os.getenv("AGENTLENS_OIDC_TOKEN_ENDPOINT") or str(
        cfg_dict.get("token_endpoint") or ""
    )
    userinfo_ep = os.getenv("AGENTLENS_OIDC_USERINFO_ENDPOINT") or str(
        cfg_dict.get("userinfo_endpoint") or ""
    )
    jwks_uri = os.getenv("AGENTLENS_OIDC_JWKS_URI") or str(cfg_dict.get("jwks_uri") or "")
    role_claim = (
        os.getenv("AGENTLENS_OIDC_ROLE_CLAIM") or str(cfg_dict.get("role_claim") or "") or "roles"
    )
    tenant_claim = (
        os.getenv("AGENTLENS_OIDC_TENANT_CLAIM")
        or str(cfg_dict.get("tenant_claim") or "")
        or "tenant_id"
    )
    admin_groups = _parse_group_list(
        os.getenv("AGENTLENS_OIDC_ADMIN_GROUPS") or cfg_dict.get("admin_groups"),
        ("admin", "agentlens-admin", "admins"),
    )
    analyst_groups = _parse_group_list(
        os.getenv("AGENTLENS_OIDC_ANALYST_GROUPS") or cfg_dict.get("analyst_groups"),
        ("analyst", "agentlens-analyst", "analysts"),
    )
    default_role_raw = (
        os.getenv("AGENTLENS_OIDC_DEFAULT_ROLE")
        or str(cfg_dict.get("default_role") or "")
        or DashboardRole.VIEWER.value
    )
    try:
        default_role = DashboardRole(default_role_raw.lower())
    except ValueError:
        default_role = DashboardRole.VIEWER

    default_tenant = (
        os.getenv("AGENTLENS_OIDC_DEFAULT_TENANT")
        or str(cfg_dict.get("default_tenant") or "")
        or "default"
    )

    env_enabled = os.getenv("AGENTLENS_OIDC_ENABLED")
    if env_enabled is not None:
        enabled = env_enabled.strip().lower() in ("1", "true", "yes", "on")
    elif cfg_dict.get("enabled") is not None:
        enabled = bool(cfg_dict.get("enabled"))
    else:
        enabled = bool((issuer or auth_ep) and client_id)

    return OIDCConfig(
        enabled=enabled and bool(client_id) and bool(issuer or auth_ep),
        provider_name=provider_name,
        issuer=issuer,
        client_id=client_id,
        client_secret=client_secret,
        redirect_uri=redirect_uri,
        scopes=scopes,
        authorization_endpoint=auth_ep,
        token_endpoint=token_ep,
        userinfo_endpoint=userinfo_ep,
        jwks_uri=jwks_uri,
        role_claim=role_claim,
        tenant_claim=tenant_claim,
        admin_groups=admin_groups,
        analyst_groups=analyst_groups,
        default_role=default_role,
        default_tenant=default_tenant,
    )


def map_oidc_claims_to_user(claims: dict[str, Any], config: OIDCConfig) -> DashboardUser:
    """Map standard OIDC ID-token / userinfo claims to a DashboardUser with RBAC & tenant."""
    username = str(
        claims.get("preferred_username") or claims.get("email") or claims.get("sub") or "sso_user"
    )
    display_name = str(claims.get("name") or claims.get("preferred_username") or username)

    # Extract tenant / organization claim
    tenant_val = (
        claims.get(config.tenant_claim)
        or claims.get("tenant_id")
        or claims.get("org_id")
        or claims.get("hd")
        or config.default_tenant
    )
    tenant_id = str(tenant_val).strip() or config.default_tenant
    org_id = str(claims.get("org_id") or tenant_id)

    # Extract role from role_claim, groups, roles, or role
    raw_roles: list[str] = []
    for claim_key in (config.role_claim, "roles", "groups", "role"):
        val = claims.get(claim_key)
        if isinstance(val, list):
            raw_roles.extend(str(item).strip().lower() for item in val if str(item).strip())
        elif isinstance(val, str) and val.strip():
            raw_roles.extend(p.strip().lower() for p in val.split(",") if p.strip())

    role = config.default_role
    if any(r in config.admin_groups for r in raw_roles):
        role = DashboardRole.ADMIN
    elif any(r in config.analyst_groups for r in raw_roles):
        role = DashboardRole.ANALYST

    return DashboardUser(
        username=username,
        role=role,
        tenant_id=tenant_id,
        org_id=org_id,
        display_name=display_name,
    )


def verify_rs256_signature(
    signing_input: bytes,
    signature: bytes,
    n_b64: str,
    e_b64: str,
) -> bool:
    """
    Pure-Python RFC 8017 RSASSA-PKCS1-v1_5 SHA-256 (RS256) verification against JWK (n, e).
    Zero external cryptography dependencies required.
    """
    try:
        n_bytes = _b64decode_str(n_b64)
        e_bytes = _b64decode_str(e_b64)
        n = int.from_bytes(n_bytes, "big")
        e = int.from_bytes(e_bytes, "big")
        k = (n.bit_length() + 7) // 8
        if len(signature) != k or k < 11 + len(_PKCS1_SHA256_PREFIX) + 32:
            return False

        sig_int = int.from_bytes(signature, "big")
        if sig_int >= n:
            return False

        em = pow(sig_int, e, n).to_bytes(k, "big")
        digest = hashlib.sha256(signing_input).digest()
        t = _PKCS1_SHA256_PREFIX + digest
        ps_len = k - len(t) - 3
        if ps_len < 8:
            return False
        expected_em = b"\x00\x01" + (b"\xff" * ps_len) + b"\x00" + t
        return hmac.compare_digest(em, expected_em)
    except Exception:
        return False


def _sign_oidc_state_cookie(payload: dict[str, Any], secret_key: str | None = None) -> str:
    """Sign an OIDC state + PKCE verifier payload into a stateless multi-pod cookie token."""
    secret = secret_key or _get_dashboard_secret()
    pld_b64 = _b64encode_str(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    sig = hmac.new(secret.encode("utf-8"), pld_b64.encode("ascii"), hashlib.sha256).digest()
    return f"{pld_b64}.{_b64encode_str(sig)}"


def _verify_oidc_state_cookie(
    cookie_value: str | None,
    expected_state: str,
    secret_key: str | None = None,
) -> dict[str, Any] | None:
    """Verify HMAC signature, expiry, and state equality on a stateless OIDC state cookie."""
    if not cookie_value or "." not in cookie_value:
        return None
    parts = cookie_value.strip().split(".", 1)
    if len(parts) != 2:
        return None
    pld_b64, sig_b64 = parts
    secret = secret_key or _get_dashboard_secret()
    expected_sig = hmac.new(
        secret.encode("utf-8"), pld_b64.encode("ascii"), hashlib.sha256
    ).digest()
    try:
        actual_sig = _b64decode_str(sig_b64)
        if not hmac.compare_digest(actual_sig, expected_sig):
            return None
        record = json.loads(_b64decode_str(pld_b64).decode("utf-8"))
    except Exception:
        return None

    if not isinstance(record, dict):
        return None
    if str(record.get("state") or "") != expected_state:
        return None
    if float(record.get("expires_at", 0.0)) <= time.time():
        return None
    return record


class OIDCProvider:
    """
    Production OAuth2 / OIDC Authorization Code + PKCE (S256) client.
    Supports OIDC Discovery, stateless multi-pod signed CSRF state cookies,
    HS256 & RS256 JWKS cryptographic ID-token verification, and userinfo enrichment.
    """

    def __init__(self, config: OIDCConfig | None = None, state_ttl_seconds: float = 600.0) -> None:
        self.config = config or get_oidc_config()
        self.state_ttl_seconds = max(60.0, state_ttl_seconds)
        self._lock = threading.Lock()
        self._discovery_doc: dict[str, Any] | None = None
        self._jwks_keys: list[dict[str, Any]] | None = None
        self._pending_states: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _pkce_challenge(verifier: str) -> str:
        digest = hashlib.sha256(verifier.encode("ascii")).digest()
        return _b64encode_str(digest)

    def discover(self, *, http_client: Any | None = None) -> dict[str, Any]:
        """Resolve OIDC endpoints via explicit overrides or `.well-known/openid-configuration`."""
        with self._lock:
            if self._discovery_doc is not None:
                return dict(self._discovery_doc)

        doc: dict[str, Any] = {}
        if self.config.issuer and not (
            self.config.authorization_endpoint and self.config.token_endpoint
        ):
            well_known = f"{self.config.issuer.rstrip('/')}/.well-known/openid-configuration"
            try:
                if http_client is not None:
                    resp = http_client.get(well_known, timeout=5.0)
                else:
                    import httpx

                    resp = httpx.get(well_known, timeout=5.0)
                resp.raise_for_status()
                doc = dict(resp.json())
            except Exception as exc:
                raise OIDCAuthError(f"OIDC discovery failed at {well_known}: {exc}") from exc

        # Explicit overrides always take precedence
        if self.config.authorization_endpoint:
            doc["authorization_endpoint"] = self.config.authorization_endpoint
        if self.config.token_endpoint:
            doc["token_endpoint"] = self.config.token_endpoint
        if self.config.userinfo_endpoint:
            doc["userinfo_endpoint"] = self.config.userinfo_endpoint
        if self.config.jwks_uri:
            doc["jwks_uri"] = self.config.jwks_uri
        if self.config.issuer and "issuer" not in doc:
            doc["issuer"] = self.config.issuer

        with self._lock:
            self._discovery_doc = dict(doc)
        return doc

    def build_authorization_url(
        self,
        *,
        next_path: str = "/",
        http_client: Any | None = None,
    ) -> tuple[str, str]:
        """
        Build an OAuth2/OIDC Authorization URL with PKCE (S256), CSRF `state`, and `nonce`.
        Returns (authorization_url, state).
        """
        if not self.config.enabled:
            raise OIDCAuthError("OIDC SSO is not configured/enabled")

        doc = self.discover(http_client=http_client)
        auth_endpoint = str(doc.get("authorization_endpoint") or "")
        if not auth_endpoint:
            raise OIDCAuthError("OIDC authorization_endpoint is missing")

        state = secrets.token_urlsafe(24)
        nonce = secrets.token_urlsafe(24)
        code_verifier = secrets.token_urlsafe(48)
        code_challenge = self._pkce_challenge(code_verifier)
        now = time.time()

        with self._lock:
            # Prune expired states
            expired = [k for k, v in self._pending_states.items() if v["expires_at"] <= now]
            for k in expired:
                self._pending_states.pop(k, None)
            self._pending_states[state] = {
                "code_verifier": code_verifier,
                "nonce": nonce,
                "next_path": next_path if next_path.startswith("/") else "/",
                "expires_at": now + self.state_ttl_seconds,
            }

        params = {
            "response_type": "code",
            "client_id": self.config.client_id,
            "redirect_uri": self.config.redirect_uri,
            "scope": self.config.scopes,
            "state": state,
            "nonce": nonce,
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
        }
        sep = "&" if "?" in auth_endpoint else "?"
        return f"{auth_endpoint}{sep}{urlencode(params)}", state

    def get_state_cookie_value(self, state: str) -> str | None:
        """Return a signed stateless cookie representing `state` for multi-pod K8s callbacks."""
        with self._lock:
            rec = self._pending_states.get(state)
            if not rec:
                return None
            payload = {"state": state, **rec}
        return _sign_oidc_state_cookie(payload)

    def _consume_state(
        self,
        state: str,
        *,
        state_cookie: str | None = None,
    ) -> dict[str, Any]:
        """Single-use state consumption supporting both in-memory and stateless multi-pod cookies."""
        now = time.time()
        with self._lock:
            record = self._pending_states.pop(state, None)
        if not record and state_cookie:
            record = _verify_oidc_state_cookie(state_cookie, expected_state=state)
        if not record:
            raise OIDCAuthError("Invalid or already-used OIDC state parameter")
        if float(record["expires_at"]) <= now:
            raise OIDCAuthError("OIDC login state has expired; please sign in again")
        return record

    def _fetch_jwks(
        self,
        jwks_uri: str,
        *,
        http_client: Any | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch and cache public signing keys from the OIDC provider's JWKS URI."""
        with self._lock:
            if self._jwks_keys is not None:
                return list(self._jwks_keys)
        try:
            if http_client is not None:
                resp = http_client.get(jwks_uri, timeout=5.0)
            else:
                import httpx

                resp = httpx.get(jwks_uri, timeout=5.0)
            resp.raise_for_status()
            keys = list(resp.json().get("keys") or [])
        except Exception as exc:
            raise OIDCAuthError(f"Failed to fetch OIDC JWKS from {jwks_uri}: {exc}") from exc
        with self._lock:
            self._jwks_keys = keys
        return list(keys)

    def _validate_id_token(
        self,
        id_token: str,
        expected_nonce: str,
        *,
        jwks_uri: str = "",
        http_client: Any | None = None,
    ) -> dict[str, Any]:
        """Decode and cryptographically validate OIDC ID-token (rejects alg=none, verifies HS256 & RS256 JWKS)."""
        parts = id_token.split(".")
        if len(parts) != 3:
            raise OIDCAuthError("Malformed OIDC id_token (expected 3 JWT segments)")
        hdr_b64, pld_b64, sig_b64 = parts
        try:
            header = json.loads(_b64decode_str(hdr_b64).decode("utf-8"))
            claims = json.loads(_b64decode_str(pld_b64).decode("utf-8"))
        except Exception as exc:
            raise OIDCAuthError(f"Unable to decode OIDC id_token: {exc}") from exc

        alg = str(header.get("alg") or "").strip()
        if not alg or alg.lower() == "none":
            raise OIDCAuthError("Unsigned OIDC id_token ('alg: none') is rejected")

        signing_input = f"{hdr_b64}.{pld_b64}".encode()
        try:
            actual_sig = _b64decode_str(sig_b64)
        except Exception as exc:
            raise OIDCAuthError("Malformed id_token signature") from exc

        if alg == "HS256" and self.config.client_secret:
            expected_sig = hmac.new(
                self.config.client_secret.encode("utf-8"),
                signing_input,
                hashlib.sha256,
            ).digest()
            if not hmac.compare_digest(expected_sig, actual_sig):
                raise OIDCAuthError("OIDC id_token HS256 signature mismatch")
        elif alg == "RS256" and jwks_uri:
            keys = self._fetch_jwks(jwks_uri, http_client=http_client)
            kid = header.get("kid")
            candidates = [
                k
                for k in keys
                if k.get("kty") == "RSA" and (not kid or not k.get("kid") or k.get("kid") == kid)
            ]
            if not candidates or not any(
                verify_rs256_signature(
                    signing_input, actual_sig, str(k.get("n") or ""), str(k.get("e") or "")
                )
                for k in candidates
            ):
                raise OIDCAuthError("OIDC id_token RS256 JWKS signature verification failed")

        # Validate expiry
        exp = claims.get("exp")
        if exp is not None and time.time() > float(exp):
            raise OIDCAuthError("OIDC id_token has expired")

        # Validate audience
        aud = claims.get("aud")
        if aud is not None:
            aud_list = aud if isinstance(aud, list) else [aud]
            if self.config.client_id not in [str(a) for a in aud_list]:
                raise OIDCAuthError("OIDC id_token audience mismatch")

        # Validate issuer when configured
        if self.config.issuer and claims.get("iss"):
            if str(claims["iss"]).rstrip("/") != self.config.issuer.rstrip("/"):
                raise OIDCAuthError("OIDC id_token issuer mismatch")

        # Validate nonce when present
        if claims.get("nonce") is not None and str(claims["nonce"]) != expected_nonce:
            raise OIDCAuthError("OIDC id_token nonce mismatch")

        return claims

    def exchange_code_for_user(
        self,
        code: str,
        state: str,
        *,
        http_client: Any | None = None,
        state_cookie: str | None = None,
    ) -> tuple[DashboardUser, str]:
        """
        Validate state (memory or stateless multi-pod cookie), exchange authorization code +
        PKCE verifier for tokens, verify claims/signatures, and return (DashboardUser, next_path).
        """
        if not self.config.enabled:
            raise OIDCAuthError("OIDC SSO is not configured/enabled")

        state_record = self._consume_state(state, state_cookie=state_cookie)
        doc = self.discover(http_client=http_client)
        token_endpoint = str(doc.get("token_endpoint") or "")
        if not token_endpoint:
            raise OIDCAuthError("OIDC token_endpoint is missing")

        form_data = {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": self.config.redirect_uri,
            "client_id": self.config.client_id,
            "code_verifier": state_record["code_verifier"],
        }
        if self.config.client_secret:
            form_data["client_secret"] = self.config.client_secret

        try:
            if http_client is not None:
                token_resp = http_client.post(
                    token_endpoint,
                    data=form_data,
                    headers={"Accept": "application/json"},
                    timeout=10.0,
                )
            else:
                import httpx

                token_resp = httpx.post(
                    token_endpoint,
                    data=form_data,
                    headers={"Accept": "application/json"},
                    timeout=10.0,
                )
            token_resp.raise_for_status()
            token_data = dict(token_resp.json())
        except Exception as exc:
            raise OIDCAuthError(f"OIDC token exchange failed: {exc}") from exc

        claims: dict[str, Any] = {}
        id_token = token_data.get("id_token")
        if id_token:
            claims.update(
                self._validate_id_token(
                    str(id_token),
                    str(state_record["nonce"]),
                    jwks_uri=str(doc.get("jwks_uri") or ""),
                    http_client=http_client,
                )
            )

        access_token = token_data.get("access_token")
        userinfo_endpoint = str(doc.get("userinfo_endpoint") or "")
        if access_token and userinfo_endpoint and (not claims or "email" not in claims):
            try:
                if http_client is not None:
                    ui_resp = http_client.get(
                        userinfo_endpoint,
                        headers={"Authorization": f"Bearer {access_token}"},
                        timeout=5.0,
                    )
                else:
                    import httpx

                    ui_resp = httpx.get(
                        userinfo_endpoint,
                        headers={"Authorization": f"Bearer {access_token}"},
                        timeout=5.0,
                    )
                if ui_resp.status_code == 200:
                    ui_claims = dict(ui_resp.json())
                    # Preserve verified ID-token subject if already set
                    for k, v in ui_claims.items():
                        claims.setdefault(k, v)
            except Exception as exc:
                logger.warning("[OIDCProvider] userinfo fetch failed: %s", exc)

        if not claims:
            raise OIDCAuthError(
                "OIDC token response contained neither id_token nor userinfo claims"
            )

        user = map_oidc_claims_to_user(claims, self.config)
        return user, str(state_record.get("next_path") or "/")


_oidc_provider: OIDCProvider | None = None
_oidc_lock = threading.Lock()


def get_oidc_provider() -> OIDCProvider:
    """Return or initialize the global OIDCProvider singleton."""
    global _oidc_provider
    with _oidc_lock:
        if _oidc_provider is None:
            _oidc_provider = OIDCProvider(get_oidc_config())
        return _oidc_provider


def set_oidc_provider(provider: OIDCProvider | None) -> None:
    """Override the global OIDCProvider (useful for testing)."""
    global _oidc_provider
    with _oidc_lock:
        _oidc_provider = provider


def reset_oidc_provider() -> None:
    """Reset the global OIDCProvider so environment changes take effect."""
    set_oidc_provider(None)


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
        secure=is_cookie_secure(),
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


# ── 7. OAuth2 / OIDC SSO FastAPI Endpoints (Tier 2) ──────────────────────────


@auth_router.get("/oidc/config")
def api_oidc_config() -> dict[str, Any]:
    """Return public OIDC SSO configuration (never exposes client_secret)."""
    cfg = get_oidc_config()
    return {
        "enabled": cfg.enabled,
        "provider_name": cfg.provider_name,
        "issuer": cfg.issuer,
        "login_url": "/auth/oidc/login" if cfg.enabled else None,
    }


@auth_router.get("/oidc/login")
def api_oidc_login(
    response: Response,
    next: str = "/",
    mode: str = "redirect",
) -> Any:
    """Initiate OAuth2 / OIDC Authorization Code + PKCE login flow (sets stateless multi-pod state cookie)."""
    provider = get_oidc_provider()
    if not provider.config.enabled:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="OIDC SSO is not enabled on this AgentLens instance",
        )
    try:
        auth_url, state = provider.build_authorization_url(next_path=next)
    except OIDCAuthError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    state_cookie_val = provider.get_state_cookie_value(state)
    if mode == "json":
        if state_cookie_val:
            response.set_cookie(
                key=OIDC_STATE_COOKIE_NAME,
                value=state_cookie_val,
                httponly=True,
                samesite="lax",
                secure=is_cookie_secure(),
                max_age=int(provider.state_ttl_seconds),
            )
        return {"authorization_url": auth_url, "state": state}

    redirect = RedirectResponse(url=auth_url, status_code=status.HTTP_302_FOUND)
    if state_cookie_val:
        redirect.set_cookie(
            key=OIDC_STATE_COOKIE_NAME,
            value=state_cookie_val,
            httponly=True,
            samesite="lax",
            secure=is_cookie_secure(),
            max_age=int(provider.state_ttl_seconds),
        )
    return redirect


@auth_router.get("/oidc/callback")
def api_oidc_callback(
    response: Response,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
    error_description: str | None = None,
    mode: str = "redirect",
    agentlens_oidc_state: str | None = Cookie(default=None),
) -> Any:
    """Complete OAuth2 / OIDC login, exchange authorization code, and issue session cookie."""
    if error:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"OIDC provider returned error '{error}': {error_description or ''}".strip(),
        )
    if not code or not state:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing required 'code' or 'state' query parameter",
        )

    provider = get_oidc_provider()
    try:
        user, next_path = provider.exchange_code_for_user(
            code=code,
            state=state,
            state_cookie=agentlens_oidc_state,
        )
    except OIDCAuthError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
        ) from exc

    token = create_session_token(user)
    set_current_user(user)

    if mode == "json":
        response.delete_cookie(key=OIDC_STATE_COOKIE_NAME)
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=token,
            httponly=True,
            samesite="lax",
            secure=is_cookie_secure(),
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

    redirect = RedirectResponse(url=next_path, status_code=status.HTTP_302_FOUND)
    redirect.delete_cookie(key=OIDC_STATE_COOKIE_NAME)
    redirect.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        secure=is_cookie_secure(),
        max_age=86400,
    )
    return redirect
