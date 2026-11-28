"""
api/auth.py — Scoped API Authentication & JWT Bearer Token Engine
==================================================================
Day 72: Enterprise token verification, permission scoping, and tenant extraction.

Features:
    - Zero-dependency HMAC-SHA256 (HS256) JWT creation and validation.
    - SecurityPrincipal with granular scopes (traces:write, runs:read, etc.).
    - Dual header authentication:
        - `Authorization: Bearer <jwt_token>`
        - `X-API-Key: <key>` (and legacy `X-AgentLens-Key`)
    - Configurable JWT secret via `AGENTLENS_JWT_SECRET` or config.yaml.
    - Configurable auth enforcement via `AGENTLENS_AUTH_ENABLED`.
    - FastAPI dependency injection for scope checks and tenant resolution.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from fastapi import Depends, Header, HTTPException, status

DEFAULT_JWT_SECRET = "agentlens-insecure-default-jwt-secret-key-change-in-production-72"


# ─────────────────────────────────────────────────────────────────────────────
# 1. Scopes & Principals
# ─────────────────────────────────────────────────────────────────────────────


class ApiScope(StrEnum):
    """Standardized permission scopes for AgentLens API."""

    ALL = "*"
    WILDCARD = "*"
    ADMIN = "admin"
    TRACES_WRITE = "traces:write"
    RUNS_READ = "runs:read"
    RUNS_WRITE = "runs:write"
    ANALYSIS_READ = "analysis:read"
    ANALYSIS_WRITE = "analysis:write"
    ANALYSIS_ADMIN = "analysis:admin"
    METRICS_READ = "metrics:read"


@dataclass
class SecurityPrincipal:
    """Represents an authenticated user, machine agent, or API key holder."""

    user_id: str
    tenant_id: str = "default"
    org_id: str = "default"
    scopes: list[str] = field(default_factory=list)
    auth_method: str = "jwt"  # "jwt" | "api_key" | "none"

    def has_scope(self, required_scope: str) -> bool:
        """Return True if the principal holds the required scope or admin wildcard."""
        if ApiScope.ALL in self.scopes or ApiScope.ADMIN in self.scopes:
            return True
        return required_scope in self.scopes


# ─────────────────────────────────────────────────────────────────────────────
# 2. Exceptions
# ─────────────────────────────────────────────────────────────────────────────


class AuthenticationError(Exception):
    """Base exception for authentication failures."""


class TokenExpiredError(AuthenticationError):
    """Raised when JWT token exp claim has elapsed."""


class InvalidTokenError(AuthenticationError):
    """Raised when token signature, format, or claims are invalid."""


# ─────────────────────────────────────────────────────────────────────────────
# 3. In-Memory API Key Registry
# ─────────────────────────────────────────────────────────────────────────────

# In-memory mapping of api_key -> principal attributes
_API_KEY_REGISTRY: dict[str, dict[str, Any]] = {}


def register_api_key(
    api_key: str | None = None,
    user_id: str = "service_account",
    tenant_id: str = "default",
    org_id: str = "default",
    scopes: list[str] | None = None,
    key: str | None = None,
) -> None:
    """Register an API key with specific tenant and scopes for programmatic access."""
    effective_key = key or api_key
    if not effective_key:
        raise ValueError("Must provide api_key or key")
    _API_KEY_REGISTRY[effective_key] = {
        "user_id": user_id,
        "tenant_id": tenant_id,
        "org_id": org_id,
        "scopes": scopes or [ApiScope.RUNS_READ],
    }


def clear_api_keys() -> None:
    """Clear registered API keys (used for test teardown)."""
    _API_KEY_REGISTRY.clear()


# ─────────────────────────────────────────────────────────────────────────────
# 4. JWT HS256 Standard Library Implementation
# ─────────────────────────────────────────────────────────────────────────────


def _get_jwt_secret() -> str:
    """Resolve JWT signing secret from env var or config."""
    env_secret = os.getenv("AGENTLENS_JWT_SECRET")
    if env_secret:
        return env_secret
    try:
        from config.config_loader import get as cfg_get

        cfg_secret = cfg_get("api", "jwt_secret")
        if cfg_secret:
            return str(cfg_secret)
    except Exception:
        pass
    return DEFAULT_JWT_SECRET


def _b64encode_str(data: bytes) -> str:
    """Base64url encode without trailing '=' padding."""
    return base64.urlsafe_b64encode(data).decode("utf-8").rstrip("=")


def _b64decode_str(data: str) -> bytes:
    """Base64url decode restoring any omitted '=' padding."""
    rem = len(data) % 4
    if rem > 0:
        data += "=" * (4 - rem)
    return base64.urlsafe_b64decode(data.encode("utf-8"))


def create_access_token(
    user_id: str,
    tenant_id: str = "default",
    org_id: str = "default",
    scopes: list[str] | None = None,
    expires_delta_seconds: float = 3600.0,
    expires_in: float | None = None,
    secret_key: str | None = None,
    custom_claims: dict[str, Any] | None = None,
) -> str:
    """
    Generate an RFC 7519 HS256 JWT token with tenant and scope claims.
    """
    if expires_in is not None:
        expires_delta_seconds = float(expires_in)
    secret = secret_key or _get_jwt_secret()
    now = time.time()
    exp = now + expires_delta_seconds

    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": user_id,
        "user_id": user_id,
        "tenant_id": tenant_id,
        "org_id": org_id,
        "scopes": scopes or [ApiScope.RUNS_READ],
        "iat": int(now),
        "exp": int(exp),
    }
    if custom_claims:
        payload.update(custom_claims)

    encoded_header = _b64encode_str(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    encoded_payload = _b64encode_str(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{encoded_header}.{encoded_payload}".encode()

    signature = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    encoded_sig = _b64encode_str(signature)

    return f"{encoded_header}.{encoded_payload}.{encoded_sig}"


def decode_access_token(token: str, secret_key: str | None = None) -> SecurityPrincipal:
    """
    Decode and cryptographically verify an HS256 JWT token.
    Raises TokenExpiredError or InvalidTokenError on failure.
    """
    secret = secret_key or _get_jwt_secret()
    parts = token.split(".")
    if len(parts) != 3:
        raise InvalidTokenError("JWT token must consist of exactly 3 dot-separated segments")

    encoded_header, encoded_payload, encoded_sig = parts

    # 1. Verify Signature
    signing_input = f"{encoded_header}.{encoded_payload}".encode()
    expected_sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    try:
        actual_sig = _b64decode_str(encoded_sig)
    except Exception as exc:
        raise InvalidTokenError("Malformed base64url signature in token") from exc

    if not hmac.compare_digest(expected_sig, actual_sig):
        raise InvalidTokenError("Cryptographic signature mismatch")

    # 2. Decode Payload
    try:
        payload_bytes = _b64decode_str(encoded_payload)
        payload = json.loads(payload_bytes.decode("utf-8"))
    except Exception as exc:
        raise InvalidTokenError("Malformed token JSON payload") from exc

    # 3. Check Expiry
    exp = payload.get("exp")
    if exp is not None:
        if time.time() > float(exp):
            raise TokenExpiredError(f"Token has expired at {exp}")

    # 4. Construct SecurityPrincipal
    user_id = str(payload.get("user_id") or payload.get("sub") or "anonymous")
    tenant_id = str(payload.get("tenant_id") or "default")
    org_id = str(payload.get("org_id") or "default")
    raw_scopes = payload.get("scopes", [])
    scopes = [str(s) for s in raw_scopes] if isinstance(raw_scopes, list) else [str(raw_scopes)]

    return SecurityPrincipal(
        user_id=user_id,
        tenant_id=tenant_id,
        org_id=org_id,
        scopes=scopes,
        auth_method="jwt",
    )


# ─────────────────────────────────────────────────────────────────────────────
# 5. Auth Enforcement & FastAPI Dependencies
# ─────────────────────────────────────────────────────────────────────────────


def is_auth_enabled() -> bool:
    """
    Determine if strict authentication is required.
    Defaults to False for frictionless local development and unit tests.
    Enable via AGENTLENS_AUTH_ENABLED=1 or config.yaml.
    """
    env_flag = os.getenv("AGENTLENS_AUTH_ENABLED")
    if env_flag is not None:
        return env_flag.strip().lower() in ("1", "true", "yes", "on")

    try:
        from config.config_loader import get as cfg_get

        val = cfg_get("api", "auth_enabled")
        if val is not None:
            if isinstance(val, bool):
                return val
            return str(val).strip().lower() in ("1", "true", "yes", "on")
    except Exception:
        pass

    return False


# ── Development Mode Fallback Principal ───────────────────────────────────────
DEFAULT_DEV_PRINCIPAL = SecurityPrincipal(
    user_id="anonymous",
    tenant_id="default",
    org_id="default",
    scopes=[ApiScope.ALL],
    auth_method="none",
)


def get_current_principal(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
    x_agentlens_key: str | None = Header(default=None),
) -> SecurityPrincipal:
    """
    FastAPI Dependency: authenticate request via JWT Bearer or API Key.
    Returns SecurityPrincipal. Raises HTTP 401 if credentials are invalid or missing (when auth enabled).
    """
    auth_enabled = is_auth_enabled()

    # 1. Check Bearer Token
    if authorization:
        parts = authorization.strip().split()
        if len(parts) == 2 and parts[0].lower() == "bearer":
            token = parts[1]
            try:
                return decode_access_token(token)
            except TokenExpiredError as exc:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail=f"Token expired: {exc}",
                    headers={"WWW-Authenticate": "Bearer error='invalid_token'"},
                ) from exc
            except InvalidTokenError as exc:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail=f"Invalid authentication token: {exc}",
                    headers={"WWW-Authenticate": "Bearer error='invalid_token'"},
                ) from exc
            except Exception as exc:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail=f"Authentication failure: {exc}",
                ) from exc
        elif auth_enabled:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Malformed Authorization header: must follow 'Bearer <token>' format",
                headers={"WWW-Authenticate": "Bearer"},
            )

    # 2. Check X-API-Key or legacy X-AgentLens-Key
    effective_api_key = x_api_key or x_agentlens_key
    if effective_api_key:
        # Check custom registry
        if effective_api_key in _API_KEY_REGISTRY:
            meta = _API_KEY_REGISTRY[effective_api_key]
            return SecurityPrincipal(
                user_id=meta["user_id"],
                tenant_id=meta["tenant_id"],
                org_id=meta["org_id"],
                scopes=meta["scopes"],
                auth_method="api_key",
            )

        # Check configured config.yaml api.api_key
        try:
            from config.config_loader import get as cfg_get

            configured_key = cfg_get("api", "api_key")
            if configured_key and effective_api_key == configured_key:
                return SecurityPrincipal(
                    user_id="api_key_admin",
                    tenant_id="default",
                    org_id="default",
                    scopes=[ApiScope.ALL],
                    auth_method="api_key",
                )
        except Exception:
            pass

        # If key was explicitly provided but matched nothing
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key provided",
        )

    # 3. No credentials provided
    if auth_enabled:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication credentials required (Bearer token or X-API-Key)",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # 4. Development mode fallback
    return DEFAULT_DEV_PRINCIPAL


def require_scope(required_scope: str) -> Callable[[SecurityPrincipal], SecurityPrincipal]:
    """
    FastAPI dependency factory enforcing a specific permission scope.
    Raises HTTP 403 Forbidden if principal lacks permission.
    """
    from fastapi import Depends

    def _scope_verifier(
        principal: SecurityPrincipal = Depends(get_current_principal),
    ) -> SecurityPrincipal:
        if not principal.has_scope(required_scope):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Forbidden: Insufficient permissions (requires '{required_scope}')",
            )
        return principal

    return _scope_verifier


def get_current_tenant(
    principal: SecurityPrincipal = Depends(get_current_principal),
) -> str:
    """FastAPI Dependency: resolve the tenant_id of the current request."""
    return principal.tenant_id
