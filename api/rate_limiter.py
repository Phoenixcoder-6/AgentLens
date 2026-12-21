"""
api/rate_limiter.py — Pluggable Distributed API Rate Limiter (Tier 2)
======================================================================
Supports three backends behind a uniform interface:
  1. InMemoryRateLimiter  — zero-dependency thread-safe fixed-window limiter (default)
  2. SQLRateLimiter       — shared across processes/workers via SQLite or PostgreSQL
  3. RedisRateLimiter     — shared across Kubernetes pods via Redis INCR + EXPIRE

Configuration (env vars or config.yaml `api.rate_limit`):
  - AGENTLENS_RATE_LIMIT_ENABLED=1|0          (default: 0)
  - AGENTLENS_RATE_LIMIT_BACKEND=memory|sql|redis
  - AGENTLENS_RATE_LIMIT_REQUESTS=120         (requests per window)
  - AGENTLENS_RATE_LIMIT_WINDOW_SECONDS=60    (window duration in seconds)
  - AGENTLENS_REDIS_URL=redis://...           (auto-selects Redis when backend unset)
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from fastapi import Depends, HTTPException, Request, Response, status

from api.auth import SecurityPrincipal, get_current_principal

logger = logging.getLogger(__name__)

DEFAULT_RATE_LIMIT_REQUESTS = 120
DEFAULT_RATE_LIMIT_WINDOW_SECONDS = 60


@dataclass(frozen=True)
class RateLimitDecision:
    """Outcome of evaluating a single rate-limit check."""

    allowed: bool
    limit: int
    remaining: int
    reset_at: float
    retry_after: float

    def to_headers(self) -> dict[str, str]:
        headers = {
            "X-RateLimit-Limit": str(self.limit),
            "X-RateLimit-Remaining": str(max(0, self.remaining)),
            "X-RateLimit-Reset": str(int(math.ceil(self.reset_at))),
        }
        if not self.allowed:
            headers["Retry-After"] = str(max(1, int(math.ceil(self.retry_after))))
        return headers


class BaseRateLimiter(ABC):
    """Abstract interface for fixed-window / sliding-window API rate limiters."""

    @abstractmethod
    def check(
        self,
        key: str,
        limit: int,
        window_seconds: int,
        *,
        now_ts: float | None = None,
    ) -> RateLimitDecision:
        """Consume 1 unit for `key` and return the RateLimitDecision."""

    @abstractmethod
    def clear(self) -> None:
        """Clear all rate-limit counters (primarily for test resets)."""


class InMemoryRateLimiter(BaseRateLimiter):
    """Thread-safe in-process fixed-window rate limiter."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets: dict[str, tuple[int, float]] = {}

    def check(
        self,
        key: str,
        limit: int,
        window_seconds: int,
        *,
        now_ts: float | None = None,
    ) -> RateLimitDecision:
        now = time.time() if now_ts is None else now_ts
        with self._lock:
            existing = self._buckets.get(key)
            if existing is None or existing[1] <= now:
                reset_at = now + float(window_seconds)
                count = 1
                self._buckets[key] = (count, reset_at)
            else:
                count = existing[0] + 1
                reset_at = existing[1]
                self._buckets[key] = (count, reset_at)

            # Opportunistic cleanup when table grows large
            if len(self._buckets) > 5000:
                expired = [k for k, (_, r) in self._buckets.items() if r <= now]
                for k in expired:
                    self._buckets.pop(k, None)

        allowed = count <= limit
        remaining = max(0, limit - count)
        retry_after = max(0.0, reset_at - now) if not allowed else 0.0
        return RateLimitDecision(
            allowed=allowed,
            limit=limit,
            remaining=remaining,
            reset_at=reset_at,
            retry_after=retry_after,
        )

    def clear(self) -> None:
        with self._lock:
            self._buckets.clear()


class SQLRateLimiter(BaseRateLimiter):
    """
    Shared SQL-backed rate limiter persisting counters in `rate_limit_buckets`.
    Works transparently across both SQLite (WAL) and PostgreSQL storage adapters.
    """

    def __init__(self, db: Any | None = None) -> None:
        self._db = db

    def _resolve_db(self) -> Any:
        if self._db is not None:
            return self._db
        import dashboard.state as _state

        return _state.get_db()

    def check(
        self,
        key: str,
        limit: int,
        window_seconds: int,
        *,
        now_ts: float | None = None,
    ) -> RateLimitDecision:
        now = time.time() if now_ts is None else now_ts
        db = self._resolve_db()
        count, reset_at = db.increment_rate_limit_bucket(
            key,
            window_seconds=window_seconds,
            now_ts=now,
        )
        allowed = count <= limit
        remaining = max(0, limit - count)
        retry_after = max(0.0, reset_at - now) if not allowed else 0.0
        return RateLimitDecision(
            allowed=allowed,
            limit=limit,
            remaining=remaining,
            reset_at=reset_at,
            retry_after=retry_after,
        )

    def clear(self) -> None:
        try:
            db = self._resolve_db()
            if hasattr(db, "clear_rate_limit_buckets"):
                db.clear_rate_limit_buckets()
        except Exception:
            pass


class RedisRateLimiter(BaseRateLimiter):
    """
    Distributed Redis rate limiter using atomic INCR + EXPIRE.
    Falls back cleanly to an in-memory limiter if Redis is transiently unreachable.
    """

    def __init__(
        self,
        redis_url: str | None = None,
        *,
        client: Any | None = None,
        key_prefix: str = "agentlens:rl:",
    ) -> None:
        self.redis_url = redis_url or os.getenv("AGENTLENS_REDIS_URL") or "redis://localhost:6379/0"
        self.key_prefix = key_prefix
        self._client = client
        self._fallback = InMemoryRateLimiter()

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        import redis  # type: ignore[import-untyped]

        self._client = redis.from_url(self.redis_url, decode_responses=True)
        return self._client

    def check(
        self,
        key: str,
        limit: int,
        window_seconds: int,
        *,
        now_ts: float | None = None,
    ) -> RateLimitDecision:
        now = time.time() if now_ts is None else now_ts
        full_key = f"{self.key_prefix}{key}"
        try:
            client = self._get_client()
            count = int(client.incr(full_key))
            if count == 1:
                client.expire(full_key, int(window_seconds))
                ttl = float(window_seconds)
            else:
                raw_ttl = client.ttl(full_key)
                ttl = (
                    float(raw_ttl)
                    if raw_ttl is not None and float(raw_ttl) > 0
                    else float(window_seconds)
                )
            reset_at = now + ttl
            allowed = count <= limit
            remaining = max(0, limit - count)
            retry_after = max(0.0, ttl) if not allowed else 0.0
            return RateLimitDecision(
                allowed=allowed,
                limit=limit,
                remaining=remaining,
                reset_at=reset_at,
                retry_after=retry_after,
            )
        except Exception as exc:
            logger.warning(
                "[RedisRateLimiter] Redis unavailable (%s) — falling back to in-memory limiter",
                exc,
            )
            return self._fallback.check(key, limit, window_seconds, now_ts=now)

    def clear(self) -> None:
        self._fallback.clear()
        try:
            client = self._get_client()
            keys = list(client.keys(f"{self.key_prefix}*"))
            if keys:
                client.delete(*keys)
        except Exception:
            pass


# ─────────────────────────────────────────────────────────────────────────────
# Configuration & Singleton Management
# ─────────────────────────────────────────────────────────────────────────────

_rate_limiter: BaseRateLimiter | None = None
_rate_limiter_lock = threading.Lock()


def is_rate_limit_enabled() -> bool:
    """Return True if API rate limiting is enabled (default: False for local/test speed)."""
    env_flag = os.getenv("AGENTLENS_RATE_LIMIT_ENABLED")
    if env_flag is not None:
        return env_flag.strip().lower() in ("1", "true", "yes", "on")
    try:
        from config.config_loader import get as cfg_get

        rl_cfg = cfg_get("api", "rate_limit")
        if isinstance(rl_cfg, dict) and rl_cfg.get("enabled") is not None:
            return bool(rl_cfg["enabled"])
    except Exception:
        pass
    return False


def get_rate_limit_policy() -> tuple[int, int]:
    """Return (requests_per_window, window_seconds) from env vars or config.yaml."""
    limit = DEFAULT_RATE_LIMIT_REQUESTS
    window = DEFAULT_RATE_LIMIT_WINDOW_SECONDS

    try:
        from config.config_loader import get as cfg_get

        rl_cfg = cfg_get("api", "rate_limit")
        if isinstance(rl_cfg, dict):
            if rl_cfg.get("requests_per_window") is not None:
                limit = int(rl_cfg["requests_per_window"])
            if rl_cfg.get("window_seconds") is not None:
                window = int(rl_cfg["window_seconds"])
    except Exception:
        pass

    env_limit = os.getenv("AGENTLENS_RATE_LIMIT_REQUESTS")
    if env_limit:
        limit = int(env_limit)
    env_window = os.getenv("AGENTLENS_RATE_LIMIT_WINDOW_SECONDS")
    if env_window:
        window = int(env_window)

    return max(1, limit), max(1, window)


def get_rate_limiter() -> BaseRateLimiter:
    """Resolve or initialize the global rate limiter backend."""
    global _rate_limiter
    with _rate_limiter_lock:
        if _rate_limiter is not None:
            return _rate_limiter

        backend = (os.getenv("AGENTLENS_RATE_LIMIT_BACKEND") or "").strip().lower()
        if not backend:
            try:
                from config.config_loader import get as cfg_get

                rl_cfg = cfg_get("api", "rate_limit")
                if isinstance(rl_cfg, dict) and rl_cfg.get("backend"):
                    backend = str(rl_cfg["backend"]).strip().lower()
            except Exception:
                pass
        if not backend and os.getenv("AGENTLENS_REDIS_URL"):
            backend = "redis"

        if backend == "redis":
            _rate_limiter = RedisRateLimiter()
        elif backend == "sql":
            _rate_limiter = SQLRateLimiter()
        else:
            _rate_limiter = InMemoryRateLimiter()
        return _rate_limiter


def set_rate_limiter(limiter: BaseRateLimiter | None) -> None:
    """Override the active rate limiter instance (useful for testing or custom stores)."""
    global _rate_limiter
    with _rate_limiter_lock:
        _rate_limiter = limiter


def reset_rate_limiter() -> None:
    """Reset the singleton rate limiter so backend env changes take effect."""
    global _rate_limiter
    with _rate_limiter_lock:
        if _rate_limiter is not None:
            _rate_limiter.clear()
        _rate_limiter = None


def enforce_rate_limit(
    request: Request,
    response: Response,
    principal: SecurityPrincipal = Depends(get_current_principal),
) -> None:
    """
    FastAPI dependency enforcing per-tenant / per-principal API rate limits.
    Attaches standard X-RateLimit-* headers and returns HTTP 429 when exceeded.
    """
    if not is_rate_limit_enabled():
        return

    limit, window_seconds = get_rate_limit_policy()
    client_host = request.client.host if request.client else "unknown"
    bucket_key = f"{principal.tenant_id}:{principal.user_id}:{client_host}"
    decision = get_rate_limiter().check(bucket_key, limit=limit, window_seconds=window_seconds)

    for hdr, val in decision.to_headers().items():
        response.headers[hdr] = val

    if not decision.allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=(
                f"Rate limit exceeded for tenant '{principal.tenant_id}': "
                f"max {decision.limit} requests per {window_seconds}s."
            ),
            headers=decision.to_headers(),
        )
