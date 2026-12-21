"""
analyzers/worker.py — Background Analysis Job Worker & Queue Manager
=====================================================================
AgentLens v2.1 (Day 69) & Tier 2 Durable Job Store:
Asynchronous analysis worker pool with pluggable persistence (`memory`, `sql`, `redis`)
and strict multi-tenant job scoping.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import socket
import threading
import time
import urllib.parse
import urllib.request
import uuid
from abc import ABC, abstractmethod
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any

from pydantic import BaseModel

import dashboard.state as _state

logger = logging.getLogger(__name__)

_BLOCKED_METADATA_HOSTS = frozenset(
    {
        "metadata.google.internal",
        "metadata.goog",
        "metadata",
        "169.254.169.254",
        "fd00:ec2::254",
    }
)


class WebhookSecurityError(ValueError):
    """Raised when a webhook URL violates SSRF / scheme / IP security policies."""


def _webhook_allow_private_default() -> bool:
    """Allow loopback/private webhooks only outside production unless explicitly toggled."""
    env_flag = os.getenv("AGENTLENS_WEBHOOK_ALLOW_PRIVATE")
    if env_flag is not None:
        return env_flag.strip().lower() in ("1", "true", "yes", "on")
    env = (os.getenv("AGENTLENS_ENV") or "").strip().lower()
    return env not in ("prod", "production")


def validate_webhook_url(url: str, *, allow_private: bool | None = None) -> str:
    """
    Validate a webhook callback URL against SSRF attacks (Tier 4):
      - Strictly requires `http` or `https` scheme with a non-empty hostname.
      - Always blocks cloud metadata endpoints (`169.254.0.0/16`, `metadata.google.internal`, etc.).
      - Blocks loopback, RFC-1918 private, link-local, multicast, and reserved IPs when
        `allow_private` is False (default in `AGENTLENS_ENV=production`).
    """
    if not url or not isinstance(url, str):
        raise WebhookSecurityError("Webhook URL must be a non-empty string")

    parsed = urllib.parse.urlparse(url.strip())
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise WebhookSecurityError(
            f"Unsupported webhook URL scheme '{scheme}'; only http and https are allowed"
        )

    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise WebhookSecurityError("Webhook URL is missing a hostname")

    if host in _BLOCKED_METADATA_HOSTS:
        raise WebhookSecurityError(f"Webhook target '{host}' is blocked (cloud metadata endpoint)")

    permit_private = (
        _webhook_allow_private_default() if allow_private is None else bool(allow_private)
    )

    # Check literal IP first, then DNS resolution
    candidate_ips: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = []
    try:
        candidate_ips.append(ipaddress.ip_address(host))
    except ValueError:
        try:
            infos = socket.getaddrinfo(host, parsed.port or (443 if scheme == "https" else 80))
            for info in infos:
                sockaddr = info[4]
                if sockaddr:
                    candidate_ips.append(ipaddress.ip_address(sockaddr[0]))
        except OSError:
            # Unresolvable external hostnames will fail at connect time unless private-only check
            candidate_ips = []

    for ip in candidate_ips:
        if ip.is_link_local or ip.is_multicast or ip.is_unspecified:
            raise WebhookSecurityError(
                f"Webhook target resolves to blocked link-local/reserved address ({ip})"
            )
        if not permit_private and (ip.is_private or ip.is_loopback or ip.is_reserved):
            raise WebhookSecurityError(
                f"Webhook target resolves to private/loopback address ({ip}), blocked in production"
            )

    return url.strip()


class JobStatus(StrEnum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class AnalysisJob(BaseModel):
    job_id: str
    run_id: str
    tenant_id: str = "default"
    status: JobStatus = JobStatus.QUEUED
    created_at: str
    started_at: str | None = None
    completed_at: str | None = None
    execution_time_ms: float | None = None
    priority_level: str | None = None
    primary_cause: str | None = None
    primary_agent: str | None = None
    grounded: bool | None = None
    verdict_reason: str | None = None
    blast_radius: dict[str, Any] | None = None
    remediation_patch: dict[str, Any] | None = None
    error: str | None = None
    webhook_url: str | None = None
    webhook_status: str | None = None
    poll_url: str | None = None


# ─────────────────────────────────────────────────────────────────────────────
# Pluggable Job Persistence Backends (Tier 2)
# ─────────────────────────────────────────────────────────────────────────────


class BaseJobStore(ABC):
    """Abstract persistence store for asynchronous AnalysisJob records."""

    @abstractmethod
    def save(self, job: AnalysisJob) -> None:
        """Persist or update a job record."""

    @abstractmethod
    def get(self, job_id: str, tenant_id: str | None = None) -> AnalysisJob | None:
        """Fetch a job record by job_id, optionally scoped by tenant_id."""

    @abstractmethod
    def list(
        self,
        run_id: str | None = None,
        tenant_id: str | None = None,
        limit: int = 50,
    ) -> list[AnalysisJob]:
        """List stored jobs, newest first."""

    @abstractmethod
    def prune_expired(self, cutoff_iso: str) -> int:
        """Remove completed/failed jobs older than cutoff_iso."""

    @abstractmethod
    def clear(self) -> None:
        """Delete all stored jobs (used for test resets)."""


class InMemoryJobStore(BaseJobStore):
    """Process-local in-memory job store."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._jobs: dict[str, AnalysisJob] = {}

    def save(self, job: AnalysisJob) -> None:
        with self._lock:
            self._jobs[job.job_id] = job.model_copy(deep=True)

    def get(self, job_id: str, tenant_id: str | None = None) -> AnalysisJob | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if tenant_id is not None and job.tenant_id != tenant_id:
                return None
            return job

    def list(
        self,
        run_id: str | None = None,
        tenant_id: str | None = None,
        limit: int = 50,
    ) -> list[AnalysisJob]:
        with self._lock:
            jobs = list(self._jobs.values())
            if run_id is not None:
                jobs = [j for j in jobs if j.run_id == run_id]
            if tenant_id is not None:
                jobs = [j for j in jobs if j.tenant_id == tenant_id]
            jobs.sort(key=lambda j: j.created_at, reverse=True)
            return jobs[:limit]

    def prune_expired(self, cutoff_iso: str) -> int:
        removed = 0
        with self._lock:
            for jid, job in list(self._jobs.items()):
                if (
                    job.status in (JobStatus.COMPLETED, JobStatus.FAILED)
                    and job.completed_at
                    and job.completed_at < cutoff_iso
                ):
                    del self._jobs[jid]
                    removed += 1
        return removed

    def clear(self) -> None:
        with self._lock:
            self._jobs.clear()


class SQLJobStore(BaseJobStore):
    """
    Durable SQL job store backed by `analysis_jobs` in SQLite or PostgreSQL.
    Allows jobs to survive server restarts and be polled across workers sharing a DB.
    """

    def __init__(self, db: Any | None = None) -> None:
        self._db = db

    def _resolve_db(self) -> Any | None:
        if self._db is not None:
            return self._db
        try:
            return _state.get_db()
        except Exception:
            return None

    def save(self, job: AnalysisJob) -> None:
        db = self._resolve_db()
        if db is None or not hasattr(db, "save_analysis_job"):
            return
        try:
            db.save_analysis_job(job.model_dump(mode="json"))
        except Exception as exc:
            logger.debug("[SQLJobStore] Failed to persist job %s: %s", job.job_id, exc)

    def get(self, job_id: str, tenant_id: str | None = None) -> AnalysisJob | None:
        db = self._resolve_db()
        if db is None or not hasattr(db, "get_analysis_job"):
            return None
        try:
            raw = db.get_analysis_job(job_id, tenant_id=tenant_id)
            return AnalysisJob.model_validate(raw) if raw else None
        except Exception as exc:
            logger.debug("[SQLJobStore] Failed to load job %s: %s", job_id, exc)
            return None

    def list(
        self,
        run_id: str | None = None,
        tenant_id: str | None = None,
        limit: int = 50,
    ) -> list[AnalysisJob]:
        db = self._resolve_db()
        if db is None or not hasattr(db, "list_analysis_jobs"):
            return []
        try:
            rows = db.list_analysis_jobs(run_id=run_id, tenant_id=tenant_id, limit=limit)
            return [AnalysisJob.model_validate(r) for r in rows]
        except Exception as exc:
            logger.debug("[SQLJobStore] Failed to list jobs: %s", exc)
            return []

    def prune_expired(self, cutoff_iso: str) -> int:
        db = self._resolve_db()
        if db is None or not hasattr(db, "delete_expired_analysis_jobs"):
            return 0
        try:
            return int(db.delete_expired_analysis_jobs(cutoff_iso))
        except Exception:
            return 0

    def clear(self) -> None:
        db = self._resolve_db()
        if db is None or not hasattr(db, "clear_analysis_jobs"):
            return
        try:
            db.clear_analysis_jobs()
        except Exception:
            pass


class RedisJobStore(BaseJobStore):
    """Distributed Redis job store with automatic TTL expiration."""

    def __init__(
        self,
        redis_url: str | None = None,
        *,
        client: Any | None = None,
        ttl_seconds: int = 86400,
        key_prefix: str = "agentlens:job:",
    ) -> None:
        self.redis_url = redis_url or os.getenv("AGENTLENS_REDIS_URL") or "redis://localhost:6379/0"
        self.ttl_seconds = max(60, ttl_seconds)
        self.key_prefix = key_prefix
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        import redis  # type: ignore[import-untyped]

        self._client = redis.from_url(self.redis_url, decode_responses=True)
        return self._client

    def save(self, job: AnalysisJob) -> None:
        try:
            client = self._get_client()
            key = f"{self.key_prefix}{job.job_id}"
            client.setex(key, self.ttl_seconds, job.model_dump_json())
        except Exception as exc:
            logger.warning("[RedisJobStore] Failed to save job %s: %s", job.job_id, exc)

    def get(self, job_id: str, tenant_id: str | None = None) -> AnalysisJob | None:
        try:
            client = self._get_client()
            raw = client.get(f"{self.key_prefix}{job_id}")
            if not raw:
                return None
            job = AnalysisJob.model_validate_json(raw)
            if tenant_id is not None and job.tenant_id != tenant_id:
                return None
            return job
        except Exception as exc:
            logger.warning("[RedisJobStore] Failed to load job %s: %s", job_id, exc)
            return None

    def list(
        self,
        run_id: str | None = None,
        tenant_id: str | None = None,
        limit: int = 50,
    ) -> list[AnalysisJob]:
        try:
            client = self._get_client()
            keys = list(client.keys(f"{self.key_prefix}*"))
            jobs: list[AnalysisJob] = []
            for key in keys:
                raw = client.get(key)
                if not raw:
                    continue
                job = AnalysisJob.model_validate_json(raw)
                if run_id is not None and job.run_id != run_id:
                    continue
                if tenant_id is not None and job.tenant_id != tenant_id:
                    continue
                jobs.append(job)
            jobs.sort(key=lambda j: j.created_at, reverse=True)
            return jobs[:limit]
        except Exception as exc:
            logger.warning("[RedisJobStore] Failed to list jobs: %s", exc)
            return []

    def prune_expired(self, cutoff_iso: str) -> int:
        # Redis natively expires keys via TTL
        return 0

    def clear(self) -> None:
        try:
            client = self._get_client()
            keys = list(client.keys(f"{self.key_prefix}*"))
            if keys:
                client.delete(*keys)
        except Exception:
            pass


def _resolve_default_job_store(job_ttl_seconds: int = 86400) -> BaseJobStore:
    """Resolve job persistence store from env/config (`sql` default, `redis` or `memory`)."""
    backend = (os.getenv("AGENTLENS_JOB_STORE") or "").strip().lower()
    if not backend:
        try:
            from config.config_loader import get

            cfg_backend = get("analysis_worker", "job_store")
            if cfg_backend:
                backend = str(cfg_backend).strip().lower()
        except Exception:
            pass
    if not backend and os.getenv("AGENTLENS_REDIS_URL"):
        backend = "redis"

    if backend == "redis":
        return RedisJobStore(ttl_seconds=job_ttl_seconds)
    if backend == "memory":
        return InMemoryJobStore()
    return SQLJobStore()


# ─────────────────────────────────────────────────────────────────────────────
# Background Worker Pool Manager
# ─────────────────────────────────────────────────────────────────────────────


class AnalysisJobManager:
    """
    Background worker pool managing asynchronous analysis jobs.
    Maintains thread-safe job state, persists transitions to a pluggable JobStore
    (SQLite/PostgreSQL/Redis/Memory), enforces tenant isolation, and dispatches webhooks.
    """

    def __init__(
        self,
        max_workers: int = 4,
        job_ttl_seconds: int = 86400,
        webhook_timeout_sec: float = 5.0,
        store: BaseJobStore | None = None,
    ) -> None:
        self.max_workers = max(1, max_workers)
        self.job_ttl_seconds = max(60, job_ttl_seconds)
        self.webhook_timeout_sec = max(0.5, webhook_timeout_sec)
        self._store: BaseJobStore = (
            store if store is not None else _resolve_default_job_store(self.job_ttl_seconds)
        )
        self._lock = threading.RLock()
        self._jobs: dict[str, AnalysisJob] = {}
        self._futures: dict[str, Future[None]] = {}
        self._executor = ThreadPoolExecutor(
            max_workers=self.max_workers,
            thread_name_prefix="AgentLensAnalysisWorker",
        )
        self._closed = False

    def submit_job(
        self,
        run_id: str,
        webhook_url: str | None = None,
        tenant_id: str = "default",
    ) -> AnalysisJob:
        """Queue a new analysis job for background execution."""
        with self._lock:
            if self._closed:
                raise RuntimeError("AnalysisJobManager has been stopped")

            job_id = f"job_{uuid.uuid4().hex[:12]}"
            now = datetime.now(UTC).isoformat()
            job = AnalysisJob(
                job_id=job_id,
                run_id=run_id,
                tenant_id=tenant_id or "default",
                status=JobStatus.QUEUED,
                created_at=now,
                webhook_url=webhook_url,
                poll_url=f"/api/jobs/{job_id}",
            )
            self._jobs[job_id] = job
            self._store.save(job)
            future = self._executor.submit(self._run_job, job_id)
            self._futures[job_id] = future
            self._prune_expired_jobs_locked()
            return job

    def get_job(self, job_id: str, tenant_id: str | None = None) -> AnalysisJob | None:
        """Fetch a job by job_id (checking in-memory cache first, then durable store)."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                if tenant_id is not None and job.tenant_id != tenant_id:
                    return None
                return job

        persisted = self._store.get(job_id, tenant_id=tenant_id)
        if persisted is not None:
            with self._lock:
                self._jobs[job_id] = persisted
        return persisted

    def list_jobs(
        self,
        run_id: str | None = None,
        limit: int = 50,
        tenant_id: str | None = None,
    ) -> list[AnalysisJob]:
        """List jobs across memory and durable store, optionally filtered by run_id & tenant_id."""
        merged: dict[str, AnalysisJob] = {}
        for persisted in self._store.list(run_id=run_id, tenant_id=tenant_id, limit=limit):
            merged[persisted.job_id] = persisted

        with self._lock:
            for job in self._jobs.values():
                if run_id is not None and job.run_id != run_id:
                    continue
                if tenant_id is not None and job.tenant_id != tenant_id:
                    continue
                merged[job.job_id] = job

        jobs = list(merged.values())
        jobs.sort(key=lambda j: j.created_at, reverse=True)
        return jobs[:limit]

    def _run_job(self, job_id: str) -> None:
        """Worker thread entry point."""
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            job.status = JobStatus.PROCESSING
            job.started_at = datetime.now(UTC).isoformat()
            self._store.save(job)

        start_time = time.perf_counter()
        error_msg: str | None = None
        state: Any = None

        try:
            # Clear cache so re-analysis is completely fresh
            _state._analysis_cache.pop(job.run_id, None)
            state = _state.run_full_analysis(job.run_id)
            if state.error or not state.bundle:
                error_msg = state.error or "Analysis produced no verdict bundle"
        except Exception as exc:
            logger.exception(
                "[AnalysisJobManager] Job %s for run %s failed: %s", job_id, job.run_id, exc
            )
            error_msg = str(exc)

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        now_completed = datetime.now(UTC).isoformat()

        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return

            job.completed_at = now_completed
            job.execution_time_ms = round(elapsed_ms, 2)

            if error_msg or not state or not state.bundle:
                job.status = JobStatus.FAILED
                job.error = error_msg
            else:
                bundle = state.bundle
                job.status = JobStatus.COMPLETED
                job.priority_level = (
                    bundle.priority_level.value
                    if hasattr(bundle.priority_level, "value")
                    else str(bundle.priority_level)
                )
                job.primary_cause = (
                    bundle.primary_cause.value
                    if hasattr(bundle.primary_cause, "value")
                    else str(bundle.primary_cause)
                )
                job.primary_agent = bundle.primary_agent
                job.grounded = bundle.grounded
                job.verdict_reason = bundle.summary

                # Causal blast radius & remediation patch
                br_dict = bundle.blast_radius.model_dump() if bundle.blast_radius else None
                if not br_dict:
                    try:
                        br_dict = _state.get_db().get_blast_radius(job.run_id)
                    except Exception:
                        pass
                job.blast_radius = br_dict

                rem_dict = (
                    bundle.remediation_patch.model_dump() if bundle.remediation_patch else None
                )
                if not rem_dict:
                    try:
                        rem_dict = _state.get_db().get_remediation_patch(job.run_id)
                    except Exception:
                        pass
                job.remediation_patch = rem_dict

            self._store.save(job)

        if job.webhook_url:
            self._dispatch_webhook(job)

    def _dispatch_webhook(self, job: AnalysisJob) -> None:
        """Send HTTP POST callback with job result payload (SSRF-validated)."""
        if not job.webhook_url:
            return
        try:
            safe_url = validate_webhook_url(job.webhook_url)
        except WebhookSecurityError as exc:
            logger.warning(
                "[AnalysisJobManager] Blocked unsafe webhook URL %s: %s", job.webhook_url, exc
            )
            with self._lock:
                job.webhook_status = "blocked"
                self._store.save(job)
            return

        try:
            payload = json.dumps(job.model_dump()).encode("utf-8")
            req = urllib.request.Request(
                safe_url,
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "User-Agent": "AgentLens-Webhook/2.1",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.webhook_timeout_sec) as resp:  # noqa: S310
                code = getattr(resp, "status", getattr(resp, "code", 200))
                with self._lock:
                    job.webhook_status = "delivered" if 200 <= code < 300 else "failed"
                    self._store.save(job)
        except Exception as exc:
            logger.warning(
                "[AnalysisJobManager] Webhook delivery failed for %s: %s", job.webhook_url, exc
            )
            with self._lock:
                job.webhook_status = "failed"
                self._store.save(job)

    def wait_for_job(
        self,
        job_id: str,
        timeout: float = 10.0,
        tenant_id: str | None = None,
    ) -> AnalysisJob | None:
        """Wait synchronously for job completion or failure."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            job = self.get_job(job_id, tenant_id=tenant_id)
            if job and job.status in (JobStatus.COMPLETED, JobStatus.FAILED):
                return job
            time.sleep(0.02)
        return self.get_job(job_id, tenant_id=tenant_id)

    def _prune_expired_jobs_locked(self) -> None:
        """Prune jobs that have exceeded TTL if count is high."""
        if len(self._jobs) <= 500:
            return
        now_ts = time.time()
        for jid, job in list(self._jobs.items()):
            if job.status in (JobStatus.COMPLETED, JobStatus.FAILED) and job.completed_at:
                try:
                    dt = datetime.fromisoformat(job.completed_at.replace("Z", "+00:00"))
                    if (now_ts - dt.timestamp()) > self.job_ttl_seconds:
                        del self._jobs[jid]
                        self._futures.pop(jid, None)
                except Exception:
                    pass
        cutoff_iso = (datetime.now(UTC) - timedelta(seconds=self.job_ttl_seconds)).isoformat()
        self._store.prune_expired(cutoff_iso)

    def shutdown(self, wait: bool = True) -> None:
        """Shut down the background thread pool executor."""
        with self._lock:
            self._closed = True
        self._executor.shutdown(wait=wait)

    def clear(self) -> None:
        """Clear all stored job state (primarily for testing resets)."""
        with self._lock:
            self._jobs.clear()
            self._futures.clear()
        self._store.clear()


_job_manager: AnalysisJobManager | None = None
_job_manager_lock = threading.Lock()


def get_job_manager() -> AnalysisJobManager:
    """Retrieve or initialize the global AnalysisJobManager singleton."""
    global _job_manager
    with _job_manager_lock:
        if _job_manager is None:
            max_workers = 4
            job_ttl_hours = 24
            webhook_timeout = 5.0
            try:
                from config.config_loader import get

                max_workers = int(get("analysis_worker", "max_workers", 4) or 4)
                job_ttl_hours = int(get("analysis_worker", "job_ttl_hours", 24) or 24)
                webhook_timeout = float(get("analysis_worker", "webhook_timeout_sec", 5.0) or 5.0)
            except Exception:
                pass
            _job_manager = AnalysisJobManager(
                max_workers=max_workers,
                job_ttl_seconds=job_ttl_hours * 3600,
                webhook_timeout_sec=webhook_timeout,
            )
    return _job_manager


def reset_job_manager() -> None:
    """Reset the global AnalysisJobManager singleton (useful for restart tests)."""
    global _job_manager
    with _job_manager_lock:
        if _job_manager is not None:
            _job_manager.shutdown(wait=False)
            _job_manager = None
