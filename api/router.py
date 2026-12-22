"""
api/router.py — AgentLens REST API (Day 29)
============================================
FastAPI router exposing 6 endpoints.  Mounted inside the NiceGUI process
via ``app.mount("/api", fastapi_app)`` in dashboard/app.py.

Endpoints
---------
GET  /api/runs                    → list[RunSummary]
GET  /api/runs/{run_id}           → RunDetail
GET  /api/runs/{run_id}/verdict   → VerdictResponse
POST /api/analyze/{run_id}        → AnalysisJobResponse
GET  /api/metrics                 → MetricsResponse
GET  /health                      → HealthResponse  (mounted at root level)

Auth
----
Optional.  Set ``api_key`` under the ``api`` section in config.yaml::

    api:
      api_key: "your-secret"

Then callers must pass ``X-AgentLens-Key: your-secret``.
If no key is configured the header is ignored.
"""

from __future__ import annotations

import datetime
import sys
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Body, Depends, Header, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

# ── Project root on path ──────────────────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import dashboard.state as _state  # noqa: E402
from analyzers.worker import get_job_manager  # noqa: E402
from api.auth import (  # noqa: E402
    ApiScope,
    SecurityPrincipal,
    create_persisted_api_key,
    get_current_principal,
    require_scope,
    rotate_persisted_api_key,
)
from api.metrics import generate_prometheus_metrics  # noqa: E402
from api.rate_limiter import enforce_rate_limit  # noqa: E402

# ── Optional auth ─────────────────────────────────────────────────────────────


def _configured_api_key() -> str | None:
    """Return the API key from config.yaml, or None if not set."""
    try:
        from config.config_loader import get as cfg_get

        return cfg_get("api", "api_key") or None
    except Exception:
        return None


def verify_api_key(x_agentlens_key: str | None = Header(default=None)) -> None:
    """FastAPI dependency: enforce API key if one is configured."""
    required = _configured_api_key()
    if required and x_agentlens_key != required:
        raise HTTPException(status_code=401, detail="Invalid or missing X-AgentLens-Key header")


# ── Response models ───────────────────────────────────────────────────────────


class RunSummary(BaseModel):
    run_id: str
    workflow: str
    topic: str
    timestamp: str
    status: str
    latency_ms: float
    tokens_total: int
    step_count: int
    verdict_level: str


class RunDetail(RunSummary):
    steps: list[dict[str, Any]]


class VerdictResponse(BaseModel):
    run_id: str
    priority_level: str
    primary_cause: str
    primary_agent: str | None
    grounded: bool
    confidence: float | None
    verdict_reason: str | None
    blast_radius: dict[str, Any] | None = None
    remediation_patch: dict[str, Any] | None = None


class AnalysisJobResponse(BaseModel):
    run_id: str
    status: str  # "queued" | "complete" | "error" | "processing" | "failed"
    priority_level: str | None = None
    primary_agent: str | None = None
    error: str | None = None
    job_id: str | None = None
    poll_url: str | None = None
    created_at: str | None = None
    execution_time_ms: float | None = None
    verdict_reason: str | None = None
    blast_radius: dict[str, Any] | None = None
    remediation_patch: dict[str, Any] | None = None


class AnalysisTriggerRequest(BaseModel):
    webhook_url: str | None = None


class JobStatusResponse(BaseModel):
    job_id: str
    run_id: str
    tenant_id: str = "default"
    status: str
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


class AgentMetrics(BaseModel):
    agent: str
    avg_latency_ms: float
    max_latency_ms: float
    avg_tokens: float
    total_tokens: int
    run_count: int


class MetricsResponse(BaseModel):
    agents: list[AgentMetrics]
    total_runs: int


class HealthResponse(BaseModel):
    status: str  # "ok" | "degraded"
    db: str  # "connected" | "disconnected" (Day 44)
    llm: str  # "reachable" | "unreachable" (Day 44)
    uptime_seconds: float
    db_status: str = "ok"  # "ok" | "error" (Day 29 backward compat)
    version: str = "1.0.0"


class OTLPResponse(BaseModel):
    partialSuccess: dict[str, Any] = Field(default_factory=dict)
    traces_ingested: int = 0
    run_ids: list[str] = Field(default_factory=list)


class ApiKeyCreateRequest(BaseModel):
    name: str
    user_id: str = "service_account"
    tenant_id: str | None = None
    org_id: str | None = None
    scopes: list[str] = Field(default_factory=lambda: [ApiScope.RUNS_READ.value])
    expires_in_days: int | None = None


class ApiKeyMetadataResponse(BaseModel):
    key_id: str
    key_prefix: str
    name: str
    user_id: str
    tenant_id: str
    org_id: str
    scopes: list[str]
    created_at: str
    expires_at: str | None = None
    revoked_at: str | None = None
    last_used_at: str | None = None


class ApiKeyCreateResponse(ApiKeyMetadataResponse):
    api_key: str


# ── Startup time for uptime calculation ───────────────────────────────────────
_START_TIME = datetime.datetime.now(datetime.UTC)

# ── Router ────────────────────────────────────────────────────────────────────
router = APIRouter(dependencies=[Depends(get_current_principal), Depends(enforce_rate_limit)])


@router.get("/runs", response_model=list[RunSummary])
def list_runs(
    limit: int = 50,
    principal: SecurityPrincipal = Depends(require_scope(ApiScope.RUNS_READ)),
) -> list[RunSummary]:
    """List runs with cached verdict levels, newest first, scoped by tenant."""
    effective_tenant = (
        None
        if (principal.has_scope(ApiScope.ALL) and principal.tenant_id == "default")
        else principal.tenant_id
    )
    rows = _state.list_runs(limit=limit, tenant_id=effective_tenant)
    return [
        RunSummary(
            run_id=r.run_id,
            workflow=r.workflow,
            topic=r.topic,
            timestamp=r.timestamp,
            status=r.status,
            latency_ms=r.latency_ms,
            tokens_total=r.tokens_total,
            step_count=r.step_count,
            verdict_level=r.verdict_level,
        )
        for r in rows
    ]


@router.get("/runs/{run_id}", response_model=RunDetail)
def get_run(
    run_id: str,
    principal: SecurityPrincipal = Depends(require_scope(ApiScope.RUNS_READ)),
) -> RunDetail:
    """Full run detail including step list."""
    db = _state.get_db()
    effective_tenant = (
        None
        if (principal.has_scope(ApiScope.ALL) and principal.tenant_id == "default")
        else principal.tenant_id
    )
    row = db.get_run(run_id, tenant_id=effective_tenant)
    if not row:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")

    steps = _state.get_steps(run_id, tenant_id=effective_tenant)
    step_dicts = [
        {
            "step": s.step,
            "agent": s.agent,
            "status": s.status,
            "latency_ms": s.latency_ms,
            "tokens_total": s.tokens_total,
        }
        for s in steps
    ]

    runs = _state.list_runs(limit=500, tenant_id=effective_tenant)
    run_row = next((r for r in runs if r.run_id == run_id), None)
    lat = run_row.latency_ms if run_row else 0.0
    tok = run_row.tokens_total if run_row else 0
    verdict_level = run_row.verdict_level if run_row else "UNANALYZED"

    return RunDetail(
        run_id=run_id,
        workflow=row.get("workflow", "unknown"),
        topic=run_row.topic if run_row else row.get("workflow", "unknown"),
        timestamp=(row.get("timestamp", "")[:19] or "").replace("T", " "),
        status=row.get("status", "unknown"),
        latency_ms=lat,
        tokens_total=tok,
        step_count=len(steps),
        verdict_level=verdict_level,
        steps=step_dicts,
    )


@router.get("/runs/{run_id}/verdict", response_model=VerdictResponse)
def get_verdict(
    run_id: str,
    principal: SecurityPrincipal = Depends(require_scope(ApiScope.ANALYSIS_READ)),
) -> VerdictResponse:
    """Return the cached analysis verdict for a run.  404 if not yet analyzed."""
    db = _state.get_db()
    effective_tenant = (
        None
        if (principal.has_scope(ApiScope.ALL) and principal.tenant_id == "default")
        else principal.tenant_id
    )
    if effective_tenant is not None:
        row = db.get_run(run_id, tenant_id=effective_tenant)
        if not row:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")

    cached = _state.get_cached(run_id)
    if not cached or not cached.bundle:
        raise HTTPException(
            status_code=404,
            detail=f"No verdict for run '{run_id}' — trigger POST /api/analyze/{run_id} first",
        )
    bundle = cached.bundle
    conf: float | None = None
    if cached.loss_result:
        conf = cached.loss_result.confidence

    blast_radius_dict = bundle.blast_radius.model_dump() if bundle.blast_radius else None
    if not blast_radius_dict:
        blast_radius_dict = db.get_blast_radius(run_id, tenant_id=effective_tenant)

    remediation_dict = bundle.remediation_patch.model_dump() if bundle.remediation_patch else None
    if not remediation_dict:
        remediation_dict = db.get_remediation_patch(run_id, tenant_id=effective_tenant)

    return VerdictResponse(
        run_id=run_id,
        priority_level=bundle.priority_level.value,
        primary_cause=bundle.primary_cause.value,
        primary_agent=bundle.primary_agent,
        grounded=bundle.grounded,
        confidence=conf,
        verdict_reason=bundle.summary,
        blast_radius=blast_radius_dict,
        remediation_patch=remediation_dict,
    )


@router.post(
    "/analyze/{run_id}",
    response_model=AnalysisJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def trigger_analysis(
    run_id: str,
    response: Response,
    sync: bool = False,
    payload: AnalysisTriggerRequest | None = None,
    principal: SecurityPrincipal = Depends(require_scope(ApiScope.ANALYSIS_WRITE)),
) -> AnalysisJobResponse:
    """
    Trigger analysis for a run.
    Default (async): Submits job to background worker pool and immediately returns 202 Accepted.
    Sync mode (?sync=true): Executes full pipeline synchronously and returns 200 OK.
    """
    db = _state.get_db()
    effective_tenant = (
        None
        if (principal.has_scope(ApiScope.ALL) and principal.tenant_id == "default")
        else principal.tenant_id
    )
    if effective_tenant is not None:
        row = db.get_run(run_id, tenant_id=effective_tenant)
        if not row:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")

    if sync:
        _state._analysis_cache.pop(run_id, None)
        result = _state.run_full_analysis(run_id)
        response.status_code = status.HTTP_200_OK

        if result.error or not result.bundle:
            return AnalysisJobResponse(
                run_id=run_id,
                status="error",
                priority_level=None,
                primary_agent=None,
                error=result.error or "Analysis failed",
            )

        blast_radius_dict = (
            result.bundle.blast_radius.model_dump() if result.bundle.blast_radius else None
        )
        if not blast_radius_dict:
            try:
                blast_radius_dict = db.get_blast_radius(run_id, tenant_id=effective_tenant)
            except Exception:
                pass

        remediation_dict = (
            result.bundle.remediation_patch.model_dump()
            if result.bundle.remediation_patch
            else None
        )
        if not remediation_dict:
            try:
                remediation_dict = db.get_remediation_patch(run_id, tenant_id=effective_tenant)
            except Exception:
                pass

        return AnalysisJobResponse(
            run_id=run_id,
            status="complete",
            priority_level=result.bundle.priority_level.value,
            primary_agent=result.bundle.primary_agent,
            verdict_reason=result.bundle.summary,
            blast_radius=blast_radius_dict,
            remediation_patch=remediation_dict,
            error=None,
        )

    # Asynchronous background job (Day 69 default, Tier 2 durable + tenant-scoped, Tier 4 SSRF-checked)
    webhook_url = payload.webhook_url if payload else None
    if webhook_url:
        from analyzers.worker import WebhookSecurityError, validate_webhook_url

        try:
            webhook_url = validate_webhook_url(webhook_url)
        except WebhookSecurityError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid webhook_url: {exc}",
            ) from exc

    job = get_job_manager().submit_job(
        run_id=run_id,
        webhook_url=webhook_url,
        tenant_id=principal.tenant_id,
    )

    response.status_code = status.HTTP_202_ACCEPTED
    return AnalysisJobResponse(
        run_id=run_id,
        job_id=job.job_id,
        status=job.status.value,
        poll_url=job.poll_url,
        created_at=job.created_at,
    )


@router.get("/jobs/{job_id}", response_model=JobStatusResponse)
def get_job_status(
    job_id: str,
    principal: SecurityPrincipal = Depends(require_scope(ApiScope.ANALYSIS_READ)),
) -> JobStatusResponse:
    """Fetch status and analysis results of a background analysis job, scoped by tenant."""
    effective_tenant = (
        None
        if (principal.has_scope(ApiScope.ALL) and principal.tenant_id == "default")
        else principal.tenant_id
    )
    job = get_job_manager().get_job(job_id, tenant_id=effective_tenant)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    return JobStatusResponse(**job.model_dump())


@router.get("/jobs", response_model=list[JobStatusResponse])
def list_jobs(
    run_id: str | None = None,
    limit: int = 50,
    principal: SecurityPrincipal = Depends(require_scope(ApiScope.ANALYSIS_READ)),
) -> list[JobStatusResponse]:
    """List recent background analysis jobs, scoped by tenant."""
    effective_tenant = (
        None
        if (principal.has_scope(ApiScope.ALL) and principal.tenant_id == "default")
        else principal.tenant_id
    )
    jobs = get_job_manager().list_jobs(run_id=run_id, limit=limit, tenant_id=effective_tenant)
    return [JobStatusResponse(**j.model_dump()) for j in jobs]


# ── Persistent API Key Management Endpoints (Tier 2) ─────────────────────────


@router.post(
    "/keys",
    response_model=ApiKeyCreateResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_api_key_endpoint(
    payload: ApiKeyCreateRequest,
    principal: SecurityPrincipal = Depends(require_scope(ApiScope.ADMIN)),
) -> ApiKeyCreateResponse:
    """Create a persistent DB-backed API key. The raw secret is returned once."""
    is_global_admin = principal.has_scope(ApiScope.ALL) and principal.tenant_id == "default"
    target_tenant = (
        payload.tenant_id if (is_global_admin and payload.tenant_id) else principal.tenant_id
    )
    target_org = payload.org_id if (is_global_admin and payload.org_id) else principal.org_id

    created = create_persisted_api_key(
        name=payload.name,
        user_id=payload.user_id,
        tenant_id=target_tenant,
        org_id=target_org,
        scopes=payload.scopes,
        expires_in_days=payload.expires_in_days,
    )
    return ApiKeyCreateResponse(**created)


@router.get("/keys", response_model=list[ApiKeyMetadataResponse])
def list_api_keys_endpoint(
    include_revoked: bool = False,
    principal: SecurityPrincipal = Depends(require_scope(ApiScope.ADMIN)),
) -> list[ApiKeyMetadataResponse]:
    """List API keys (metadata only — never hashes or raw secrets), scoped by tenant."""
    effective_tenant = (
        None
        if (principal.has_scope(ApiScope.ALL) and principal.tenant_id == "default")
        else principal.tenant_id
    )
    db = _state.get_db()
    rows = db.list_api_keys(tenant_id=effective_tenant, include_revoked=include_revoked)
    return [ApiKeyMetadataResponse(**r) for r in rows]


@router.delete("/keys/{key_id}")
def revoke_api_key_endpoint(
    key_id: str,
    principal: SecurityPrincipal = Depends(require_scope(ApiScope.ADMIN)),
) -> dict[str, str]:
    """Immediately revoke a persisted API key."""
    effective_tenant = (
        None
        if (principal.has_scope(ApiScope.ALL) and principal.tenant_id == "default")
        else principal.tenant_id
    )
    db = _state.get_db()
    if not db.revoke_api_key(key_id, tenant_id=effective_tenant):
        raise HTTPException(status_code=404, detail=f"API key '{key_id}' not found")
    return {"status": "revoked", "key_id": key_id}


@router.post("/keys/{key_id}/rotate", response_model=ApiKeyCreateResponse)
def rotate_api_key_endpoint(
    key_id: str,
    expires_in_days: int | None = None,
    principal: SecurityPrincipal = Depends(require_scope(ApiScope.ADMIN)),
) -> ApiKeyCreateResponse:
    """Revoke an existing key and issue a replacement key with the same tenant and scopes."""
    effective_tenant = (
        None
        if (principal.has_scope(ApiScope.ALL) and principal.tenant_id == "default")
        else principal.tenant_id
    )
    rotated = rotate_persisted_api_key(
        key_id,
        tenant_id=effective_tenant,
        expires_in_days=expires_in_days,
    )
    if not rotated:
        raise HTTPException(status_code=404, detail=f"Active API key '{key_id}' not found")
    return ApiKeyCreateResponse(**rotated)


@router.get("/metrics")
def get_metrics(
    request: Request,
    format: str | None = None,
    principal: SecurityPrincipal = Depends(require_scope(ApiScope.METRICS_READ)),
) -> Response:
    """
    Aggregate per-agent latency and token metrics across all stored runs.
    - If format=prometheus or Accept: text/plain, returns standard Prometheus text exposition.
    - Otherwise returns JSON MetricsResponse for UI backward compatibility.
    """
    accept_header = request.headers.get("accept", "")
    is_prometheus = (
        format == "prometheus"
        or "text/plain" in accept_header
        or "application/openmetrics-text" in accept_header
    )

    if is_prometheus:
        prom_text = generate_prometheus_metrics()
        return Response(content=prom_text, media_type="text/plain; version=0.0.4; charset=utf-8")

    db = _state.get_db()
    effective_tenant = (
        None
        if (principal.has_scope(ApiScope.ALL) and principal.tenant_id == "default")
        else principal.tenant_id
    )
    data = _state.get_metrics_data(tenant_id=effective_tenant)
    total_runs = len(db.list_runs(limit=10000, tenant_id=effective_tenant))

    agents = [
        AgentMetrics(
            agent=ag,
            avg_latency_ms=round(v["avg_latency_ms"], 2),
            max_latency_ms=round(v["max_latency_ms"], 2),
            avg_tokens=round(v["avg_tokens"], 1),
            total_tokens=v["total_tokens"],
            run_count=v["run_count"],
        )
        for ag, v in sorted(data.items())
    ]
    return JSONResponse(content=MetricsResponse(agents=agents, total_runs=total_runs).model_dump())


@router.get("/metrics/prometheus")
def get_prometheus_metrics(
    principal: SecurityPrincipal = Depends(require_scope(ApiScope.METRICS_READ)),
) -> Response:
    """Dedicated Prometheus text scrape endpoint."""
    prom_text = generate_prometheus_metrics()
    return Response(content=prom_text, media_type="text/plain; version=0.0.4; charset=utf-8")


# ── Health endpoint (separate, no auth) ───────────────────────────────────────
health_router = APIRouter()


def _check_llm_reachability() -> str:
    """
    Lightweight readiness check for the configured LLM subsystem (Day 44 & Tier 3).
    Verifies LLM provider configuration and client availability without burning API tokens.
    """
    try:
        from config.llm_provider import check_llm_provider_health

        return str(check_llm_provider_health().get("status", "unreachable"))
    except Exception:
        return "unreachable"


@health_router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Liveness / readiness check (Day 29 & Day 44)."""
    uptime = max(0.0, (datetime.datetime.now(datetime.UTC) - _START_TIME).total_seconds())

    db_status = "ok"
    db_conn = "connected"
    try:
        db = _state.get_db()
        db.list_runs(limit=1)
    except Exception:
        db_status = "error"
        db_conn = "disconnected"

    llm_state = _check_llm_reachability()
    overall = "ok" if (db_conn == "connected" and llm_state == "reachable") else "degraded"

    return HealthResponse(
        status=overall,
        db=db_conn,
        llm=llm_state,
        uptime_seconds=round(uptime, 1),
        db_status=db_status,
        version="1.0.0",
    )


@health_router.get("/metrics")
def get_root_prometheus_metrics(request: Request, format: str | None = None) -> Response:
    """Prometheus scrape endpoint mounted at root level (/metrics)."""
    prom_text = generate_prometheus_metrics()
    return Response(content=prom_text, media_type="text/plain; version=0.0.4; charset=utf-8")


@router.get("/queue/status")
def get_queue_status(
    principal: SecurityPrincipal = Depends(require_scope(ApiScope.METRICS_READ)),
) -> dict[str, Any]:
    """Return runtime statistics, backpressure metrics, and WAL status of the ingestion queue."""
    from capture.queue import get_global_queue

    return get_global_queue().stats()


# ── OTLP Ingestion Handler (Day 60 & Day 78 Span Stitching) ──────────────────


def _persist_otlp_run_traces(
    run_traces: list[Any],
    *,
    tenant_id: str = "default",
    org_id: str = "default",
    evaluate: bool = False,
) -> list[str]:
    """Scrub PII, normalize, and persist stitched OTLP RunTrace objects to storage."""
    from capture.pii_scrubber import PIIScrubber
    from normalizer.normalizer import Normalizer
    from storage.writer import StorageWriter

    db = _state.get_db()
    writer = StorageWriter(db)
    legacy_normalizer = Normalizer()
    scrubber = PIIScrubber()

    saved_run_ids: list[str] = []
    for rt in run_traces:
        if tenant_id != "default" or getattr(rt, "tenant_id", "default") == "default":
            rt.tenant_id = tenant_id
            rt.org_id = org_id
            for s in rt.steps:
                s.tenant_id = tenant_id
                s.org_id = org_id
            for sp in getattr(rt, "spans", None) or []:
                sp.tenant_id = tenant_id
                sp.org_id = org_id

        scrubber.scrub_trace(rt)
        norm_run = legacy_normalizer.normalize_run(rt)
        writer.write_run(norm_run, trace_json=rt.model_dump_json(indent=2))
        saved_run_ids.append(rt.run_id)

        if evaluate:
            try:
                _state.run_full_analysis(rt.run_id)
            except Exception:
                pass

    return saved_run_ids


def _process_otlp_ingestion(
    payload: dict[str, Any],
    evaluate: bool = False,
    principal: SecurityPrincipal | None = None,
    buffer: bool = False,
    flush: bool = False,
) -> OTLPResponse:
    """
    Core logic to normalize, optionally buffer/stitch across partitioned batches (Day 78),
    and persist an OpenTelemetry / OpenInference trace payload.
    """
    # Backpressure check (Day 67)
    from capture.queue import get_global_queue

    ingest_q = get_global_queue()
    if ingest_q.is_saturated():
        raise HTTPException(
            status_code=429,
            detail="AgentLens ingestion queue is saturated; backpressure applied.",
            headers={
                "Retry-After": "5",
                "X-AgentLens-Queue-Status": "saturated",
            },
        )

    if not payload or ("resourceSpans" not in payload and "spans" not in payload):
        raise HTTPException(
            status_code=400,
            detail="Invalid OTLP trace payload: missing resourceSpans or spans",
        )

    from normalizer.otlp_normalizer import OTLPNormalizer, get_otlp_aggregator

    tenant_id = principal.tenant_id if principal else "default"
    org_id = principal.org_id if principal else "default"
    aggregator = get_otlp_aggregator()

    # Day 78: Partitioned / out-of-order span buffering mode
    if buffer:
        touched_ids = aggregator.add_payload(payload, tenant_id=tenant_id, org_id=org_id)
        if not touched_ids:
            raise HTTPException(
                status_code=400,
                detail="No valid spans found in OTLP payload",
            )

        ready_traces = aggregator.flush_expired()
        if flush:
            for tid in touched_ids:
                stitched = aggregator.flush_trace(tid, tenant_id=tenant_id)
                if stitched is not None:
                    ready_traces.append(stitched)

        saved_run_ids = (
            _persist_otlp_run_traces(
                ready_traces,
                tenant_id=tenant_id,
                org_id=org_id,
                evaluate=evaluate,
            )
            if ready_traces
            else []
        )
        return OTLPResponse(
            partialSuccess={
                "buffered": not flush,
                "buffered_trace_ids": touched_ids if not flush else [],
                "pending_traces": aggregator.pending_trace_count(),
                "pending_spans": aggregator.pending_span_count(),
            },
            traces_ingested=len(saved_run_ids),
            run_ids=saved_run_ids,
        )

    # Standard immediate mode: if any incoming traceId already has buffered spans, stitch them together
    normalizer = OTLPNormalizer()
    traces_by_id, _ = normalizer.extract_raw_spans_by_trace(payload)
    if not traces_by_id:
        raise HTTPException(
            status_code=400,
            detail="No valid traces could be reconstructed from OTLP payload",
        )

    has_buffered_overlap = any(
        aggregator.has_trace(tid, tenant_id=tenant_id) for tid in traces_by_id
    )
    run_traces: list[Any] = []
    if has_buffered_overlap:
        touched = aggregator.add_payload(payload, tenant_id=tenant_id, org_id=org_id)
        for tid in touched:
            stitched = aggregator.flush_trace(tid, tenant_id=tenant_id)
            if stitched is not None:
                run_traces.append(stitched)
    else:
        run_traces = normalizer.normalize_otlp_payload(payload)

    # Also flush any timed-out traces sitting in the aggregator
    expired_traces = aggregator.flush_expired()
    if expired_traces:
        run_traces.extend(expired_traces)

    if not run_traces:
        raise HTTPException(
            status_code=400,
            detail="No valid traces could be reconstructed from OTLP payload",
        )

    saved_run_ids = _persist_otlp_run_traces(
        run_traces,
        tenant_id=tenant_id,
        org_id=org_id,
        evaluate=evaluate,
    )

    return OTLPResponse(
        partialSuccess={},
        traces_ingested=len(saved_run_ids),
        run_ids=saved_run_ids,
    )


def _flush_otlp_buffer(
    trace_id: str | None = None,
    evaluate: bool = False,
    principal: SecurityPrincipal | None = None,
) -> OTLPResponse:
    """Explicitly stitch and persist in-flight buffered OTLP spans."""
    from normalizer.otlp_normalizer import get_otlp_aggregator

    tenant_id = principal.tenant_id if principal else "default"
    org_id = principal.org_id if principal else "default"
    aggregator = get_otlp_aggregator()

    if trace_id:
        stitched = aggregator.flush_trace(trace_id, tenant_id=tenant_id)
        flushed = [stitched] if stitched is not None else []
    else:
        flushed = aggregator.flush_all(tenant_id=tenant_id)

    saved_run_ids = (
        _persist_otlp_run_traces(
            flushed,
            tenant_id=tenant_id,
            org_id=org_id,
            evaluate=evaluate,
        )
        if flushed
        else []
    )
    return OTLPResponse(
        partialSuccess={"pending_traces": aggregator.pending_trace_count()},
        traces_ingested=len(saved_run_ids),
        run_ids=saved_run_ids,
    )


# OTLP Router mounted at root level (/v1/traces and /traces)
otlp_router = APIRouter(dependencies=[Depends(get_current_principal), Depends(enforce_rate_limit)])


@otlp_router.post("/v1/traces", response_model=OTLPResponse)
@otlp_router.post("/traces", response_model=OTLPResponse)
def ingest_otlp_traces_root(
    payload: dict[str, Any] = Body(...),
    evaluate: bool = False,
    buffer: bool = False,
    flush: bool = False,
    principal: SecurityPrincipal = Depends(require_scope(ApiScope.TRACES_WRITE)),
) -> OTLPResponse:
    """Standard OpenTelemetry HTTP traces ingestion endpoint."""
    return _process_otlp_ingestion(
        payload,
        evaluate=evaluate,
        principal=principal,
        buffer=buffer,
        flush=flush,
    )


@otlp_router.post("/v1/traces/flush", response_model=OTLPResponse)
@otlp_router.post("/traces/flush", response_model=OTLPResponse)
def flush_otlp_traces_root(
    trace_id: str | None = None,
    evaluate: bool = False,
    principal: SecurityPrincipal = Depends(require_scope(ApiScope.TRACES_WRITE)),
) -> OTLPResponse:
    """Flush and stitch buffered in-flight OTLP traces into storage (Day 78)."""
    return _flush_otlp_buffer(trace_id=trace_id, evaluate=evaluate, principal=principal)


# Also register on the /api router for clients configured with /api prefix (/api/v1/traces)
@router.post("/v1/traces", response_model=OTLPResponse)
@router.post("/traces", response_model=OTLPResponse)
def ingest_otlp_traces_api(
    payload: dict[str, Any] = Body(...),
    evaluate: bool = False,
    buffer: bool = False,
    flush: bool = False,
    principal: SecurityPrincipal = Depends(require_scope(ApiScope.TRACES_WRITE)),
) -> OTLPResponse:
    """
    Unified trace ingestion endpoint supporting both:
      1. Native AgentLens thin-client `RunTrace` JSON payloads (`run_id` + `steps`)
      2. OpenTelemetry OTLP JSON payloads (`resourceSpans`)
    """
    if "resourceSpans" not in payload and ("run_id" in payload and "steps" in payload):
        from schema.models import RunTrace

        try:
            rt = RunTrace.model_validate(payload)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid RunTrace payload: {exc}") from exc

        saved_run_ids = _persist_otlp_run_traces(
            [rt],
            tenant_id=principal.tenant_id if principal else "default",
            org_id=principal.org_id if principal else "default",
            evaluate=evaluate,
        )
        return OTLPResponse(
            traces_ingested=len(saved_run_ids),
            run_ids=saved_run_ids,
        )

    return _process_otlp_ingestion(
        payload,
        evaluate=evaluate,
        principal=principal,
        buffer=buffer,
        flush=flush,
    )


@router.post("/v1/traces/flush", response_model=OTLPResponse)
@router.post("/traces/flush", response_model=OTLPResponse)
def flush_otlp_traces_api(
    trace_id: str | None = None,
    evaluate: bool = False,
    principal: SecurityPrincipal = Depends(require_scope(ApiScope.TRACES_WRITE)),
) -> OTLPResponse:
    """Namespaced /api/v1/traces/flush endpoint for stitching buffered spans (Day 78)."""
    return _flush_otlp_buffer(trace_id=trace_id, evaluate=evaluate, principal=principal)
