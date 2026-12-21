"""
api/main.py — Standalone FastAPI application (Day 29 & Tier 4 Hardened)
========================================================================
Run with:  uvicorn api.main:app --reload
Or import ``fastapi_app`` into dashboard/app.py to mount in-process.
"""

from __future__ import annotations

import os
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from api.router import health_router, otlp_router, router
from dashboard.auth import auth_router

fastapi_app = FastAPI(
    title="AgentLens API",
    description="REST API for the AgentLens multi-agent observability platform.",
    version="3.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    openapi_url="/api/openapi.json",
)

# Configurable CORS middleware (Tier 4): enabled via AGENTLENS_CORS_ORIGINS="https://app.example.com,..."
_cors_raw = os.getenv("AGENTLENS_CORS_ORIGINS", "").strip()
if _cors_raw:
    _cors_origins = [o.strip() for o in _cors_raw.split(",") if o.strip()]
    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        allow_credentials=("*" not in _cors_origins),
        allow_methods=["*"],
        allow_headers=["*"],
    )


@fastapi_app.middleware("http")
async def add_security_headers(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    """Attach standard HTTP security hardening headers to every API response (Tier 4)."""
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "geolocation=(), microphone=(), camera=()")
    return response


# Mount routers
fastapi_app.include_router(router, prefix="/api")
fastapi_app.include_router(health_router)
fastapi_app.include_router(otlp_router)
fastapi_app.include_router(auth_router)

# Alias for uvicorn entry-point
app = fastapi_app
