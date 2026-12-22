"""add_enterprise_security_and_otlp_tables

Revision ID: f4a9c82d10e3
Revises: ec1ab42def9b
Create Date: 2026-12-22 03:20:00.000000

Tier 2–4 Enterprise Schema Migration:
    - api_keys           : Persistent SHA-256 hashed API keys with expiry & revocation
    - analysis_jobs      : Durable tenant-scoped async analysis job state
    - rate_limit_buckets : Shared SQL rate-limiting counters across workers
    - otlp_span_buffer   : Distributed multi-pod out-of-order OTLP span stitching buffer
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "f4a9c82d10e3"
down_revision: str | Sequence[str] | None = "ec1ab42def9b"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create enterprise security, rate limiting, durable jobs, and OTLP buffer tables."""
    op.execute(
        sa.text(
            """
            CREATE TABLE IF NOT EXISTS api_keys (
                key_id       TEXT PRIMARY KEY,
                key_prefix   TEXT NOT NULL,
                key_hash     TEXT NOT NULL UNIQUE,
                name         TEXT NOT NULL,
                user_id      TEXT NOT NULL,
                tenant_id    TEXT NOT NULL DEFAULT 'default',
                org_id       TEXT NOT NULL DEFAULT 'default',
                scopes_json  TEXT NOT NULL,
                created_at   TEXT NOT NULL,
                expires_at   TEXT,
                revoked_at   TEXT,
                last_used_at TEXT
            )
            """
        )
    )
    op.execute(
        sa.text(
            """
            CREATE TABLE IF NOT EXISTS analysis_jobs (
                job_id       TEXT PRIMARY KEY,
                run_id       TEXT NOT NULL,
                tenant_id    TEXT NOT NULL DEFAULT 'default',
                status       TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at   TEXT NOT NULL,
                updated_at   TEXT NOT NULL
            )
            """
        )
    )
    op.execute(
        sa.text(
            """
            CREATE TABLE IF NOT EXISTS rate_limit_buckets (
                bucket_key   TEXT PRIMARY KEY,
                count        INTEGER NOT NULL DEFAULT 0,
                reset_at     DOUBLE PRECISION NOT NULL
            )
            """
        )
    )
    op.execute(
        sa.text(
            """
            CREATE TABLE IF NOT EXISTS otlp_span_buffer (
                buffer_key          TEXT PRIMARY KEY,
                tenant_id           TEXT NOT NULL DEFAULT 'default',
                org_id              TEXT NOT NULL DEFAULT 'default',
                trace_id            TEXT NOT NULL,
                raw_spans_json      TEXT NOT NULL,
                resource_attrs_json TEXT NOT NULL,
                first_seen_ts       DOUBLE PRECISION NOT NULL,
                last_updated_ts     DOUBLE PRECISION NOT NULL,
                batch_count         INTEGER NOT NULL DEFAULT 1
            )
            """
        )
    )

    op.execute(sa.text("CREATE INDEX IF NOT EXISTS idx_api_keys_hash ON api_keys (key_hash)"))
    op.execute(
        sa.text(
            "CREATE INDEX IF NOT EXISTS idx_api_keys_tenant ON api_keys (tenant_id, revoked_at)"
        )
    )
    op.execute(
        sa.text(
            "CREATE INDEX IF NOT EXISTS idx_analysis_jobs_tenant_created "
            "ON analysis_jobs (tenant_id, created_at DESC)"
        )
    )
    op.execute(
        sa.text("CREATE INDEX IF NOT EXISTS idx_analysis_jobs_run_id ON analysis_jobs (run_id)")
    )
    op.execute(
        sa.text("CREATE INDEX IF NOT EXISTS idx_rate_limit_reset ON rate_limit_buckets (reset_at)")
    )
    op.execute(
        sa.text(
            "CREATE INDEX IF NOT EXISTS idx_otlp_buffer_updated "
            "ON otlp_span_buffer (last_updated_ts)"
        )
    )
    op.execute(
        sa.text(
            "CREATE INDEX IF NOT EXISTS idx_otlp_buffer_tenant "
            "ON otlp_span_buffer (tenant_id, trace_id)"
        )
    )


def downgrade() -> None:
    """Drop Tier 2–4 enterprise security and OTLP buffer tables."""
    op.execute(sa.text("DROP TABLE IF EXISTS otlp_span_buffer"))
    op.execute(sa.text("DROP TABLE IF EXISTS rate_limit_buckets"))
    op.execute(sa.text("DROP TABLE IF EXISTS analysis_jobs"))
    op.execute(sa.text("DROP TABLE IF EXISTS api_keys"))
