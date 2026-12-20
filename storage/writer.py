"""
storage/writer.py — Storage Writer
====================================
Day 8: Takes a NormalizedRun and writes it into all four SQLite tables.

Writes in this order:
    1. runs    — the top-level run record + full JSON blob
    2. steps   — one row per agent step
    3. metrics — latency + token metrics per step (queryable without parsing JSON)

analysis table is left empty here — it will be populated by future analyzers
(Diff Engine, Rule Engine, etc.) when they produce verdicts.
"""

from __future__ import annotations

import logging
from datetime import UTC
from typing import Any

from normalizer.normalizer import NormalizedRun, NormalizedStep
from schema.models import SCHEMA_VERSION
from storage.blob_store import (
    BaseBlobStore,
    is_blob_offloading_enabled,
    offload_trace_json,
)
from storage.db import DatabaseManager

logger = logging.getLogger("agentlens.storage.writer")


class StorageWriter:
    """
    Writes a NormalizedRun into the SQLite database, automatically offloading
    giant step/span payloads (>64KB) into external blob storage (Day 79).

    Usage:
        db = DatabaseManager()
        db.initialize()
        writer = StorageWriter(db)
        writer.write_run(normalized_run, trace_json=raw_json_string)
    """

    def __init__(
        self,
        db: DatabaseManager | Any,
        blob_store: BaseBlobStore | None = None,
        offload_threshold_bytes: int | None = None,
    ) -> None:
        if hasattr(db, "db") and isinstance(db.db, DatabaseManager):
            self.db: DatabaseManager = db.db
        else:
            self.db = db
        self._blob_store = blob_store
        self._offload_threshold_bytes = offload_threshold_bytes

    def write_run(
        self,
        run: NormalizedRun,
        trace_json: str | None = None,
        trace_path: str | None = None,
    ) -> None:
        """
        Write a complete NormalizedRun to the database in a single atomic transaction.
        Payloads exceeding the blob threshold (default 64KB) are transparently offloaded
        to `blob://...` references before persisting `trace_json`.

        Args:
            run:        The normalized run to persist.
            trace_json: Full JSON string of the raw RunTrace (optional blob).
            trace_path: Path to the JSON file on disk (optional).
        """
        ts = _iso(run.timestamp)
        status_str = run.status.value if hasattr(run.status, "value") else str(run.status)
        t_id = getattr(run, "tenant_id", "default") or "default"
        o_id = getattr(run, "org_id", "default") or "default"

        persisted_trace_json = trace_json
        if persisted_trace_json and (self._blob_store is not None or is_blob_offloading_enabled()):
            try:
                persisted_trace_json, offloaded_n = offload_trace_json(
                    persisted_trace_json,
                    run_id=run.run_id,
                    tenant_id=t_id,
                    blob_store=self._blob_store,
                    threshold_bytes=self._offload_threshold_bytes,
                )
                if offloaded_n > 0:
                    logger.debug(
                        "Offloaded %d giant payload(s) for run '%s' (tenant='%s')",
                        offloaded_n,
                        run.run_id,
                        t_id,
                    )
            except Exception as exc:
                logger.warning("Blob offloading failed safely for run '%s': %s", run.run_id, exc)

        with self.db.connection() as conn:
            # 1. Insert the run row
            self.db.insert_run(
                run_id=run.run_id,
                workflow=run.workflow,
                timestamp=ts,
                status=status_str,
                total_latency_ms=run.total_latency_ms,
                total_tokens=run.total_tokens,
                schema_version=SCHEMA_VERSION,
                trace_path=trace_path,
                trace_json=persisted_trace_json,
                expected_output=run.expected_output,
                conn=conn,
                tenant_id=t_id,
                org_id=o_id,
            )

            # 2. Insert each step + its metrics
            for step in run.steps:
                self._write_step(run.run_id, step, conn=conn)

    def _write_step(
        self,
        run_id: str,
        step: NormalizedStep,
        conn: Any = None,
    ) -> None:
        """Write one step row and its per-step metrics."""
        ts = _iso(step.timestamp)
        status_str = step.status.value if hasattr(step.status, "value") else str(step.status)
        t_id = getattr(step, "tenant_id", "default") or "default"
        o_id = getattr(step, "org_id", "default") or "default"

        self.db.insert_step(
            run_id=run_id,
            step=step.step,
            agent=step.agent,
            status=status_str,
            latency_ms=step.latency_ms,
            tokens_prompt=step.tokens.prompt,
            tokens_completion=step.tokens.completion,
            tokens_total=step.tokens.total,
            diff_summary=step.diff_summary or "",
            error=step.error,
            timestamp=ts,
            schema_version=SCHEMA_VERSION,
            conn=conn,
            tenant_id=t_id,
            org_id=o_id,
        )

        # Write latency metric
        self.db.insert_metric(
            run_id=run_id,
            step=step.step,
            agent=step.agent,
            metric_name="latency_ms",
            metric_value=step.latency_ms,
            metric_unit="ms",
            timestamp=ts,
            schema_version=SCHEMA_VERSION,
            conn=conn,
            tenant_id=t_id,
            org_id=o_id,
        )

        # Write execution_time_ms (wall-clock = latency for current pipeline)
        self.db.insert_metric(
            run_id=run_id,
            step=step.step,
            agent=step.agent,
            metric_name="execution_time_ms",
            metric_value=step.latency_ms,
            metric_unit="ms",
            timestamp=ts,
            schema_version=SCHEMA_VERSION,
            conn=conn,
            tenant_id=t_id,
            org_id=o_id,
        )

        # Write token metrics — always write rows so MetricsAnalyzer can read them
        # Value is 0 when the LLM provider doesn't return token counts (e.g. Groq)
        for name, value in [
            ("tokens_prompt", step.tokens.prompt),
            ("tokens_completion", step.tokens.completion),
            ("tokens_total", step.tokens.total),
        ]:
            self.db.insert_metric(
                run_id=run_id,
                step=step.step,
                agent=step.agent,
                metric_name=name,
                metric_value=float(value),
                metric_unit="tokens",
                timestamp=ts,
                schema_version=SCHEMA_VERSION,
                conn=conn,
                tenant_id=t_id,
                org_id=o_id,
            )


def _iso(value) -> str:
    """Convert any timestamp to ISO string, ensuring UTC-aware."""
    if hasattr(value, "isoformat"):
        if hasattr(value, "tzinfo") and value.tzinfo is None:
            value = value.replace(tzinfo=UTC)
        return value.isoformat()
    return str(value)
