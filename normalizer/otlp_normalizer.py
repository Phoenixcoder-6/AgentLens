"""
normalizer/otlp_normalizer.py — OpenTelemetry (OTLP) & OpenInference Normalizer + Span Aggregator
=================================================================================================
Day 60 / Day 78 (Phase G — True DAG Traversal, Semantic i18n & Costing):
Converts standard OpenTelemetry (OTLP/HTTP) and OpenInference JSON payloads into
canonical AgentLens RunTrace, AgentStep, and TraceSpan models, with in-flight
out-of-order & multi-batch span re-assembly (`OTLPSpanAggregator`).

Standards Supported:
  - OpenTelemetry Traces v1 OTLP JSON (resourceSpans -> scopeSpans -> spans)
  - OpenInference Semantic Conventions:
      openinference.span.kind (AGENT, TOOL, CHAIN, LLM, ROUTER, RETRIEVER)
      input.value / output.value
      llm.model_name / gen_ai.request.model
      llm.token_count.prompt / completion / total
      tool.name / tool.parameters / tool.output
      iteration.index / openinference.iteration_index
      exception.message / error.message
  - Day 78 In-Flight Span Stitching:
      * Thread-safe buffer keyed by (tenant_id, trace_id)
      * Idempotent deduplication by spanId across retried/partitioned HTTP batches
      * Kahn topological + timestamp re-ordering for out-of-order span arrival
      * True multi-parent DAG parent_step reconstruction (parallel forks & joins)
      * Configurable inactivity buffer timeout (`buffer_timeout_sec`)
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from capture.handoff import HandoffCapture
from config import config_loader
from schema.models import (
    AgentStep,
    RunTrace,
    StepStatus,
    TokenUsage,
)
from schema.span import SpanType, TraceSpan

logger = logging.getLogger("agentlens.normalizer.otlp")

DEFAULT_OTLP_BUFFER_TIMEOUT_SEC = 2.0
DEFAULT_OTLP_MAX_BUFFERED_TRACES = 1000


def _safe_serialize(obj: Any) -> str:
    """Serialize an object to JSON string with fallback."""
    if obj is None:
        return ""
    if isinstance(obj, str):
        return obj
    try:
        return json.dumps(obj, default=str)
    except Exception:
        return str(obj)


def _parse_attr_value(val: Any) -> Any:
    """Parse OTLP AnyValue protobuf-as-JSON or direct primitive."""
    if isinstance(val, dict):
        if "stringValue" in val:
            return val["stringValue"]
        if "intValue" in val:
            try:
                return int(val["intValue"])
            except Exception:
                return val["intValue"]
        if "doubleValue" in val:
            return float(val["doubleValue"])
        if "boolValue" in val:
            return bool(val["boolValue"])
        if "arrayValue" in val:
            values = val["arrayValue"].get("values", [])
            return [_parse_attr_value(v) for v in values]
        if "kvlistValue" in val:
            kvs = val["kvlistValue"].get("values", [])
            return {kv.get("key", ""): _parse_attr_value(kv.get("value")) for kv in kvs}
        if len(val) == 1:
            return next(iter(val.values()))
    return val


def _extract_attributes(raw_attrs: Any) -> dict[str, Any]:
    """Normalize OTLP attributes (list of {key, value} or flat dict) into a dict."""
    if not raw_attrs:
        return {}
    if isinstance(raw_attrs, dict):
        return {str(k): _parse_attr_value(v) for k, v in raw_attrs.items()}
    if isinstance(raw_attrs, list):
        res: dict[str, Any] = {}
        for item in raw_attrs:
            if isinstance(item, dict):
                k = item.get("key")
                if k:
                    res[str(k)] = _parse_attr_value(item.get("value"))
        return res
    return {}


def _nano_to_datetime(nano_val: Any) -> datetime:
    """Convert nanoseconds to UTC datetime."""
    if not nano_val:
        return datetime.now(UTC)
    try:
        nano_int = int(nano_val)
        sec = nano_int / 1_000_000_000.0
        return datetime.fromtimestamp(sec, tz=UTC)
    except Exception:
        return datetime.now(UTC)


def _calc_latency_ms(start_nano: Any, end_nano: Any) -> float:
    """Calculate latency in milliseconds from OTLP timestamps."""
    try:
        s = int(start_nano)
        e = int(end_nano)
        if e >= s:
            return max(0.01, (e - s) / 1_000_000.0)
    except Exception:
        pass
    return 1.0


def _map_span_type(kind_attr: str | None, span_name: str, attrs: dict[str, Any]) -> SpanType:
    """Map OpenInference / OTLP attributes to AgentLens SpanType."""
    if kind_attr:
        k = kind_attr.strip().upper()
        if k in ("AGENT", "AGENT_SPAN"):
            return SpanType.AGENT
        if k in ("TOOL", "FUNCTION", "RETRIEVER", "EMBEDDING", "RERANKER"):
            return SpanType.TOOL
        if k in ("LLM", "CHAT_MODEL", "COMPLETION"):
            return SpanType.LLM
        if k in ("ROUTER", "CONDITION", "BRANCH"):
            return SpanType.ROUTER
        if k in ("CHAIN", "WORKFLOW", "GRAPH"):
            return SpanType.CHAIN

    # Attribute-based inference
    if "tool.name" in attrs or "tool_name" in attrs:
        return SpanType.TOOL
    if (
        "llm.model_name" in attrs
        or "llm.token_count.prompt" in attrs
        or "llm.token_count.total" in attrs
    ):
        return SpanType.LLM
    if "router.branch" in attrs or "route" in span_name.lower():
        return SpanType.ROUTER

    # Name-based heuristic
    low_name = span_name.lower()
    if any(kw in low_name for kw in ("tool", "search", "fetch", "query", "exec")):
        return SpanType.TOOL
    if any(kw in low_name for kw in ("llm", "gpt", "claude", "gemini", "chat")):
        return SpanType.LLM

    return SpanType.AGENT


def _parse_parent_span_ids(span: TraceSpan) -> list[str]:
    """Return all parent span IDs (supports single parent, comma-separated, and attributes.parent_span_ids)."""
    parents: list[str] = []
    if span.parent_span_id:
        for p in str(span.parent_span_id).split(","):
            p_s = p.strip()
            if p_s and p_s not in parents:
                parents.append(p_s)
    extra = (span.attributes or {}).get("parent_span_ids")
    if isinstance(extra, (list, tuple)):
        for ep in extra:
            ep_s = str(ep).strip()
            if ep_s and ep_s not in parents:
                parents.append(ep_s)
    return parents


def _extract_model_from_attrs(attrs: dict[str, Any]) -> str:
    """Extract LLM model identifier from OpenInference / GenAI span attributes."""
    for key in (
        "llm.model_name",
        "gen_ai.request.model",
        "gen_ai.response.model",
        "model_name",
        "model",
    ):
        val = attrs.get(key)
        if val:
            return str(val).strip()
    return ""


def _topological_sort_spans(
    spans: list[TraceSpan],
    start_nanos: dict[str, int],
) -> list[TraceSpan]:
    """
    Order spans topologically (parents strictly before children) using Kahn's algorithm,
    tie-breaking ready spans deterministically by start timestamp and arrival index.
    Handles out-of-order span delivery cleanly and falls back safely if cyclic.
    """
    if len(spans) <= 1:
        return list(spans)

    span_by_id: dict[str, TraceSpan] = {s.span_id: s for s in spans}
    arrival_idx: dict[str, int] = {s.span_id: i for i, s in enumerate(spans)}
    adj: dict[str, list[str]] = {s.span_id: [] for s in spans}
    in_degree: dict[str, int] = {s.span_id: 0 for s in spans}

    for s in spans:
        for pid in _parse_parent_span_ids(s):
            if pid in span_by_id and pid != s.span_id:
                adj[pid].append(s.span_id)
                in_degree[s.span_id] += 1

    def _sort_key(sid: str) -> tuple[int, int, int]:
        sn = start_nanos.get(sid, 0)
        it = span_by_id[sid].iteration_index
        return (sn if sn > 0 else 10**19, it, arrival_idx[sid])

    ready = sorted((sid for sid, deg in in_degree.items() if deg == 0), key=_sort_key)
    queue: deque[str] = deque(ready)
    ordered_ids: list[str] = []
    visited: set[str] = set()

    while queue:
        curr = queue.popleft()
        if curr in visited:
            continue
        visited.add(curr)
        ordered_ids.append(curr)

        newly_ready: list[str] = []
        for nxt in adj[curr]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0 and nxt not in visited:
                newly_ready.append(nxt)
        if newly_ready:
            merged = sorted(list(queue) + newly_ready, key=_sort_key)
            queue = deque(merged)

    # Append any remaining spans (e.g. from static cycles) in timestamp/arrival order
    if len(ordered_ids) < len(spans):
        remaining = sorted((s.span_id for s in spans if s.span_id not in visited), key=_sort_key)
        ordered_ids.extend(remaining)

    return [span_by_id[sid] for sid in ordered_ids]


class OTLPNormalizer:
    """
    Normalizes OpenTelemetry / OpenInference JSON trace payloads into AgentLens RunTrace models.
    Supports out-of-order span arrival, span deduplication, and multi-parent DAG stitching.
    """

    @staticmethod
    def extract_raw_spans_by_trace(
        payload: dict[str, Any],
    ) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]]]:
        """Extract raw spans and merged resource attributes grouped by traceId."""
        resource_spans = payload.get("resourceSpans", [])
        if not resource_spans and "spans" in payload:
            resource_spans = [{"scopeSpans": [{"spans": payload["spans"]}]}]

        traces_by_id: dict[str, list[dict[str, Any]]] = {}
        resource_attrs_by_trace: dict[str, dict[str, Any]] = {}

        for r_span in resource_spans:
            r_attrs = _extract_attributes((r_span.get("resource") or {}).get("attributes"))
            for s_span in r_span.get("scopeSpans", []):
                for span in s_span.get("spans", []):
                    trace_id = str(span.get("traceId") or f"trace_{uuid4().hex[:8]}")
                    traces_by_id.setdefault(trace_id, []).append(span)
                    merged = resource_attrs_by_trace.setdefault(trace_id, {})
                    for k, v in r_attrs.items():
                        if k not in merged or not merged[k]:
                            merged[k] = v

        return traces_by_id, resource_attrs_by_trace

    def normalize_otlp_payload(self, payload: dict[str, Any]) -> list[RunTrace]:
        """
        Parse a full OTLP JSON payload (with resourceSpans -> scopeSpans -> spans)
        and construct canonical RunTrace objects.
        """
        traces_by_id, resource_attrs_by_trace = self.extract_raw_spans_by_trace(payload)

        run_traces: list[RunTrace] = []
        for trace_id, raw_spans in traces_by_id.items():
            r_attrs = resource_attrs_by_trace.get(trace_id, {})
            run_trace = self._build_run_trace(trace_id, raw_spans, r_attrs)
            run_traces.append(run_trace)

        return run_traces

    @staticmethod
    def _deduplicate_raw_spans(raw_spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Deduplicate raw spans by spanId while preserving first-seen order and merging attributes."""
        deduped: dict[str, dict[str, Any]] = {}
        order: list[str] = []
        for raw in raw_spans:
            s_id = str(raw.get("spanId") or f"span_{uuid4().hex[:8]}")
            if s_id not in deduped:
                deduped[s_id] = dict(raw)
                deduped[s_id]["spanId"] = s_id
                order.append(s_id)
            else:
                existing = deduped[s_id]
                # Merge attributes and update non-empty fields from newer delivery
                existing_attrs = _extract_attributes(existing.get("attributes"))
                new_attrs = _extract_attributes(raw.get("attributes"))
                existing_attrs.update(new_attrs)
                merged = dict(existing)
                for key, val in raw.items():
                    if key == "attributes":
                        continue
                    if val is not None and val != "":
                        merged[key] = val
                merged["attributes"] = existing_attrs
                deduped[s_id] = merged
        return [deduped[sid] for sid in order]

    def _build_run_trace(
        self,
        trace_id: str,
        raw_spans: list[dict[str, Any]],
        resource_attrs: dict[str, Any],
        tenant_id: str = "default",
        org_id: str = "default",
    ) -> RunTrace:
        """Construct one RunTrace from raw OTLP spans (supports out-of-order & multi-batch spans)."""
        deduped_raw = self._deduplicate_raw_spans(raw_spans)

        # 1. Resolve workflow name
        workflow = (
            resource_attrs.get("service.name")
            or resource_attrs.get("service.namespace")
            or "otlp_workflow"
        )

        # 2. Convert all raw spans into TraceSpan objects
        raw_converted_spans: list[TraceSpan] = []
        start_nanos: dict[str, int] = {}

        min_start_nano: int | None = None
        max_end_nano: int | None = None
        has_trace_error = False

        for raw in deduped_raw:
            s_id = str(raw.get("spanId") or f"span_{uuid4().hex[:8]}")
            p_id = raw.get("parentSpanId")
            p_span_id = str(p_id) if p_id else None
            name = str(raw.get("name") or "step")

            attrs = _extract_attributes(raw.get("attributes"))

            start_nano = raw.get("startTimeUnixNano", 0)
            end_nano = raw.get("endTimeUnixNano", 0)

            s_nano_int = 0
            try:
                s_nano_int = int(start_nano)
                if s_nano_int > 0 and (min_start_nano is None or s_nano_int < min_start_nano):
                    min_start_nano = s_nano_int
            except Exception:
                pass
            start_nanos[s_id] = s_nano_int

            try:
                e_nano = int(end_nano)
                if e_nano > 0 and (max_end_nano is None or e_nano > max_end_nano):
                    max_end_nano = e_nano
            except Exception:
                pass

            lat_ms = _calc_latency_ms(start_nano, end_nano)

            kind_val = attrs.get("openinference.span.kind")
            span_type = _map_span_type(str(kind_val) if kind_val else None, name, attrs)

            iter_idx = int(
                attrs.get("iteration.index") or attrs.get("openinference.iteration_index") or 0
            )

            p_tok = int(
                attrs.get("llm.token_count.prompt") or attrs.get("llm.token_count.input") or 0
            )
            c_tok = int(
                attrs.get("llm.token_count.completion") or attrs.get("llm.token_count.output") or 0
            )
            t_tok = int(attrs.get("llm.token_count.total") or (p_tok + c_tok))
            tokens = TokenUsage(prompt=p_tok, completion=c_tok, total=t_tok)

            status_obj = raw.get("status") or {}
            status_code = status_obj.get("code")
            status_msg = status_obj.get("message")
            err_msg = attrs.get("error.message") or attrs.get("exception.message") or status_msg

            is_error = status_code == 2 or bool(err_msg)
            if is_error:
                has_trace_error = True

            span_status = StepStatus.ERROR if is_error else StepStatus.SUCCESS

            inp = (
                attrs.get("input.value")
                or attrs.get("tool.parameters")
                or attrs.get("tool.input")
                or ""
            )
            out = attrs.get("output.value") or attrs.get("tool.output") or ""

            trace_span = TraceSpan(
                span_id=s_id,
                trace_id=trace_id,
                tenant_id=tenant_id,
                org_id=org_id,
                parent_span_id=p_span_id,
                name=name,
                span_type=span_type,
                iteration_index=iter_idx,
                start_time=_nano_to_datetime(start_nano),
                end_time=_nano_to_datetime(end_nano) if end_nano else None,
                latency_ms=lat_ms,
                status=span_status,
                error=str(err_msg) if err_msg else None,
                input=_safe_serialize(inp),
                output=_safe_serialize(out),
                tokens=tokens,
                attributes=attrs,
            )
            raw_converted_spans.append(trace_span)

        # 3. Topologically sort spans so out-of-order arrivals reconstruct a coherent DAG
        converted_spans = _topological_sort_spans(raw_converted_spans, start_nanos)
        spans_by_id: dict[str, TraceSpan] = {s.span_id: s for s in converted_spans}
        child_spans_by_parent: dict[str, list[TraceSpan]] = {}
        for ts in converted_spans:
            for pid in _parse_parent_span_ids(ts):
                child_spans_by_parent.setdefault(pid, []).append(ts)

        # 4. Reconstruct AgentSteps from topologically ordered spans
        agent_steps: list[AgentStep] = []
        agent_spans = [s for s in converted_spans if s.span_type == SpanType.AGENT]

        if not agent_spans:
            agent_spans = [
                s for s in converted_spans if s.span_type not in (SpanType.TOOL, SpanType.LLM)
            ]
        if not agent_spans:
            agent_spans = converted_spans

        span_id_to_step_num: dict[str, int] = {
            a_span.span_id: idx for idx, a_span in enumerate(agent_spans, start=1)
        }

        def _resolve_ancestor_step_nums(span: TraceSpan) -> list[int]:
            """Walk up parent_span_id links to find nearest ancestor agent step number(s)."""
            found: list[int] = []
            visited_anc: set[str] = {span.span_id}
            queue: deque[str] = deque(_parse_parent_span_ids(span))
            while queue:
                pid = queue.popleft()
                if pid in visited_anc:
                    continue
                visited_anc.add(pid)
                if pid in span_id_to_step_num:
                    s_num = span_id_to_step_num[pid]
                    if s_num not in found:
                        found.append(s_num)
                elif pid in spans_by_id:
                    for gp in _parse_parent_span_ids(spans_by_id[pid]):
                        if gp not in visited_anc:
                            queue.append(gp)
            return sorted(found)

        last_state: dict[str, Any] = {}

        for idx, a_span in enumerate(agent_spans, start=1):
            child_spans = child_spans_by_parent.get(a_span.span_id, [])
            tool_spans = [cs for cs in child_spans if cs.span_type == SpanType.TOOL]
            llm_spans = [cs for cs in child_spans if cs.span_type == SpanType.LLM]

            tool_calls = [
                {
                    "name": ts.name,
                    "input": ts.input,
                    "output": ts.output,
                    "latency_ms": ts.latency_ms,
                    **({"error": ts.error} if ts.error else {}),
                }
                for ts in tool_spans
            ]

            total_p = a_span.tokens.prompt + sum(ls.tokens.prompt for ls in llm_spans)
            total_c = a_span.tokens.completion + sum(ls.tokens.completion for ls in llm_spans)
            total_t = a_span.tokens.total + sum(ls.tokens.total for ls in llm_spans)
            step_tokens = TokenUsage(prompt=total_p, completion=total_c, total=total_t)

            # Resolve model metadata from agent span or its child LLM span
            step_model = _extract_model_from_attrs(a_span.attributes)
            if not step_model:
                for ls in llm_spans:
                    step_model = _extract_model_from_attrs(ls.attributes)
                    if step_model:
                        break

            input_dict = self._parse_state_dict(a_span.input)
            output_dict = self._parse_state_dict(a_span.output)

            capture = HandoffCapture(input_state=input_dict if input_dict else last_state)
            capture.record_agent_return(output_dict)
            in_s, filt_s, out_s, diff = capture.finalize()
            last_state = output_dict

            prompt = f"OTLP Span: {a_span.name} (iteration {a_span.iteration_index})"
            if diff.summary():
                prompt = f"{prompt} | {diff.summary()}"

            ancestor_steps = _resolve_ancestor_step_nums(a_span)
            if ancestor_steps:
                parent_step_str: str | None = ",".join(str(n) for n in ancestor_steps)
            else:
                parent_step_str = str(idx - 1) if (idx > 1 and not a_span.parent_span_id) else None

            step = AgentStep(
                run_id=trace_id,
                tenant_id=tenant_id,
                org_id=org_id,
                step=idx,
                agent=a_span.name,
                status=a_span.status,
                input=a_span.input,
                output=a_span.output,
                prompt=prompt,
                model=step_model,
                error=a_span.error,
                timestamp=a_span.start_time,
                latency_ms=a_span.latency_ms,
                tokens=step_tokens,
                tool_calls=tool_calls,
                parent_step=parent_step_str,
                iteration_index=a_span.iteration_index,
            )

            step.handoff.input_state = in_s
            step.handoff.filtered_state = filt_s
            step.handoff.output_state = out_s

            agent_steps.append(step)

        total_latency = sum(s.latency_ms for s in agent_steps)
        if min_start_nano and max_end_nano and max_end_nano >= min_start_nano:
            total_latency = (max_end_nano - min_start_nano) / 1_000_000.0

        total_tokens = sum(s.tokens.total for s in agent_steps)

        return RunTrace(
            run_id=trace_id,
            workflow=workflow,
            tenant_id=tenant_id,
            org_id=org_id,
            status=StepStatus.FAILURE if has_trace_error else StepStatus.SUCCESS,
            timestamp=_nano_to_datetime(min_start_nano),
            total_latency_ms=total_latency,
            total_tokens=total_tokens,
            steps=agent_steps,
            spans=converted_spans,
        )

    @staticmethod
    def _parse_state_dict(val: str | Any) -> dict[str, Any]:
        """Attempt to parse string payload into dictionary for HandoffCapture."""
        if isinstance(val, dict):
            return val
        if not val or not isinstance(val, str):
            return {}
        trimmed = val.strip()
        if trimmed.startswith("{") and trimmed.endswith("}"):
            try:
                parsed = json.loads(trimmed)
                return parsed if isinstance(parsed, dict) else {"value": parsed}
            except Exception:
                pass
        return {"value": val}


# ─────────────────────────────────────────────────────────────────────────────
# Day 78: In-Flight OTLP Trace Aggregator & Span Stitching Buffer
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class _BufferedTrace:
    """In-flight span accumulator for a single (tenant_id, trace_id) pair."""

    trace_id: str
    tenant_id: str = "default"
    org_id: str = "default"
    raw_spans: list[dict[str, Any]] = field(default_factory=list)
    resource_attrs: dict[str, Any] = field(default_factory=dict)
    first_seen_monotonic: float = field(default_factory=time.monotonic)
    last_updated_monotonic: float = field(default_factory=time.monotonic)
    batch_count: int = 0


class OTLPSpanAggregator:
    """
    Thread-safe in-flight OTLP span aggregator buffer (Day 78).
    Accumulates partitioned or out-of-order OTLP span batches keyed by `(tenant_id, trace_id)`,
    deduplicates spans by `spanId`, and stitches them into a single coherent DAG `RunTrace`
    upon explicit flush or inactivity timeout (`buffer_timeout_sec`).
    """

    def __init__(
        self,
        buffer_timeout_sec: float | None = None,
        max_buffered_traces: int | None = None,
        normalizer: OTLPNormalizer | None = None,
    ) -> None:
        otlp_cfg = config_loader.get("otlp", None, {}) or {}
        if not isinstance(otlp_cfg, dict):
            otlp_cfg = {}

        self.buffer_timeout_sec: float = (
            float(buffer_timeout_sec)
            if buffer_timeout_sec is not None
            else float(otlp_cfg.get("buffer_timeout_sec", DEFAULT_OTLP_BUFFER_TIMEOUT_SEC))
        )
        self.max_buffered_traces: int = (
            int(max_buffered_traces)
            if max_buffered_traces is not None
            else int(otlp_cfg.get("max_buffered_traces", DEFAULT_OTLP_MAX_BUFFERED_TRACES))
        )
        self.normalizer: OTLPNormalizer = normalizer or OTLPNormalizer()
        self._lock = threading.RLock()
        self._buffers: dict[tuple[str, str], _BufferedTrace] = {}
        self._total_stitched_traces: int = 0
        self._total_buffered_batches: int = 0

    def add_payload(
        self,
        payload: dict[str, Any],
        *,
        tenant_id: str = "default",
        org_id: str = "default",
        now: float | None = None,
    ) -> list[str]:
        """
        Ingest an OTLP JSON payload batch into the in-flight buffer without finalizing yet.
        Returns the list of `trace_id`s updated by this batch.
        """
        ts_now = time.monotonic() if now is None else now
        traces_by_id, resource_attrs_by_trace = self.normalizer.extract_raw_spans_by_trace(payload)
        touched: list[str] = []

        with self._lock:
            self._total_buffered_batches += 1
            for trace_id, spans in traces_by_id.items():
                key = (tenant_id, trace_id)
                if key not in self._buffers:
                    if len(self._buffers) >= self.max_buffered_traces:
                        # Evict oldest stale entry to bound memory
                        oldest_key = min(
                            self._buffers,
                            key=lambda k: self._buffers[k].last_updated_monotonic,
                        )
                        self._buffers.pop(oldest_key, None)

                    self._buffers[key] = _BufferedTrace(
                        trace_id=trace_id,
                        tenant_id=tenant_id,
                        org_id=org_id,
                        first_seen_monotonic=ts_now,
                        last_updated_monotonic=ts_now,
                    )

                buf = self._buffers[key]
                buf.raw_spans.extend(spans)
                r_attrs = resource_attrs_by_trace.get(trace_id, {})
                for k, v in r_attrs.items():
                    if k not in buf.resource_attrs or not buf.resource_attrs[k]:
                        buf.resource_attrs[k] = v
                buf.last_updated_monotonic = ts_now
                buf.batch_count += 1
                touched.append(trace_id)

        return touched

    def has_trace(self, trace_id: str, tenant_id: str = "default") -> bool:
        """Return True if `trace_id` currently has buffered spans awaiting stitching."""
        with self._lock:
            return (tenant_id, trace_id) in self._buffers

    def flush_trace(
        self,
        trace_id: str,
        *,
        tenant_id: str = "default",
    ) -> RunTrace | None:
        """Remove a buffered trace and stitch all its accumulated spans into a RunTrace DAG."""
        with self._lock:
            buf = self._buffers.pop((tenant_id, trace_id), None)
            if buf is None:
                return None
            self._total_stitched_traces += 1

        return self.normalizer._build_run_trace(
            trace_id=buf.trace_id,
            raw_spans=buf.raw_spans,
            resource_attrs=buf.resource_attrs,
            tenant_id=buf.tenant_id,
            org_id=buf.org_id,
        )

    def flush_expired(self, now: float | None = None) -> list[RunTrace]:
        """Flush and stitch all buffered traces whose inactivity exceeded `buffer_timeout_sec`."""
        ts_now = time.monotonic() if now is None else now
        expired_bufs: list[_BufferedTrace] = []

        with self._lock:
            expired_keys = [
                k
                for k, buf in self._buffers.items()
                if (ts_now - buf.last_updated_monotonic) >= self.buffer_timeout_sec
            ]
            for k in expired_keys:
                expired_bufs.append(self._buffers.pop(k))
            self._total_stitched_traces += len(expired_bufs)

        return [
            self.normalizer._build_run_trace(
                trace_id=b.trace_id,
                raw_spans=b.raw_spans,
                resource_attrs=b.resource_attrs,
                tenant_id=b.tenant_id,
                org_id=b.org_id,
            )
            for b in expired_bufs
        ]

    def flush_all(self, tenant_id: str | None = None) -> list[RunTrace]:
        """Flush and stitch all buffered traces (optionally filtered to a single tenant)."""
        flushed_bufs: list[_BufferedTrace] = []
        with self._lock:
            target_keys = [k for k in self._buffers if tenant_id is None or k[0] == tenant_id]
            for k in target_keys:
                flushed_bufs.append(self._buffers.pop(k))
            self._total_stitched_traces += len(flushed_bufs)

        return [
            self.normalizer._build_run_trace(
                trace_id=b.trace_id,
                raw_spans=b.raw_spans,
                resource_attrs=b.resource_attrs,
                tenant_id=b.tenant_id,
                org_id=b.org_id,
            )
            for b in flushed_bufs
        ]

    def pending_trace_count(self) -> int:
        """Number of in-flight traces currently buffered."""
        with self._lock:
            return len(self._buffers)

    def pending_span_count(self, trace_id: str | None = None, tenant_id: str = "default") -> int:
        """Number of raw buffered spans (for a specific trace or total across all buffered traces)."""
        with self._lock:
            if trace_id is not None:
                buf = self._buffers.get((tenant_id, trace_id))
                return len(buf.raw_spans) if buf else 0
            return sum(len(b.raw_spans) for b in self._buffers.values())

    def stats(self) -> dict[str, Any]:
        """Return diagnostic metrics for the OTLP span aggregator."""
        with self._lock:
            return {
                "pending_traces": len(self._buffers),
                "pending_spans": sum(len(b.raw_spans) for b in self._buffers.values()),
                "buffer_timeout_sec": self.buffer_timeout_sec,
                "max_buffered_traces": self.max_buffered_traces,
                "total_stitched_traces": self._total_stitched_traces,
                "total_buffered_batches": self._total_buffered_batches,
            }

    def clear(self) -> None:
        """Clear all buffered in-flight traces (used for test isolation)."""
        with self._lock:
            self._buffers.clear()


_GLOBAL_AGGREGATOR: OTLPSpanAggregator | None = None
_AGGREGATOR_LOCK = threading.Lock()


def get_otlp_aggregator() -> OTLPSpanAggregator:
    """Return the process-wide OTLPSpanAggregator singleton."""
    global _GLOBAL_AGGREGATOR
    with _AGGREGATOR_LOCK:
        if _GLOBAL_AGGREGATOR is None:
            _GLOBAL_AGGREGATOR = OTLPSpanAggregator()
        return _GLOBAL_AGGREGATOR


def reset_otlp_aggregator(buffer_timeout_sec: float | None = None) -> OTLPSpanAggregator:
    """Reset the global OTLPSpanAggregator (primarily for testing)."""
    global _GLOBAL_AGGREGATOR
    with _AGGREGATOR_LOCK:
        _GLOBAL_AGGREGATOR = OTLPSpanAggregator(buffer_timeout_sec=buffer_timeout_sec)
        return _GLOBAL_AGGREGATOR
