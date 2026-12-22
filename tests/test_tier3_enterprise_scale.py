"""
tests/test_tier3_enterprise_scale.py — Tier 3 Multi-Provider LLM, Distributed OTLP, CLI & Deploy Tests
=======================================================================================================
Verifies all four Tier 3 pillars:
  1. Pluggable Multi-Provider LLM Factory (Groq, OpenAI/vLLM, Anthropic, Ollama, auto, /health)
  2. Distributed OTLP Span Aggregator (multi-pod stitching via SQLite, PostgreSQL, and Redis)
  3. Unified Enterprise CLI (`evaluate` + CI `--fail-on`, `keys`, `doctor`, `db`, `version`)
  4. Production Docker, Kubernetes, and Prometheus SRE Alert Manifests under `deploy/`
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import BaseModel

from agentlens.cli import main as cli_main
from config.llm_provider import (
    AnthropicChatClient,
    OllamaChatClient,
    OpenAICompatibleChatClient,
    build_chat_model,
    check_llm_provider_health,
    resolve_llm_provider,
)
from normalizer.otlp_normalizer import (
    OTLPSpanAggregator,
    RedisOTLPBufferStore,
    SQLOTLPBufferStore,
)
from schema.models import AgentStep, RunTrace, StepStatus
from storage.db import DatabaseManager
from storage.postgres_adapter import PostgreSQLStorageAdapter

ROOT = Path(__file__).resolve().parent.parent


class _MockHTTPResponse:
    def __init__(self, payload: dict[str, Any], status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> dict[str, Any]:
        return self._payload


class _FakeRedis:
    def __init__(self) -> None:
        self._kv: dict[str, str] = {}

    def get(self, key: str) -> str | None:
        return self._kv.get(key)

    def setex(self, key: str, ttl: int, value: str) -> bool:
        self._kv[key] = value
        return True

    def keys(self, pattern: str) -> list[str]:
        prefix = pattern.rstrip("*")
        return [k for k in self._kv if k.startswith(prefix)]

    def delete(self, *keys: str) -> int:
        n = 0
        for k in keys:
            if k in self._kv:
                del self._kv[k]
                n += 1
        return n


class _DemoSchema(BaseModel):
    verdict: str
    score: int


# ─────────────────────────────────────────────────────────────────────────────
# 1. Pluggable Multi-Provider LLM Factory
# ─────────────────────────────────────────────────────────────────────────────


def test_multi_provider_llm_factory_openai_anthropic_ollama_and_structured_output() -> None:
    """Verify OpenAI-compatible, Anthropic, and Ollama clients + structured Pydantic output."""
    calls: list[tuple[str, dict[str, Any], dict[str, str]]] = []

    class _MockClient:
        def post(
            self,
            url: str,
            *,
            json: dict[str, Any],
            headers: dict[str, str],
            timeout: float,
        ) -> _MockHTTPResponse:
            calls.append((url, json, headers))
            if url.endswith("/chat/completions"):
                return _MockHTTPResponse(
                    {
                        "model": json["model"],
                        "choices": [{"message": {"content": '{"verdict": "PASS", "score": 98}'}}],
                        "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
                    }
                )
            if url.endswith("/messages"):
                return _MockHTTPResponse(
                    {
                        "model": json["model"],
                        "content": [{"type": "text", "text": "Anthropic root cause prose."}],
                        "usage": {"input_tokens": 15, "output_tokens": 10},
                    }
                )
            if url.endswith("/api/chat"):
                return _MockHTTPResponse(
                    {
                        "model": json["model"],
                        "message": {"role": "assistant", "content": "Ollama local summary."},
                        "prompt_eval_count": 11,
                        "eval_count": 9,
                    }
                )
            raise AssertionError(f"Unexpected URL {url}")

    mock_http = _MockClient()

    # 1. OpenAI-compatible custom endpoint (e.g. vLLM / OpenRouter / Azure) + structured output
    oai = build_chat_model(
        "gpt-4o-mini",
        provider="openai",
        api_key="sk-test-123",
        base_url="https://vllm.internal/v1",
        http_client=mock_http,
    )
    assert isinstance(oai, OpenAICompatibleChatClient)
    structured = oai.with_structured_output(_DemoSchema).invoke(
        [{"role": "user", "content": "check"}]
    )
    assert isinstance(structured, _DemoSchema)
    assert structured.verdict == "PASS" and structured.score == 98
    assert calls[0][0] == "https://vllm.internal/v1/chat/completions"
    assert calls[0][2]["Authorization"] == "Bearer sk-test-123"

    # 2. Anthropic Messages API
    ant = build_chat_model(
        "claude-3-5-sonnet-20241022",
        provider="anthropic",
        api_key="sk-ant-test",
        http_client=mock_http,
    )
    assert isinstance(ant, AnthropicChatClient)
    ant_resp = ant.invoke(
        [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Explain failure."},
        ]
    )
    assert ant_resp.content == "Anthropic root cause prose."
    assert ant_resp.response_metadata["token_usage"]["total_tokens"] == 25
    assert calls[1][1]["system"] == "Be concise."
    assert calls[1][2]["x-api-key"] == "sk-ant-test"

    # 3. Ollama local server (no API key required, strips `ollama/` prefix)
    oll = build_chat_model(
        "ollama/llama3.1",
        provider="ollama",
        base_url="http://127.0.0.1:11434",
        http_client=mock_http,
    )
    assert isinstance(oll, OllamaChatClient)
    oll_resp = oll.invoke([{"role": "user", "content": "Summarize"}])
    assert oll_resp.content == "Ollama local summary."
    assert oll_resp.response_metadata["token_usage"]["total_tokens"] == 20
    assert calls[2][1]["model"] == "llama3.1"


def test_llm_provider_auto_resolution_and_health(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify auto provider detection and non-token-burning health readiness check."""
    assert resolve_llm_provider("local") == "ollama"
    assert resolve_llm_provider("auto", model_name="claude-3-7-sonnet") == "anthropic"
    assert resolve_llm_provider("auto", model_name="ollama/mistral") == "ollama"

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-auto-test")
    assert resolve_llm_provider("auto", model_name="gpt-4o") == "openai"

    monkeypatch.setenv("AGENTLENS_LLM_PROVIDER", "ollama")
    health = check_llm_provider_health()
    assert health["status"] == "reachable"
    assert health["provider"] == "ollama"

    monkeypatch.setenv("AGENTLENS_FORCE_LLM_UNREACHABLE", "1")
    assert check_llm_provider_health()["status"] == "unreachable"


# ─────────────────────────────────────────────────────────────────────────────
# 2. Distributed OTLP Span Aggregator (Multi-Pod SQL & Redis Stitching)
# ─────────────────────────────────────────────────────────────────────────────


def _otlp_single_span_payload(
    *,
    trace_id: str,
    span_id: str,
    parent_span_id: str | None,
    name: str,
    start_ns: int,
    end_ns: int,
) -> dict[str, Any]:
    span: dict[str, Any] = {
        "traceId": trace_id,
        "spanId": span_id,
        "name": name,
        "startTimeUnixNano": str(start_ns),
        "endTimeUnixNano": str(end_ns),
        "attributes": [
            {"key": "openinference.span.kind", "value": {"stringValue": "AGENT"}},
            {"key": "input.value", "value": {"stringValue": f"in-{name}"}},
            {"key": "output.value", "value": {"stringValue": f"out-{name}"}},
        ],
    }
    if parent_span_id:
        span["parentSpanId"] = parent_span_id
    return {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [{"key": "service.name", "value": {"stringValue": "k8s_flow"}}]
                },
                "scopeSpans": [{"spans": [span]}],
            }
        ]
    }


def test_distributed_otlp_stitching_across_pods_sql_and_redis(tmp_path: Path) -> None:
    """Out-of-order spans arriving on different pods stitch cleanly via SQLite, Postgres, & Redis."""
    trace_id = "aa11bb22cc33dd44ee55ff6677889900"
    child_payload = _otlp_single_span_payload(
        trace_id=trace_id,
        span_id="span_child_02",
        parent_span_id="span_root_01",
        name="writer",
        start_ns=1_700_000_002_000_000_000,
        end_ns=1_700_000_003_000_000_000,
    )
    root_payload = _otlp_single_span_payload(
        trace_id=trace_id,
        span_id="span_root_01",
        parent_span_id=None,
        name="researcher",
        start_ns=1_700_000_000_000_000_000,
        end_ns=1_700_000_001_000_000_000,
    )

    # A. SQLite shared store across two independent aggregator instances (Pod 1 & Pod 2)
    db = DatabaseManager(tmp_path / "otlp_shared.db")
    db.initialize()
    pod1_sql = OTLPSpanAggregator(buffer_timeout_sec=5.0, store=SQLOTLPBufferStore(db=db))
    pod2_sql = OTLPSpanAggregator(buffer_timeout_sec=5.0, store=SQLOTLPBufferStore(db=db))

    pod1_sql.add_payload(child_payload, tenant_id="tenant_k8s", now=1000.0)
    assert pod2_sql.has_trace(trace_id, tenant_id="tenant_k8s") is True
    assert pod2_sql.pending_span_count(trace_id, tenant_id="tenant_k8s") == 1

    pod2_sql.add_payload(root_payload, tenant_id="tenant_k8s", now=1001.0)
    stitched = pod2_sql.flush_trace(trace_id, tenant_id="tenant_k8s")
    assert stitched is not None
    assert [s.agent for s in stitched.steps] == ["researcher", "writer"]
    assert stitched.tenant_id == "tenant_k8s"
    assert pod1_sql.pending_trace_count() == 0

    # B. PostgreSQL mock store + timeout expiration flush
    pg = PostgreSQLStorageAdapter("postgresql://u:p@localhost/db", mock_mode=True)
    pg.initialize()
    pod1_pg = OTLPSpanAggregator(buffer_timeout_sec=2.0, store=SQLOTLPBufferStore(db=pg))
    pod2_pg = OTLPSpanAggregator(buffer_timeout_sec=2.0, store=SQLOTLPBufferStore(db=pg))
    pod1_pg.add_payload(child_payload, tenant_id="tenant_pg", now=500.0)
    pod2_pg.add_payload(root_payload, tenant_id="tenant_pg", now=501.0)
    assert pod2_pg.flush_expired(now=502.0) == []
    expired = pod2_pg.flush_expired(now=505.0)
    assert len(expired) == 1
    assert [s.agent for s in expired[0].steps] == ["researcher", "writer"]

    # C. Redis shared store with strict tenant isolation
    redis_client = _FakeRedis()
    pod1_r = OTLPSpanAggregator(store=RedisOTLPBufferStore(client=redis_client))
    pod2_r = OTLPSpanAggregator(store=RedisOTLPBufferStore(client=redis_client))
    pod1_r.add_payload(child_payload, tenant_id="tenant_a", now=100.0)
    pod1_r.add_payload(root_payload, tenant_id="tenant_b", now=100.0)
    pod2_r.add_payload(root_payload, tenant_id="tenant_a", now=101.0)

    flushed_a = pod2_r.flush_all(tenant_id="tenant_a")
    assert len(flushed_a) == 1
    assert [s.agent for s in flushed_a[0].steps] == ["researcher", "writer"]
    assert pod2_r.has_trace(trace_id, tenant_id="tenant_b") is True


# ─────────────────────────────────────────────────────────────────────────────
# 3. Unified Enterprise CLI (`agentlens/cli.py`)
# ─────────────────────────────────────────────────────────────────────────────


def test_cli_evaluate_keys_doctor_db_and_version(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify CLI subcommands end-to-end including CI `--fail-on` exit codes and key rotation."""
    db_file = tmp_path / "cli_test.db"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("AGENTLENS_DB_URL", "")
    monkeypatch.setenv("AGENTLENS_ENV", "development")

    # 1. version
    assert cli_main(["version"]) == 0
    assert "AgentLens v" in capsys.readouterr().out

    # 2. db init & db rls & db cleanup
    assert cli_main(["db", "--db-path", str(db_file), "init"]) == 0
    assert "Initialized" in capsys.readouterr().out

    assert cli_main(["db", "rls"]) == 0
    rls_out = capsys.readouterr().out
    assert "ENABLE ROW LEVEL SECURITY" in rls_out
    assert "otlp_span_buffer_tenant_isolation" in rls_out

    assert cli_main(["db", "--db-path", str(db_file), "cleanup", "--dry-run"]) == 0
    assert "Would delete 0 runs" in capsys.readouterr().out

    # 3. evaluate clean P5 trace vs P1 failure trace with --fail-on
    clean_trace = RunTrace(
        run_id="cli_clean_01",
        workflow="custom_flow",
        status=StepStatus.SUCCESS,
        steps=[
            AgentStep(
                run_id="cli_clean_01",
                step=1,
                agent="worker",
                output="All checks succeeded cleanly.",
            )
        ],
    )
    clean_path = tmp_path / "clean.json"
    clean_path.write_text(clean_trace.model_dump_json(), encoding="utf-8")

    rc_clean = cli_main(["evaluate", str(clean_path), "--causal", "--json", "--fail-on", "P1,P2"])
    assert rc_clean == 0
    eval_clean = json.loads(capsys.readouterr().out)
    assert eval_clean["priority_level"] == "P5"

    bad_trace = RunTrace(
        run_id="cli_bad_01",
        workflow="custom_flow",
        status=StepStatus.SUCCESS,
        expected_output="Exact expected ground truth payload about quantum error correction.",
        steps=[
            AgentStep(
                run_id="cli_bad_01",
                step=1,
                agent="worker",
                output="Totally unrelated pancake recipe.",
            )
        ],
    )
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(bad_trace.model_dump_json(), encoding="utf-8")

    rc_bad = cli_main(["evaluate", str(bad_path), "--json", "--fail-on", "P1,P2"])
    assert rc_bad == 2
    eval_bad = json.loads(capsys.readouterr().out)
    assert eval_bad["priority_level"] == "P1"

    # 4. keys create -> list -> rotate -> revoke
    assert (
        cli_main(
            [
                "keys",
                "--db-path",
                str(db_file),
                "create",
                "--name",
                "cli-key",
                "--tenant",
                "tenant_cli",
                "--scopes",
                "runs:read,traces:write",
                "--json",
            ]
        )
        == 0
    )
    created_key = json.loads(capsys.readouterr().out)
    assert created_key["api_key"].startswith("al_live_")
    kid = created_key["key_id"]

    assert (
        cli_main(["keys", "--db-path", str(db_file), "list", "--tenant", "tenant_cli", "--json"])
        == 0
    )
    listed = json.loads(capsys.readouterr().out)
    assert len(listed) == 1 and listed[0]["key_id"] == kid and "api_key" not in listed[0]

    assert cli_main(["keys", "--db-path", str(db_file), "rotate", kid, "--json"]) == 0
    rotated = json.loads(capsys.readouterr().out)
    assert rotated["key_id"] != kid

    assert cli_main(["keys", "--db-path", str(db_file), "revoke", rotated["key_id"]]) == 0
    assert "Revoked" in capsys.readouterr().out

    # 5. doctor (healthy dev vs strict production audit failure)
    assert cli_main(["doctor", "--db-path", str(db_file), "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["storage"]["status"] == "connected"
    assert doc["healthy"] is True

    monkeypatch.setenv("AGENTLENS_ENV", "production")
    monkeypatch.delenv("AGENTLENS_JWT_SECRET", raising=False)
    rc_strict = cli_main(["doctor", "--db-path", str(db_file), "--strict", "--json"])
    assert rc_strict == 1
    doc_strict = json.loads(capsys.readouterr().out)
    assert doc_strict["healthy"] is False
    assert len(doc_strict["security_issues"]) >= 1


# ─────────────────────────────────────────────────────────────────────────────
# 4. Production Deployment & Observability Manifests (`deploy/`)
# ─────────────────────────────────────────────────────────────────────────────


def test_production_deployment_and_observability_manifests_valid() -> None:
    """Validate production Dockerfile, Docker Compose, Kubernetes manifests, and Prometheus alerts."""
    dockerfile_prod = (ROOT / "deploy" / "Dockerfile.prod").read_text(encoding="utf-8")
    assert "AS builder" in dockerfile_prod
    assert "AS runtime" in dockerfile_prod
    assert "USER agentlens" in dockerfile_prod
    assert "--strict-security" in dockerfile_prod

    compose = yaml.safe_load(
        (ROOT / "deploy" / "docker-compose.prod.yml").read_text(encoding="utf-8")
    )
    assert set(compose["services"].keys()) >= {"postgres", "redis", "agentlens", "prometheus"}
    assert (
        compose["services"]["agentlens"]["environment"]["AGENTLENS_OTLP_BUFFER_BACKEND"] == "redis"
    )

    cm = yaml.safe_load((ROOT / "deploy" / "k8s" / "configmap.yaml").read_text(encoding="utf-8"))
    assert cm["kind"] == "ConfigMap"
    assert cm["data"]["AGENTLENS_AUTH_ENABLED"] == "1"

    k8s_docs = list(
        yaml.safe_load_all(
            (ROOT / "deploy" / "k8s" / "deployment.yaml").read_text(encoding="utf-8")
        )
    )
    kinds = {d["kind"] for d in k8s_docs}
    assert kinds == {"Deployment", "Service"}
    deploy_doc = next(d for d in k8s_docs if d["kind"] == "Deployment")
    assert deploy_doc["spec"]["template"]["spec"]["securityContext"]["runAsNonRoot"] is True

    hpa = yaml.safe_load((ROOT / "deploy" / "k8s" / "hpa.yaml").read_text(encoding="utf-8"))
    assert hpa["kind"] == "HorizontalPodAutoscaler"
    assert hpa["spec"]["maxReplicas"] >= 2

    alerts = yaml.safe_load(
        (ROOT / "deploy" / "observability" / "prometheus_alerts.yml").read_text(encoding="utf-8")
    )
    rules = alerts["groups"][0]["rules"]
    alert_names = {r["alert"] for r in rules}
    assert {
        "AgentLensQueueSaturated",
        "AgentLensDroppedSpansDetected",
        "AgentLensHighAnalysisFailureRate",
        "AgentLensHighCriticalIncidentRate",
    }.issubset(alert_names)
