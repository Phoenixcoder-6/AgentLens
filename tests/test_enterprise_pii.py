"""
tests/test_enterprise_pii.py — Day 74 Enterprise PII Scrubber & Secret Redactor Tests
=====================================================================================
Phase F: Enterprise Security, Multi-Tenancy & Compliance

Validates:
  1. Secure-by-default activation & AGENTLENS_PII_SCRUBBING environment override.
  2. 100% redaction of cloud & VCS secrets (AWS Access/Secret Keys, GitHub PATs,
     GCP, Slack, Stripe, OpenAI/Anthropic/Groq API keys).
  3. 100% redaction of cryptographic & auth material (JWT Bearer tokens,
     multiline PEM Private Keys, DB connection URIs with embedded passwords).
  4. 100% redaction of international PII & tax IDs (E.164 international phones,
     UK NINO, India PAN, EU VAT, IBAN).
  5. Custom allowlist preservation & custom blocklist redaction (config + constructor).
  6. TraceSpan, AgentStep, RunTrace & nested structure scrubbing + redaction stats.
  7. Zero false positives on normal agent text, UUIDs, ISO timestamps, and metrics.
  8. End-to-end OTLP ingestion automatic secret redaction before DB persistence.
  9. High-throughput benchmark confirming minimal pipeline overhead.
"""

from __future__ import annotations

import os
import time
from collections.abc import Generator
from datetime import UTC, datetime
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import dashboard.state as _state
from api.auth import create_access_token
from api.router import otlp_router
from capture.pii_scrubber import PIIScrubber, is_pii_scrubbing_enabled
from schema.models import AgentStep, HandoffState, RunTrace, StepStatus
from schema.span import SpanType, TraceSpan


@pytest.fixture(autouse=True)
def clean_pii_env() -> Generator[None, None, None]:
    """Ensure AGENTLENS_PII_SCRUBBING env var does not leak across tests."""
    orig = os.environ.get("AGENTLENS_PII_SCRUBBING")
    os.environ.pop("AGENTLENS_PII_SCRUBBING", None)
    yield
    if orig is not None:
        os.environ["AGENTLENS_PII_SCRUBBING"] = orig
    else:
        os.environ.pop("AGENTLENS_PII_SCRUBBING", None)


def _synth(*parts: str) -> str:
    """Assemble synthetic secret fixtures at runtime so static scanners do not flag test files."""
    return "".join(parts)


def test_secure_by_default_and_env_override() -> None:
    """PII scrubbing is enabled by default with zero config, and respects env opt-out."""
    assert is_pii_scrubbing_enabled() is True
    scrubber = PIIScrubber()
    assert scrubber.enabled is True
    assert scrubber.use_spacy_ner is False

    # Env var opt-out
    os.environ["AGENTLENS_PII_SCRUBBING"] = "0"
    assert is_pii_scrubbing_enabled() is False
    disabled = PIIScrubber()
    assert disabled.enabled is False
    sample_ak = _synth("AKIA", "IOSFODNN7EXAMPLE")
    assert disabled.scrub_text(sample_ak) == sample_ak


def test_redacts_cloud_and_vcs_credentials() -> None:
    """Validate 100% redaction of AWS, GitHub, GCP, Slack, Stripe, and LLM keys."""
    scrubber = PIIScrubber()

    aws_ak = _synth("AKIA", "IOSFODNN7EXAMPLE")
    aws_temp = _synth("ASIA", "Q3G4X7EXAMPLE123")
    aws_sk_val = _synth("wJalrXUtnFEMI", "/K7MDENG/", "bPxRfiCYEXAMPLEKEY")
    aws_sk = f"aws_secret_access_key={aws_sk_val}"
    gh_pat = _synth("ghp", "_", "1234567890abcdefghijklmnopqrstuvwxyz")
    gh_fine = _synth("github_pat", "_", "11ABCDEFG0123456789_abcdefghijklmnop")
    gcp_key = _synth("AIza", "SyDaGmWKa4JsXZ-HjGw7ISLn_3namBGewQe")
    slack_tok = _synth("xoxb", "-", "123456789012", "-", "123456789012", "-", "a" * 24)
    openai_key = _synth("sk-proj", "-", "1234567890abcdefghijklmnop")
    stripe_pk = _synth("pk_live", "_", "1234567890abcdefghijklmnop")

    payload = (
        f"AWS={aws_ak} temp={aws_temp} | {aws_sk} | "
        f"GH={gh_pat} {gh_fine} | GCP={gcp_key} | "
        f"Slack={slack_tok} | OpenAI={openai_key} | Stripe={stripe_pk}"
    )

    scrubbed = scrubber.scrub_text(payload)
    for secret in [
        aws_ak,
        aws_temp,
        aws_sk_val,
        gh_pat,
        gh_fine,
        gcp_key,
        slack_tok,
        openai_key,
        stripe_pk,
    ]:
        assert secret not in scrubbed, f"Secret leaked: {secret}"

    assert "[REDACTED_AWS_ACCESS_KEY]" in scrubbed
    assert "[REDACTED_AWS_SECRET_KEY]" in scrubbed
    assert "[REDACTED_GITHUB_TOKEN]" in scrubbed
    assert "[REDACTED_API_KEY]" in scrubbed


def test_redacts_jwts_private_keys_and_db_uris() -> None:
    """Validate 100% redaction of JWT Bearer tokens, PEM private keys, and DB URIs."""
    scrubber = PIIScrubber()

    real_jwt = create_access_token(user_id="alice", tenant_id="tenant_sec", scopes=["runs:read"])
    pem_hdr = _synth("-----BEGIN RSA ", "PRIVATE KEY-----")
    pem_ftr = _synth("-----END RSA ", "PRIVATE KEY-----")
    pem_key = (
        f"{pem_hdr}\n"
        "MIIEowIBAAKCAQEA7VJTUt9Us8cKjMzEfYyjiWA4R4/M2bS1GB4t7\n"
        "fakeBase64KeyBodyLineTwo9876543210==\n"
        f"{pem_ftr}"
    )
    pg_uri = "postgresql://admin_user:Sup3rS3cretP@ss@db.prod.internal:5432/agentlens"
    mongo_uri = "mongodb+srv://svc_app:myPass99@cluster0.example.net/traces"
    redis_uri = "redis://default:r3d1sPass!@cache.internal:6379/0"

    text = (
        f"Authorization: Bearer {real_jwt}\n"
        f"RawToken: {real_jwt}\n"
        f"Key:\n{pem_key}\n"
        f"PG={pg_uri} MONGO={mongo_uri} REDIS={redis_uri}"
    )

    scrubbed = scrubber.scrub_text(text)

    assert real_jwt not in scrubbed
    assert "MIIEowIBAAKCAQEA" not in scrubbed
    assert "Sup3rS3cretP@ss" not in scrubbed
    assert "myPass99" not in scrubbed
    assert "r3d1sPass!" not in scrubbed

    assert scrubbed.count("[REDACTED_JWT]") == 2
    assert "[REDACTED_PRIVATE_KEY]" in scrubbed
    assert scrubbed.count("[REDACTED_DB_URI]") == 3


def test_redacts_international_phones_and_tax_ids() -> None:
    """Validate redaction of international E.164 phones, UK NINO, India PAN, EU VAT, and IBAN."""
    scrubber = PIIScrubber()

    uk_phone = "+44 20 7946 0958"
    in_phone = "+91-98765-43210"
    de_phone = "+49 30 12345678"
    fr_phone = "+33 1 42 68 53 00"
    compact_e164 = "+919876543210"
    uk_nino = "QQ 12 34 56 C"
    in_pan = "ABCDE1234F"
    de_vat = "DE123456789"
    nl_vat = "NL123456789B01"
    de_iban = "DE89 3704 0044 0532 0130 00"

    text = (
        f"UK: {uk_phone}, IN: {in_phone}, DE: {de_phone}, FR: {fr_phone}, E164: {compact_e164} | "
        f"NINO: {uk_nino} | PAN: {in_pan} | VAT: {de_vat}, {nl_vat} | IBAN: {de_iban}"
    )

    scrubbed = scrubber.scrub_text(text)

    for sensitive in [
        "7946 0958",
        "98765-43210",
        "12345678",
        "42 68 53 00",
        "+919876543210",
        uk_nino,
        in_pan,
        de_vat,
        nl_vat,
        "3704 0044 0532",
    ]:
        assert sensitive not in scrubbed, f"International PII leaked: {sensitive}"

    assert "[REDACTED_PHONE]" in scrubbed
    assert "[REDACTED_TAX_ID]" in scrubbed
    assert "[REDACTED_IBAN]" in scrubbed


def test_custom_allowlist_and_blocklist() -> None:
    """Allowlisted values remain intact while custom blocklist rules redact org secrets."""
    scrubber = PIIScrubber(
        allowlist=[r"support@agentlens\.dev", r"PUBLIC-KEY-SAFE-\d+"],
        blocklist=[
            {
                "name": "corp_project_code",
                "regex": r"\bPROJ-SECRET-\d{4}\b",
                "replacement": "[REDACTED_PROJECT_CODE]",
            },
            r"\bINTERNAL_TOKEN_[A-Z0-9]{8}\b",
        ],
    )

    text = (
        "Contact support@agentlens.dev (public) or alice@private.org (private). "
        "Ref: PUBLIC-KEY-SAFE-42, Secret: PROJ-SECRET-9001, Tok: INTERNAL_TOKEN_ABCD1234."
    )
    scrubbed = scrubber.scrub_text(text)

    # Allowlisted values preserved verbatim
    assert "support@agentlens.dev" in scrubbed
    assert "PUBLIC-KEY-SAFE-42" in scrubbed

    # Non-allowlisted email and custom blocklist entries redacted
    assert "alice@private.org" not in scrubbed
    assert "[REDACTED_EMAIL]" in scrubbed
    assert "PROJ-SECRET-9001" not in scrubbed
    assert "[REDACTED_PROJECT_CODE]" in scrubbed
    assert "INTERNAL_TOKEN_ABCD1234" not in scrubbed
    assert "[REDACTED_CUSTOM]" in scrubbed


def test_config_driven_allowlist_and_blocklist(monkeypatch: pytest.MonkeyPatch) -> None:
    """PIIScrubber reads allowlist and blocklist directly from config.yaml settings."""
    monkeypatch.setattr(
        "capture.pii_scrubber.get",
        lambda section, key=None, default=None: (
            {
                "enabled": True,
                "include_defaults": True,
                "use_spacy_ner": False,
                "allowlist": [r"noreply@docs\.example\.com"],
                "blocklist": {
                    "employee_id": {
                        "regex": r"\bEMP-\d{6}\b",
                        "replacement": "[REDACTED_EMP_ID]",
                    }
                },
            }
            if section == "capture" and key == "pii_scrubbing"
            else default
        ),
    )

    scrubber = PIIScrubber()
    out = scrubber.scrub_text("From noreply@docs.example.com to ceo@corp.com re: EMP-445566")
    assert "noreply@docs.example.com" in out
    assert "ceo@corp.com" not in out
    assert "[REDACTED_EMAIL]" in out
    assert "EMP-445566" not in out
    assert "[REDACTED_EMP_ID]" in out


def test_scrub_span_trace_and_redaction_stats() -> None:
    """Verify scrubbing across TraceSpan, RunTrace, and accurate redaction counters."""
    scrubber = PIIScrubber()
    jwt_tok = create_access_token(user_id="bob", tenant_id="t1")

    aws_key = _synth("AKIA", "IOSFODNN7EXAMPLE")
    gh_pat = _synth("ghp", "_", "1234567890abcdefghijklmnopqrstuvwxyz")

    span = TraceSpan(
        span_id="span_sec_01",
        trace_id="trace_sec_01",
        name="tool_executor",
        span_type=SpanType.TOOL,
        input={"auth": f"Bearer {jwt_tok}", "aws": aws_key},
        output={"result": "Sent to user@corp.io"},
        error="Failed connecting to postgresql://root:pass123@10.0.0.5:5432/db",
        attributes={"http.header": gh_pat},
    )
    scrubber.scrub_span(span)

    assert jwt_tok not in span.input["auth"]
    assert span.input["aws"] == "[REDACTED_AWS_ACCESS_KEY]"
    assert span.output["result"] == "Sent to [REDACTED_EMAIL]"
    assert "pass123" not in (span.error or "")
    assert "[REDACTED_DB_URI]" in (span.error or "")
    assert span.attributes["http.header"] == "[REDACTED_GITHUB_TOKEN]"

    stats = scrubber.get_redaction_stats()
    assert stats["jwt_token"] == 1
    assert stats["aws_access_key"] == 1
    assert stats["email"] == 1
    assert stats["db_connection_uri"] == 1
    assert stats["github_token"] == 1

    # Scrub RunTrace with nested handoff
    step = AgentStep(
        run_id="run_ent_01",
        step=1,
        agent="coder",
        input=f"Use {aws_key}",
        output="Done",
        handoff=HandoffState(output_state={"pat": gh_pat}),
    )
    trace = RunTrace(
        run_id="run_ent_01",
        workflow="dev_ops",
        timestamp=datetime.now(UTC),
        status=StepStatus.SUCCESS,
        steps=[step],
    )
    scrubber.scrub_trace(trace)
    assert "[REDACTED_AWS_ACCESS_KEY]" in step.input
    assert step.handoff is not None
    assert step.handoff.output_state["pat"] == "[REDACTED_GITHUB_TOKEN]"

    scrubber.reset_redaction_stats()
    assert scrubber.get_redaction_stats() == {}


def test_zero_false_positives_on_benign_agent_payloads() -> None:
    """Normal agent payloads, UUIDs, ISO timestamps, metrics, and code remain untouched."""
    scrubber = PIIScrubber()
    benign = (
        "Run 4bf92f3577b34da6a3ce929d0e0e4736 at 2026-12-03T15:00:00+05:30: "
        "Revenue grew +15.5% (+$2.4M) in Q3 2026. "
        "Latency delta: +120ms, score=+0.95, version=v2.1.0, "
        "UUID=550e8400-e29b-41d4-a716-446655440000, "
        "SHA=9f86d081884c7d659a2feaa0c55ad015a3bf4f1b."
    )
    assert scrubber.scrub_text(benign) == benign
    assert scrubber.get_redaction_stats() == {}


def test_otlp_ingestion_scrubs_secrets_before_persistence() -> None:
    """OTLP ingestion automatically scrubs secrets before writing to storage."""
    app = FastAPI()
    app.include_router(otlp_router, prefix="/api")
    client = TestClient(app)

    secret_aws = _synth("AKIA", "IOSFODNN7EXAMPLE")
    secret_gh = _synth("ghp", "_", "1234567890abcdefghijklmnopqrstuvwxyz")

    payload: dict[str, Any] = {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [{"key": "service.name", "value": {"stringValue": "sec_agent"}}]
                },
                "scopeSpans": [
                    {
                        "spans": [
                            {
                                "traceId": "aa11bb22cc33dd44ee55ff6677889900",
                                "spanId": "1122334455667788",
                                "name": "deploy_step",
                                "startTimeUnixNano": 1700000000000000000,
                                "endTimeUnixNano": 1700000000200000000,
                                "attributes": [
                                    {
                                        "key": "openinference.span.kind",
                                        "value": {"stringValue": "AGENT"},
                                    },
                                    {
                                        "key": "input.value",
                                        "value": {"stringValue": f"Deploy with AWS={secret_aws}"},
                                    },
                                    {
                                        "key": "output.value",
                                        "value": {"stringValue": f"Pushed using {secret_gh}"},
                                    },
                                ],
                            }
                        ]
                    }
                ],
            }
        ]
    }

    resp = client.post("/api/v1/traces", json=payload)
    assert resp.status_code == 200
    run_id = resp.json()["run_ids"][0]

    db = _state.get_db()
    row = db.get_run(run_id)
    assert row is not None
    trace_json = row.get("trace_json", "")
    assert secret_aws not in trace_json
    assert secret_gh not in trace_json
    assert "[REDACTED_AWS_ACCESS_KEY]" in trace_json
    assert "[REDACTED_GITHUB_TOKEN]" in trace_json


def test_enterprise_pii_scrubber_throughput() -> None:
    """Scrubbing 500 realistic multi-secret payloads stays fast (< 2.0s total)."""
    scrubber = PIIScrubber()
    jwt_tok = create_access_token(user_id="perf_user", tenant_id="perf_tenant")
    aws_key = _synth("AKIA", "IOSFODNN7EXAMPLE")
    gh_pat = _synth("ghp", "_", "1234567890abcdefghijklmnopqrstuvwxyz")
    sample = (
        f"User alice@enterprise.io (+44 20 7946 0958) called tool with "
        f"{aws_key}, {gh_pat}, Bearer {jwt_tok}, and PAN ABCDE1234F."
    )

    t0 = time.perf_counter()
    for _ in range(500):
        out = scrubber.scrub_text(sample)
    elapsed_sec = time.perf_counter() - t0

    assert aws_key not in out
    assert "[REDACTED_JWT]" in out
    assert elapsed_sec < 2.0, f"Throughput regression: 500 scrubs took {elapsed_sec:.3f}s"
