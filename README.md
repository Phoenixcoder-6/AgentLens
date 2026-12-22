# AgentLens v4.0.0 Enterprise

[![AgentLens CI](https://github.com/Phoenixcoder-6/AgentLens/actions/workflows/ci.yml/badge.svg)](https://github.com/Phoenixcoder-6/AgentLens/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Coverage >= 80%](https://img.shields.io/badge/coverage-80.4%25-brightgreen.svg)](https://github.com/Phoenixcoder-6/AgentLens)
[![Version: 4.0.0](https://img.shields.io/badge/version-4.0.0-purple.svg)](CHANGELOG.md)

**Production-Grade Multi-Agent Observability, Deterministic Causal Failure Attribution, Multi-Tenant Security, Multi-Provider LLM Engine & Distributed Telemetry Platform**

AgentLens answers two critical questions with mathematical precision:  
1. *Why did a multi-agent workflow fail, and which agent was the true root cause vs. a downstream cascade?*  
2. *What did the failure cost (in per-model wasted tokens, latency, and dollars), and what exact structured prompt patch will fix it?*

> **Core Philosophy:**  
> The LLM never decides what happened — it only explains what deterministic analysis has already proven.

---

## 1. Why AgentLens v4.0.0 Enterprise?

When production LLM agent swarms fail (hallucinating facts, drifting numbers/dates, exceeding reflection cycles, crashing tools, or rubber-stamping bad output), debugging with standard logs or APMs is overwhelming:
- Traditional tracing tools (Datadog, OpenTelemetry) record *latencies* and *spans*, but understand nothing about *agent semantics*, *handoff contracts*, *cyclic DAG bounds*, or *reasoning integrity*.
- LLM-as-a-judge approaches are probabilistic, non-deterministic, and frequently hallucinate their own blame attributions.

**AgentLens v4.0.0 delivers End-to-End Deterministic Attribution, Multi-Flow Integration, Enterprise Security & Cloud-Native Scale:**
1. **Multi-Flow Thin-Client SDK & Remote Shipping:** Zero-server-dependency SDK (`agentlens-core`) with fail-safe HTTP trace shipping (`agentlens.init(endpoint=..., api_key=..., tenant_id=..., local_persist=False)`), polymorphic native `RunTrace` + OTLP ingestion, per-workflow `pipelines:` + automatic `@trace_agent(role=...)` role inference, lazy thin-client hooks for **LangGraph, CrewAI, and AutoGen**, and full 6-analyzer `agentlens.evaluate_run(include_causal=True)`.
2. **True DAG Traversal, Semantic Drift & Causal Costing:** Kahn's topological sort and multi-parent DAG edges validate parallel fork/join topologies, enforce reflection loop bounds (`cycle_bound_exceeded_v1`), and catch ping-pong oscillations (`oscillating_cycle_v1`). Tracks code identifiers (`camelCase`, `snake_case`), CJK/Unicode entities, numerical/temporal drift, and heterogeneous per-step model pricing (`o1`, `gpt-4o`, `claude-3.5-sonnet`, `llama-3.1`) with parallel branch BFS isolation.
3. **AST-Aware XML / JSON / Markdown Prompt Auto-Diff:** Contextually injects remediation constraints into `<constraints>`, `## Constraints`, or JSON/JSON Schema blocks with guaranteed well-formed output, idempotent deduplication, and contradicting-instruction conflict warnings.
4. **Zero-Trust Multi-Tenant Security & Compliance:** Enforces strict `tenant_id` / `org_id` isolation across API, dashboard, jobs, metrics, and **PostgreSQL Row-Level Security (RLS)**; **DB-backed SHA-256 API keys** (expiry, revocation, rotation CRUD); **OAuth2 / OIDC SSO** with PKCE (`S256`), pure-Python cryptographic **`RS256` JWKS** verification, `alg: none` rejection, and stateless multi-pod state cookies; **webhook SSRF protection**; CORS & HTTP security headers; `--strict-security` startup audits; and enterprise PII/secret redaction.
5. **Pluggable Multi-Provider LLM Engine (Zero LangChain Required):** Native factory (`config/llm_provider.py`) supporting **Groq, OpenAI / Azure / vLLM / OpenRouter, Anthropic Claude, Ollama, and `auto`** with zero-dependency HTTP clients and `.with_structured_output()` — production server containers boot cleanly with `pip install ".[server,cloud]"` and zero `langchain*` packages.
6. **Cloud-Native Distributed Scale, Unified CLI & SRE Operations:** Pluggable **Memory / SQL / Redis** backends for distributed rate limiting (`429` + `Retry-After`), crash-durable async analysis jobs, and **multi-pod distributed OTLP span stitching**; WAL ingestion ring buffer; `>64KB` Local / S3 / GCS blob offloading + automatic hydration; bounded LRU cache; Alembic migrations; unified `agentlens` / `agentlens-cli` CLI (with `--fail-on P1,P2` CI gates); and non-root Docker, Kubernetes HPA, and Prometheus SRE alert manifests.

---

## 2. Architecture: Evolution to v4.0.0 Enterprise

AgentLens evolved through five generational milestones:

```mermaid
flowchart LR
    P1["v0.1 Prototype<br/><i>Unshielded Logging<br/>Ad-Hoc LLM Judge</i>"] --> P2["v1.0.0 Production Core<br/><i>Fail-Safe Capture Envelope<br/>Deterministic 5-Tier Arbiter<br/>Indexed SQLite Storage</i>"]
    P2 --> P3["v2.0.0 Causal Engine<br/><i>Causal Fault Trees<br/>Blast Radius & Costing<br/>Prompt Auto-Diff & Visual DAG</i>"]
    P3 --> P4["v3.0.0 Enterprise<br/><i>Multi-Tenancy, RBAC & PII<br/>Kahn DAG, Drift & OTLP Stitching<br/>Cloud Blob Store & Thin-Client SDK</i>"]
    P4 --> P5["v4.0.0 Production<br/><i>HTTP Shipping · Postgres RLS<br/>OIDC RS256 · DB Keys · SSRF Guard<br/>Multi-LLM · Redis/SQL Scale · CLI & K8s</i>"]

    classDef proto fill:#fee2e2,stroke:#ef4444,stroke-width:1px,color:#991b1b;
    classDef v1 fill:#fef3c7,stroke:#f59e0b,stroke-width:2px,color:#92400e;
    classDef v2 fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e40af;
    classDef v3 fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#166534;
    classDef v4 fill:#f3e8ff,stroke:#9333ea,stroke-width:2px,color:#581c87;

    class P1 proto;
    class P2 v1;
    class P3 v2;
    class P4 v3;
    class P5 v4;
```

---

### Production Enterprise Architecture

AgentLens decouples thin-client capture from distributed multi-pod ingestion, PostgreSQL RLS & cloud blob storage, 6 parallel deterministic analyzers, causal costing, AST-aware prompt remediation, multi-provider LLM explanations, and hardened zero-trust presentation:

```mermaid
flowchart TB
    subgraph G_SDK["1. THIN-CLIENT SDK & DISTRIBUTED OTLP INGESTION"]
        direction LR
        SDK["agentlens-core SDK<br/><i>@trace_agent(role=...) · HTTP Shipper<br/>LangGraph · CrewAI · AutoGen</i>"]
        OTLP["Distributed OTLPSpanAggregator<br/><i>Memory · SQL · Redis Multi-Pod<br/>Out-of-Order Span Stitching & Dedup</i>"]
    end

    subgraph G_CAPTURE["2. SECURITY, PII & DURABLE MULTI-TENANT STORAGE"]
        direction TB
        EDGE["Zero-Trust API Edge<br/><i>JWT · DB SHA-256 Keys · Rate Limiter (429)<br/>CORS · Security Headers · SSRF Guard</i>"]
        PII["Enterprise PII & Secret Redactor<br/><i>PEM · DB URI · JWT · Cloud Keys · PII</i>"]
        WAL["WAL Ring Buffer & Worker<br/><i>Disk Spool · Overflow Backpressure</i>"]
        DB_SQL[("SQLite / PostgreSQL + RLS<br/><i>Tenant-Isolated · Alembic · Fail-Loud</i>")]
        BLOB[("External Blob Store<br/><i>Local / S3 / GCS (&gt;64KB Offload + Hydrate)</i>")]
        REDIS[("Redis / SQL Shared State<br/><i>Rate Limits · Durable Jobs · OTLP Buffer</i>")]

        SDK --> EDGE
        OTLP --> EDGE
        EDGE --> PII
        PII --> WAL
        WAL --> DB_SQL
        WAL -->|"&gt;64KB payloads → blob://"| BLOB
        EDGE --> REDIS
    end

    subgraph G_ANALYZERS["3. 6 PARALLEL DETERMINISTIC ANALYZERS"]
        direction TB
        A_P1["Ground Truth Validator [P1]<br/><i>Expected Output Contract</i>"]
        A_P2["RuleEngine & Consistency / Semantic [P2]<br/><i>Code/i18n Entity · Numeric Drift · NLI</i>"]
        A_P3["Kahn DAG Workflow & Info Loss [P3]<br/><i>Per-Workflow Topologies · Auto-Role · Cycles</i>"]
        A_P4["Statistical Detector [P4]<br/><i>Per-Agent Latency &amp; Token Z-Scores</i>"]
    end

    DB_SQL --> A_P1
    DB_SQL --> A_P2
    DB_SQL --> A_P3
    DB_SQL --> A_P4

    subgraph G_ARBITER["4. ARBITER, CAUSALITY, AST REMEDIATION & MULTI-LLM"]
        direction TB
        ARB["Deterministic 5-Tier Arbiter<br/><i>P1 &gt; P2 &gt; P3 &gt; P4 &gt; P5</i>"]
        CAUSAL["Causal Fault Tree & Blast Radius<br/><i>Heterogeneous Model Pricing · BFS Isolation</i>"]
        FIXER["AST-Aware PromptFixer<br/><i>XML · JSON · Markdown · Dedup · Conflicts</i>"]
        LLM["Multi-Provider LLM Explainer<br/><i>Groq · OpenAI/vLLM · Anthropic · Ollama</i>"]

        ARB --> CAUSAL
        ARB --> FIXER
        ARB --> LLM
    end

    A_P1 --> ARB
    A_P2 --> ARB
    A_P3 --> ARB
    A_P4 --> ARB

    subgraph G_DELIVERY["5. OIDC SSO, UNIFIED CLI, K8S & SRE OBSERVABILITY"]
        direction TB
        DASH["NiceGUI RBAC + OIDC SSO Dashboard<br/><i>PKCE · RS256 JWKS · Stateless Cookie · LRU</i>"]
        REST["Hardened FastAPI REST & Durable Jobs<br/><i>Async 202 · SSRF-Safe Webhooks · /api/keys</i>"]
        OPS["Unified CLI & Cloud-Native Ops<br/><i>evaluate --fail-on · doctor · K8s HPA · Alerts</i>"]

        CAUSAL --> DASH
        FIXER --> DASH
        LLM --> DASH
        CAUSAL --> REST
        FIXER --> REST
        REST --> OPS
    end

    classDef sdkClass fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0369a1;
    classDef capClass fill:#f0fdf4,stroke:#16a34a,stroke-width:2px,color:#15803d;
    classDef anaClass fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#b45309;
    classDef arbClass fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#6d28d9;
    classDef delivClass fill:#fdf2f8,stroke:#db2777,stroke-width:2px,color:#be185d;

    class SDK,OTLP sdkClass;
    class EDGE,PII,WAL,DB_SQL,BLOB,REDIS capClass;
    class A_P1,A_P2,A_P3,A_P4 anaClass;
    class ARB,CAUSAL,FIXER,LLM arbClass;
    class DASH,REST,OPS delivClass;
```

---

### Architectural Comparison: Core vs. v4.0.0 Enterprise

| Dimension | Early Core (v1.0) | AgentLens v4.0.0 Enterprise |
|---|---|---|
| **SDK & Multi-Flow Capture** | Monolithic install, single pipeline config | **Thin-Client Core** (`agentlens-core`), fail-safe remote **HTTP shipping**, per-workflow `pipelines:` + **auto-role inference**, lazy CrewAI/AutoGen/LangGraph hooks |
| **Authentication & SSO** | Open endpoints / static demo passwords | **OAuth2/OIDC SSO** (PKCE `S256`, pure-Python **`RS256` JWKS**, stateless multi-pod cookie), HS256 JWT, **DB-backed SHA-256 API keys** (CRUD, expiry, rotation, revocation) |
| **Multi-Tenancy & Isolation** | Single-tenant queries | End-to-end `tenant_id` scoping across API, dashboard, jobs & metrics + **PostgreSQL Row-Level Security (RLS)** policies (`agentlens db rls`) |
| **Security Hardening** | Basic input checks | **Webhook SSRF protection** (blocks non-HTTP, cloud metadata & prod private IPs), enterprise PII/secret redactor, CORS, HTTP security headers, `--strict-security` audit |
| **Distributed Scale** | Process-local dicts & single SQLite file | **PostgreSQL + Redis + SQL** pluggable stores for distributed rate limiting (`429`), crash-durable async jobs, **multi-pod OTLP span stitching**, bounded LRU cache & `>64KB` S3/GCS blob offloading + hydration |
| **LLM Providers** | Hardcoded `ChatGroq` / `GROQ_API_KEY` | **Pluggable Multi-Provider Factory** (`groq`, `openai`/vLLM/Azure, `anthropic`, `ollama`, `auto`) with zero-LangChain server startup |
| **Workflow & Causal Engine** | Linear checks & flat token cost | **Full 6-Analyzer Pipeline**, Kahn DAG & cycle/oscillation bounds, code/i18n/numeric drift, heterogeneous model blast-radius costing & **AST-aware XML/JSON/Markdown prompt patching** |
| **CLI & Deployment** | Manual Python scripts | **Unified CLI** (`evaluate --fail-on`, `keys`, `doctor`, `db`, `server`), Alembic migrations, non-root `deploy/Dockerfile.prod`, Postgres+Redis Compose, **K8s HPA & Prometheus SRE alerts** |

---

## 3. Quickstart

### Option A: Ultra-Lightweight Thin-Client SDK (Zero Server Dependencies)

```bash
# Install thin-client core only (pydantic, pyyaml, httpx, python-dotenv — no nicegui/fastapi/sqlalchemy/langchain)
pip install -e .
```

### Option B: Full Enterprise Server, Dashboard & Unified CLI

```bash
# 1. Install full server & dashboard extras (no langchain required for OpenAI/Anthropic/Ollama)
pip install -e ".[server]"

# 2. Initialize database schema & run environment health diagnostics
agentlens db init
agentlens doctor

# 3. Optional: seed pre-computed demo traces (PASS, Grounded P1, Heuristic P2/P3, Diff Pairs)
agentlens-seed

# 4. Launch the AgentLens RBAC + OIDC interactive dashboard & REST API
agentlens server --mode dashboard --port 8080
```
Open **`http://localhost:8080`** in your browser (API docs at `http://localhost:8080/api/docs`).

*(Install optional framework/cloud extras as needed: `pip install -e ".[server,cloud,langchain,otlp]"` or `pip install -e ".[all]"`.)*

---

### Option C: Local Docker & Production Multi-Container / Kubernetes Stack

```bash
# Local development (SQLite + Dashboard + API)
docker compose up --build

# Production Enterprise Stack (PostgreSQL 16 + Redis 7 + Non-Root AgentLens + Prometheus)
docker compose -f deploy/docker-compose.prod.yml up -d

# Kubernetes Deployment + Service + HorizontalPodAutoscaler (2-10 replicas)
kubectl apply -f deploy/k8s/configmap.yaml
kubectl apply -f deploy/k8s/deployment.yaml
kubectl apply -f deploy/k8s/hpa.yaml
```
Liveness/readiness is monitored via `GET /health` and SRE telemetry via `GET /metrics` (paired with [`deploy/observability/prometheus_alerts.yml`](deploy/observability/prometheus_alerts.yml)).

---

## 4. Benchmark Accuracy & Quality Gates

AgentLens is continuously certified against the **50-trace Extended Enterprise Regression Suite** (`scripts/run_v2_1_regression.py`), the **10-check Master Release Gate** (`scripts/verify_day82.py`), and the **Tier 1–4 Production Hardening Suites** (`tests/test_tier1_multi_flow.py` through `tests/test_tier4_final_hardening.py`):

| Evaluation Gate | Metric | Target | Verified Actual | Status |
|---|---|---|---|---|
| **50-Trace Extended Enterprise Suite** | **Exact Causal Attribution** | $\ge 90.0\%$ | **92.0%** (46/50) | **PASS** |
| **50-Trace Extended Enterprise Suite** | **Binary Failure Detection** | $100.0\%$ | **100.0%** (50/50) | **PASS** |
| **Enterprise Feature Corpus (20 Traces)** | **Attribution & Feature Checks** | $100.0\%$ | **20/20 exact · 9/9 checks** | **PASS** |
| **Day 43 Frozen Baseline** | **Attribution Preservation** | $\ge 80.0\%$ | **80.0%** (16/20, 0 regressions) | **PASS** |
| **Day 82 Master Release Gate** | **End-to-End Phase E–H Certification** | 10 / 10 | **10 / 10 passing** | **PASS** |
| **Tier 1–4 Production Hardening Suites** | **Multi-Flow, Security, Scale & Final Audit** | 100% | **25 / 25 passing (955+ total tests)** | **PASS** |
| **Test Coverage Gate** | **Repository Coverage (`--cov=.`)** | $\ge 75.0\%$ | **> 80%** | **PASS** |
| **Lint, Format & Type Gates (`ruff`, `mypy`)** | **Zero Defects Across Repo** | Clean | **0 errors · 0 diffs (256 files · 239 mypy files)** | **PASS** |

Continuous testing, linting, formatting, and static type-checking are enforced on every push and PR via [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

---

## 5. Python SDK & Unified CLI Quickstart

### Thin-Client Tracing SDK with Remote HTTP Shipping (< 15 Lines)
```python
import agentlens

# Ship traces securely over HTTPS to a central AgentLens server (no local DB required)
agentlens.init(
    endpoint="https://agentlens.internal.company.com",
    api_key="al_live_...",
    tenant_id="tenant_acme",
    local_persist=False,
)


@agentlens.trace_agent(role="information_gatherer")
def research(topic: str) -> dict:
    return {"findings": f"Verified notes on {topic} [1]", "source_count": 1}


@agentlens.trace_agent(role="synthesizer")
def write(findings: dict) -> dict:
    return {"report": f"Summary: {findings['findings']}", "source_count": 1}


with agentlens.trace_run("my_custom_pipeline") as run:
    write(research("Multi-Agent Causality"))
```

### Full 6-Analyzer Evaluation, Heterogeneous Costing & AST-Aware Prompt Patching
```python
import agentlens

# Run all 6 analyzers (P1 Ground Truth, P2 Rules/Consistency, P3 Info-Loss/DAG, P4 Stats)
# plus Causal Fault Tree, Heterogeneous Blast Radius & AST-Aware Prompt Remediation
bundle = agentlens.evaluate_run(run_trace, include_causal=True)
print(f"Verdict: {bundle.priority_level.value} | Primary Agent: {bundle.primary_agent}")

if bundle.blast_radius:
    print(
        f"Wasted Cost: ${bundle.blast_radius.wasted_cost_usd:.4f} | "
        f"Breakdown: {bundle.blast_radius.model_cost_breakdown}"
    )

if bundle.remediation_patch:
    print(
        f"Format: {bundle.remediation_patch.prompt_format} | "
        f"Target: {bundle.remediation_patch.injection_target}"
    )
    print(bundle.remediation_patch.format_diff())
```

### Unified Enterprise CLI (`agentlens` / `agentlens-cli`)
```bash
# Run full 6-analyzer evaluation in CI/CD (exits with code 2 if P1 or P2 detected)
agentlens evaluate path/to/trace.json --causal --json --fail-on P1,P2

# Manage persistent SHA-256 hashed API keys
agentlens keys create --name prod-ingestor --tenant tenant_acme --scopes traces:write,runs:read --expires-days 90
agentlens keys list --tenant tenant_acme
agentlens keys rotate ak_1234567890ab
agentlens keys revoke ak_1234567890ab

# Run environment, DB, LLM provider & production security diagnostics
agentlens doctor --strict

# Initialize database, export PostgreSQL RLS policies, or prune old traces
agentlens db init
agentlens db rls
agentlens db cleanup --retention-days 90 --dry-run

# Launch hardened API-only or Dashboard+API server
agentlens server --mode api --host 0.0.0.0 --port 8080 --strict-security
agentlens server --mode dashboard --host 0.0.0.0 --port 8080 --strict-security
```

---

## 6. REST API, Auth & SRE Telemetry

AgentLens exposes a zero-trust FastAPI REST service mounted at `/api`, `/v1`, `/auth`, `/health`, and `/metrics` (both standalone via `api/main.py` and embedded in `dashboard/app.py`):

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Liveness & readiness check (`status`, `db`, `llm`, `uptime_seconds`) |
| `GET` | `/metrics` | Prometheus / OpenMetrics 0.0.4 SRE telemetry exposition |
| `POST` | `/v1/traces` | OpenTelemetry OTLP ingestion (`?buffer=true` for distributed multi-pod span stitching) |
| `POST` | `/v1/traces/flush` | Flush and stitch buffered out-of-order OTLP spans into DAG traces |
| `POST` | `/api/traces` | Polymorphic ingestion accepting native `RunTrace` JSON or OTLP `resourceSpans` |
| `GET` | `/api/runs` | Tenant-scoped paginated run list with verdict & filter support |
| `GET` | `/api/runs/{run_id}` | Full trace details with automatic `>64KB` blob hydration |
| `GET` | `/api/runs/{run_id}/verdict` | Tenant-scoped Arbiter verdict, blast radius, and AST remediation patch |
| `POST` | `/api/analyze/{run_id}` | Non-blocking async analysis (`202 Accepted` + SSRF-validated webhook) or `?sync=true` |
| `GET` | `/api/jobs` / `/api/jobs/{job_id}` | Tenant-scoped durable background job list & polling |
| `GET` | `/api/metrics` | Tenant-scoped aggregated latency, token, and run counts per agent |
| `POST` / `GET` | `/api/keys` | Admin CRUD for DB-backed SHA-256 API keys (raw secret shown once) |
| `DELETE` / `POST` | `/api/keys/{key_id}` / `/rotate` | Immediate API key revocation & atomic key rotation |
| `POST` / `GET` | `/auth/login`, `/auth/logout`, `/auth/me` | Signed `HttpOnly` dashboard session authentication |
| `GET` | `/auth/oidc/config`, `/login`, `/callback` | Enterprise OAuth2 / OIDC SSO with PKCE `S256` & `RS256` JWKS verification |

Interactive Swagger documentation is available at `http://localhost:8080/api/docs`.

---

## 7. Production Environment Configuration

| Variable | Example / Values | Purpose |
|---|---|---|
| `AGENTLENS_ENV` | `production` \| `development` | Enables production security guards, cookie `Secure` flag & SSRF private-IP blocking |
| `AGENTLENS_DB_URL` | `postgresql://user:pass@host:5432/agentlens` | Switches storage to fail-loud PostgreSQL with RLS & Alembic migrations |
| `AGENTLENS_REDIS_URL` | `redis://redis:6379/0` | Enables distributed Redis rate limiting, async jobs & multi-pod OTLP stitching |
| `AGENTLENS_AUTH_ENABLED` | `1` \| `0` | Enforces JWT Bearer / DB-backed `X-API-Key` authentication & scope checks |
| `AGENTLENS_JWT_SECRET` / `AGENTLENS_DASHBOARD_SECRET` | 32+ char random secret | HMAC signing keys (audited by `agentlens doctor --strict`) |
| `AGENTLENS_DASHBOARD_AUTH_ENABLED` / `AGENTLENS_DISABLE_DEMO_USERS` | `1` \| `0` | Enforces dashboard login & disables seeded demo credentials |
| `AGENTLENS_OIDC_ENABLED` / `AGENTLENS_OIDC_ISSUER` / `AGENTLENS_OIDC_CLIENT_ID` | Okta / Auth0 / Entra / Google | Enables OAuth2 / OIDC PKCE + `RS256` JWKS SSO login |
| `AGENTLENS_RATE_LIMIT_ENABLED` / `AGENTLENS_RATE_LIMIT_BACKEND` | `1`, `memory` \| `sql` \| `redis` | Per-tenant API rate limiting (`X-RateLimit-*` & `429 Retry-After`) |
| `AGENTLENS_JOB_STORE` / `AGENTLENS_OTLP_BUFFER_BACKEND` | `memory` \| `sql` \| `redis` | Pluggable persistence for durable analysis jobs & multi-pod OTLP stitching |
| `AGENTLENS_LLM_PROVIDER` | `groq` \| `openai` \| `anthropic` \| `ollama` \| `auto` | Multi-provider LLM selection (`OPENAI_BASE_URL` supported for vLLM/Azure) |
| `AGENTLENS_BLOB_BACKEND` / `AGENTLENS_BLOB_BUCKET` | `local` \| `s3` \| `gcs` | Automatic `>64KB` trace payload offloading & lazy hydration |
| `AGENTLENS_CORS_ORIGINS` | `https://app.example.com` | Comma-separated allowed browser origins for CORS middleware |

---

## 8. Project Documentation Index

- **[ARCHITECTURE.md](ARCHITECTURE.md)**: Deep dive into the Causal Engine, Blast Radius Calculator, AST Prompt Auto-Diff, Arbiter, and Pluggable Storage.
- **[docs/ARCHITECTURE_V2.md](docs/ARCHITECTURE_V2.md)**: Multi-phase roadmap, specifications, and architectural decisions.
- **[validation/REGRESSION_REPORT_V2_1.md](validation/REGRESSION_REPORT_V2_1.md)**: Full 50-trace Enterprise benchmark report and trace-by-trace breakdown.
- **[RULES.md](RULES.md)**: Exhaustive catalog of built-in deterministic detection rules (P1–P4).
- **[LIMITATIONS.md](LIMITATIONS.md)**: Benchmark error analysis, scope boundaries, and dual-fault tie-break dynamics.
- **[CONTRIBUTING.md](CONTRIBUTING.md)**: Developer setup, test guidelines, pre-commit hooks, and PR workflow.
- **[CHANGELOG.md](CHANGELOG.md)**: Complete release history.
- **[deploy/](deploy/)**: Production multi-stage Dockerfile, Postgres+Redis Docker Compose, Kubernetes manifests, and Prometheus alert rules.

---

## 9. License

AgentLens is open-source software licensed under the [MIT License](LICENSE).
