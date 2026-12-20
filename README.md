# AgentLens v3.0.0 Enterprise

[![AgentLens CI](https://github.com/Phoenixcoder-6/AgentLens/actions/workflows/ci.yml/badge.svg)](https://github.com/Phoenixcoder-6/AgentLens/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Coverage >= 80%](https://img.shields.io/badge/coverage-80.4%25-brightgreen.svg)](https://github.com/Phoenixcoder-6/AgentLens)
[![Version: 2.1.0](https://img.shields.io/badge/version-2.1.0-purple.svg)](CHANGELOG.md)

**Enterprise Multi-Agent Causal Failure Attribution, True DAG Validation, Cloud Blob Storage, AST-Aware Prompt Remediation & Thin-Client SDK**

AgentLens answers two critical questions with mathematical precision:  
1. *Why did a multi-agent workflow fail, and which agent was the true root cause vs. a downstream cascade?*  
2. *What did the failure cost (in per-model wasted tokens, latency, and dollars), and what exact structured prompt patch will fix it?*

> **Core Philosophy:**  
> The LLM never decides what happened — it only explains what deterministic analysis has already proven.

---

## 1. Why AgentLens v3.0.0 Enterprise?

When production LLM agent swarms fail (hallucinating facts, drifting numbers/dates, exceeding reflection cycles, crashing tools, or rubber-stamping bad output), debugging with standard logs or APMs is overwhelming:
- Traditional tracing tools (Datadog, OpenTelemetry) record *latencies* and *spans*, but understand nothing about *agent semantics*, *handoff contracts*, *cyclic DAG bounds*, or *reasoning integrity*.
- LLM-as-a-judge approaches are probabilistic, non-deterministic, and frequently hallucinate their own blame attributions.

**AgentLens introduces Deterministic Enterprise Failure Attribution, Security & Self-Healing Remediation:**
1. **True DAG Traversal & Cycle Bound Validation:** Uses Kahn's topological sort and multi-parent DAG edges to validate parallel fork/join topologies, enforce reflection loop bounds (`cycle_bound_exceeded_v1`), and catch stagnant ping-pong oscillations (`oscillating_cycle_v1`).
2. **Code-Aware, Multilingual & Numerical Drift Tracking:** Tracks `camelCase`, `snake_case`, backticked identifiers, CJK/Unicode entities, and numerical/temporal distortions (e.g., `$5M -> $50M`, `Q3 2025 -> Q4 2026`).
3. **Causal Fault Trees & Heterogeneous Multi-Model Blast Radius:** Separates `ROOT_CAUSE_ORIGIN` from `CASCADING_FAILURE` and `PASSTHROUGH_ESCAPED` nodes, resolving per-step model pricing (`o1`, `gpt-4o`, `claude-3.5-sonnet`, `llama-3.1`) while isolating unaffected parallel branches via directed graph BFS.
4. **AST-Aware XML / JSON / Markdown Prompt Auto-Diff Engine:** Contextually injects remediation constraints into `<constraints>`, `## Constraints`, or JSON/JSON Schema blocks with guaranteed well-formed output, idempotent deduplication, and contradicting-instruction conflict warnings.
5. **Enterprise Security, Multi-Tenancy & Compliance:** Enforces strict `tenant_id` / `org_id` isolation, HS256 JWT Bearer & scoped API key auth, NiceGUI Dashboard RBAC (`ADMIN`, `EDITOR`, `VIEWER`), and secure-by-default enterprise PII & secret redaction (PEM keys, DB URIs, cloud/AI tokens, SSN, IBAN, PAN, UK NINO, E.164 phones).
6. **Production Reliability, Cloud Blob Storage & Thin-Client SDK:** Crash-proof WAL ingestion ring buffer, fail-loud PostgreSQL/SQLite adapters, async analysis worker pool with webhooks, Prometheus `/metrics` SRE telemetry, out-of-order OTLP span stitching, automatic `>64KB` blob offloading (Local / S3 / GCS), and an ultra-lightweight thin-client SDK (`agentlens` / `agentlens-core`) with zero server dependencies.

---

## 2. Architecture: Evolution to v3.0.0 Enterprise

AgentLens evolved through four generational milestones:

```mermaid
flowchart LR
    P1["v0.1 Prototype<br/><i>Unshielded Logging<br/>Ad-Hoc LLM Judge</i>"] --> P2["v1.0.0 Production Core<br/><i>Fail-Safe Capture Envelope<br/>Deterministic 5-Tier Arbiter<br/>Indexed SQLite Storage</i>"]
    P2 --> P3["v2.0.0 Causal Engine<br/><i>Causal Fault Trees<br/>Blast Radius & Costing<br/>Prompt Auto-Diff & Visual DAG</i>"]
    P3 --> P4["v3.0.0 Enterprise (v2.1.0)<br/><i>Multi-Tenancy, RBAC & PII<br/>Kahn DAG, Drift & OTLP Stitching<br/>Cloud Blob Store & Thin-Client SDK</i>"]

    classDef proto fill:#fee2e2,stroke:#ef4444,stroke-width:1px,color:#991b1b;
    classDef v1 fill:#fef3c7,stroke:#f59e0b,stroke-width:2px,color:#92400e;
    classDef v2 fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e40af;
    classDef v3 fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#166534;

    class P1 proto;
    class P2 v1;
    class P3 v2;
    class P4 v3;
```

---

### Production Enterprise Architecture

AgentLens decouples ultra-lightweight client capture from durable multi-tenant ingestion, out-of-order OTLP stitching, external blob offloading, parallel deterministic analyzers, causal costing, AST-aware prompt remediation, and RBAC-protected presentation:

```mermaid
flowchart TB
    subgraph G_SDK["1. THIN-CLIENT SDK & OTLP INGESTION"]
        direction LR
        SDK["agentlens-core SDK<br/><i>@trace_agent · trace_run<br/>LangGraph · CrewAI · AutoGen</i>"]
        OTLP["OTLPSpanAggregator<br/><i>Out-of-Order Partitioned<br/>Span Stitching & Dedup</i>"]
    end

    subgraph G_CAPTURE["2. DURABLE TELEMETRY, PII & STORAGE"]
        direction TB
        PII["Enterprise PII & Secret Redactor<br/><i>PEM · DB URI · JWT · Cloud Keys · PII</i>"]
        WAL["WAL Ring Buffer & Worker<br/><i>Disk Spool · Overflow Spill</i>"]
        DB_SQL[("SQLite / PostgreSQL<br/><i>Tenant-Isolated · Fail-Loud</i>")]
        BLOB[("External Blob Store<br/><i>Local / S3 / GCS (&gt;64KB Offload)</i>")]

        SDK --> PII
        OTLP --> PII
        PII --> WAL
        WAL --> DB_SQL
        WAL -->|"&gt;64KB payloads → blob://"| BLOB
    end

    subgraph G_ANALYZERS["3. PARALLEL DETERMINISTIC ANALYZERS"]
        direction TB
        A_P1["Ground Truth Validator [P1]<br/><i>Expected Output Contract</i>"]
        A_P2["RuleEngine & Semantic Engines [P2]<br/><i>Code/i18n Entity &amp; Numeric Drift · NLI</i>"]
        A_P3["Kahn DAG Workflow & Info Loss [P3]<br/><i>Parallel Fork/Join · Cycle &amp; Oscillation Bounds</i>"]
        A_P4["Statistical Detector [P4]<br/><i>Per-Agent Latency &amp; Token Z-Scores</i>"]
    end

    DB_SQL --> A_P1
    DB_SQL --> A_P2
    DB_SQL --> A_P3
    DB_SQL --> A_P4

    subgraph G_ARBITER["4. ARBITER, CAUSALITY & AST REMEDIATION"]
        direction TB
        ARB["Deterministic 5-Tier Arbiter<br/><i>P1 &gt; P2 &gt; P3 &gt; P4 &gt; P5</i>"]
        CAUSAL["Causal Fault Tree & Blast Radius<br/><i>Heterogeneous Model Pricing · BFS Isolation</i>"]
        FIXER["AST-Aware PromptFixer<br/><i>XML · JSON · Markdown · Dedup · Conflicts</i>"]

        ARB --> CAUSAL
        ARB --> FIXER
    end

    A_P1 --> ARB
    A_P2 --> ARB
    A_P3 --> ARB
    A_P4 --> ARB

    subgraph G_DELIVERY["5. RBAC, SRE TELEMETRY & PRESENTATION"]
        direction TB
        DASH["NiceGUI RBAC Dashboard<br/><i>ADMIN / EDITOR / VIEWER · Visual DAG</i>"]
        REST["Scoped FastAPI REST & Webhooks<br/><i>JWT / API Keys · Async 202 Worker Pool</i>"]
        PROM["Prometheus SRE Exporter<br/><i>GET /metrics (OpenMetrics 0.0.4)</i>"]

        CAUSAL --> DASH
        FIXER --> DASH
        CAUSAL --> REST
        FIXER --> REST
        REST --> PROM
    end

    classDef sdkClass fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0369a1;
    classDef capClass fill:#f0fdf4,stroke:#16a34a,stroke-width:2px,color:#15803d;
    classDef anaClass fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#b45309;
    classDef arbClass fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#6d28d9;
    classDef delivClass fill:#fdf2f8,stroke:#db2777,stroke-width:2px,color:#be185d;

    class SDK,OTLP sdkClass;
    class PII,WAL,DB_SQL,BLOB capClass;
    class A_P1,A_P2,A_P3,A_P4 anaClass;
    class ARB,CAUSAL,FIXER arbClass;
    class DASH,REST,PROM delivClass;
```

---

### Architectural Comparison: Core vs. v3.0.0 Enterprise

| Dimension | Early Production Core | AgentLens v3.0.0 Enterprise |
|---|---|---|
| **SDK Packaging** | Monolithic install pulling UI & frameworks | **Thin-Client Core** (`pydantic`, `pyyaml`, `httpx`, `python-dotenv`) + `agentlens[server]` & PEP 562 lazy exports |
| **Security & Multi-Tenancy** | Single-tenant open endpoints | **Strict `tenant_id` Isolation**, HS256 JWT & scoped API keys, Dashboard RBAC, and Enterprise PII/Secret Redactor |
| **Ingestion & Storage** | Synchronous local SQLite writes | **Crash-Proof WAL Queue**, Fail-Loud PostgreSQL/SQLite adapters, OTLP Span Stitching, and **>64KB Cloud Blob Offloading (Local/S3/GCS)** |
| **Workflow & Semantic Analysis** | Linear chain checks & English proper-noun regex | **Kahn DAG & Cycle/Oscillation Bounds**, Code-Aware/Multilingual Entity Tracker, and Numerical/Temporal Drift Detection |
| **Cost & Blast Radius** | Flat uniform token pricing | **Heterogeneous Per-Step Model Costing** (`o1`, `gpt-4o`, `claude-3.5-sonnet`, `llama-3.1`) & Parallel Branch BFS Isolation |
| **Prompt Remediation** | Raw string append to prompt end | **AST-Aware XML / JSON / Markdown Injection**, Idempotent Deduplication & Contradiction Conflict Detection |
| **Execution & Observability** | Blocking `/analyze` & basic `/health` | **Async `202 Accepted` Worker Pool + Webhooks** & **Prometheus `/metrics` SRE Exposition** |

---

## 3. Quickstart

### Option A: Ultra-Lightweight Thin-Client SDK (Zero Server Dependencies)

```bash
# Install thin-client core only (pydantic, pyyaml, httpx, python-dotenv — no nicegui/fastapi/sqlalchemy/langchain)
pip install -e .
```

### Option B: Full Enterprise Server, Dashboard & CLI

```bash
# 1. Install full server & dashboard extras
pip install -e ".[server]"

# 2. Seed pre-computed zero-setup demo traces (PASS, Grounded P1, Heuristic P2/P3, Diff Pairs)
agentlens-seed

# 3. Launch the AgentLens RBAC interactive dashboard
agentlens-dashboard
```
Open **`http://localhost:8080`** in your browser.

*(Install optional framework/cloud extras as needed: `pip install -e ".[server,langchain,otlp,cloud]"` or `pip install -e ".[all]"`.)*

---

### Option C: One-Command Docker Setup

```bash
docker compose up --build
```
The NiceGUI dashboard and FastAPI REST endpoints are exposed at **`http://localhost:8080`**.  
Liveness/readiness is monitored via `GET http://localhost:8080/health` and SRE telemetry via `GET http://localhost:8080/metrics`.

---

## 4. Benchmark Accuracy & Regression Gates

AgentLens is continuously certified against the **50-trace Extended Enterprise Regression Suite** (`scripts/run_v2_1_regression.py` — combining the 20 frozen Day 43 baseline traces, 10 canonical multi-agent/demo traces, and 20 Enterprise multi-tenant, cyclic DAG, semantic drift, heterogeneous multi-model, OTLP stitched, blob-offloaded, and AST-prompt traces) and the **10-check Master Release Gate** (`scripts/verify_day82.py`):

| Evaluation Gate | Metric | Target | Verified Actual | Status |
|---|---|---|---|---|
| **50-Trace Extended Enterprise Suite** | **Exact Causal Attribution** | $\ge 90.0\%$ | **92.0%** (46/50) | **PASS** |
| **50-Trace Extended Enterprise Suite** | **Binary Failure Detection** | $100.0\%$ | **100.0%** (50/50) | **PASS** |
| **Enterprise Feature Corpus (20 Traces)** | **Attribution & Feature Checks** | $100.0\%$ | **20/20 exact · 9/9 checks** | **PASS** |
| **Day 43 Frozen Baseline** | **Attribution Preservation** | $\ge 80.0\%$ | **80.0%** (16/20, 0 regressions) | **PASS** |
| **Day 82 Master Release Gate** | **End-to-End Phase E–H Certification** | 10 / 10 | **10 / 10 passing** | **PASS** |
| **Test Coverage Gate** | **Repository Coverage (`--cov=.`)** | $\ge 75.0\%$ | **80.36%** | **PASS** |
| **Code Formatting & Lint (`ruff`)** | **Zero Defects Across Repo** | Clean | **0 errors · 0 diffs (248 files)** | **PASS** |

Continuous regression testing, linting, and type-checking are enforced on every push and PR via [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

---

## 5. Python SDK & CLI Quickstart

### Thin-Client Tracing SDK (< 10 Lines, Zero Server Libs Required)
```python
import agentlens


@agentlens.trace_agent(role="researcher")
def research(topic: str) -> dict:
    return {"findings": f"Verified notes on {topic} [1]", "source_count": 1}


@agentlens.trace_agent(role="writer")
def write(findings: dict) -> dict:
    return {"report": f"Summary: {findings['findings']}", "source_count": 1}


with agentlens.trace_run("my_pipeline") as run:
    write(research("Multi-Agent Causality"))
```

### Causal Analysis, Heterogeneous Costing & AST-Aware Prompt Patching
```python
import agentlens

# 1. Build causal fault tree & compute heterogeneous model blast radius
graph = agentlens.CausalGraphEngine().build_graph(run_trace, analysis_bundle=bundle)
blast = agentlens.BlastRadiusCalculator().calculate(
    run_trace, causal_graph=graph, analysis_bundle=bundle
)
print(f"Wasted Cost: ${blast.wasted_cost_usd:.4f} | Breakdown: {blast.model_cost_breakdown}")

# 2. Generate AST-aware XML/JSON/Markdown prompt remediation patch (with dedup & conflict checks)
patch = agentlens.PromptFixer().generate_patch(run_trace, analysis_bundle=bundle)
if patch:
    print(f"Format: {patch.prompt_format} | Target: {patch.injection_target}")
    print(patch.format_diff())
```

### CLI
```bash
# Run causal attribution analysis
agentlens causal run_failed_01

# Calculate heterogeneous financial blast radius
agentlens blast-radius run_failed_01

# Generate AST-aware prompt fix diff
agentlens patch run_failed_01

# Launch RBAC visual DAG dashboard
agentlens-dashboard
```

---

## 6. REST API & SRE Telemetry

AgentLens includes a scoped FastAPI REST service mounted at `/api`, `/v1`, `/health`, and `/metrics`:

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Liveness & readiness check (`status`, `db`, `llm`, `uptime_seconds`) |
| `GET` | `/metrics` | Prometheus / OpenMetrics 0.0.4 SRE telemetry exposition |
| `POST` | `/v1/traces` | OpenTelemetry OTLP ingestion (`?buffer=true` for partitioned span stitching) |
| `POST` | `/v1/traces/flush` | Flush and stitch buffered out-of-order OTLP spans into DAG traces |
| `GET` | `/api/runs` | Tenant-scoped paginated run list with verdict & filter support |
| `GET` | `/api/runs/{run_id}` | Full trace details with optional lazy blob hydration |
| `GET` | `/api/runs/{run_id}/verdict` | Final Arbiter verdict, blast radius, and AST remediation patch |
| `POST` | `/api/analyze/{run_id}` | Non-blocking async analysis (`202 Accepted` + webhook) or `?sync=true` |
| `GET` | `/api/jobs/{job_id}` | Poll background analysis worker job status and results |
| `GET` | `/api/metrics` | Aggregated latency, token, and run counts per agent |

Interactive Swagger documentation is available at `http://localhost:8080/docs`.

---

## 7. Project Documentation Index

- **[ARCHITECTURE.md](ARCHITECTURE.md)**: Deep dive into the Causal Engine, Blast Radius Calculator, AST Prompt Auto-Diff, Arbiter, and Pluggable Storage.
- **[docs/ARCHITECTURE_V2.md](docs/ARCHITECTURE_V2.md)**: Multi-phase roadmap, specifications, and architectural decisions.
- **[validation/REGRESSION_REPORT_V2_1.md](validation/REGRESSION_REPORT_V2_1.md)**: Full 50-trace Enterprise benchmark report and trace-by-trace breakdown.
- **[RULES.md](RULES.md)**: Exhaustive catalog of built-in deterministic detection rules (P1–P4).
- **[LIMITATIONS.md](LIMITATIONS.md)**: Benchmark error analysis, scope boundaries, and dual-fault tie-break dynamics.
- **[CONTRIBUTING.md](CONTRIBUTING.md)**: Developer setup, test guidelines, pre-commit hooks, and PR workflow.
- **[CHANGELOG.md](CHANGELOG.md)**: Complete release history.

---

## 8. License

AgentLens is open-source software licensed under the [MIT License](LICENSE).
