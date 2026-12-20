"""
schema/models.py — AgentLens Canonical Trace Schema
=====================================================
All Pydantic v2 models that define the data contracts for the entire system.
Every layer — Capture, Normalizer, Analyzers, Arbiter, Dashboard — reads and
writes these models. Nothing passes raw dicts between layers.

Schema version: 1.0  (stamped on every record)

Models defined here:
    RunTrace         — top-level container for a full workflow run
    AgentStep        — a single agent invocation (atomic unit of analysis)
    WorkflowState    — shared pipeline state between agents
    HandoffState     — before/after state snapshot at each agent handoff
    AnalysisBundle   — Arbiter's final verdict (what the LLM Explainer sees)
    EvidenceRecord   — a single piece of evidence from any analyzer
    RuleMatch        — a fired rule from the rule engine or validators
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_serializer

# ─────────────────────────────────────────────────────────────────────────────
# Schema Version — stamped on every record
# ─────────────────────────────────────────────────────────────────────────────

SCHEMA_VERSION = "1.0"


# ─────────────────────────────────────────────────────────────────────────────
# Enums
# ─────────────────────────────────────────────────────────────────────────────


class StepStatus(StrEnum):
    """Execution outcome of a single agent step or overall run."""

    SUCCESS = "SUCCESS"
    FAILURE = "FAILURE"
    ERROR = "ERROR"
    SKIPPED = "SKIPPED"


class NodeType(StrEnum):
    """The type of node in the LangGraph pipeline."""

    LLM = "llm"
    TOOL = "tool"
    ROUTER = "router"
    HUMAN = "human"


class FailureCategory(StrEnum):
    """
    Four-category failure taxonomy from the architecture spec.
    Every verdict maps to exactly one of these.

    - EXECUTION:    tool timeout, API error, crash, missing output
    - REASONING:    hallucination, wrong facts, missed sources
    - WORKFLOW:     information loss in handoff, skipped node, state mutation
    - VERIFICATION: verifier approved a bad answer
    - UNKNOWN:      no evidence matched (P5 — Arbiter fallback)
    """

    EXECUTION = "execution"
    REASONING = "reasoning"
    WORKFLOW = "workflow"
    VERIFICATION = "verification"
    PERFORMANCE = "performance"
    UNKNOWN = "unknown"


class PriorityLevel(StrEnum):
    """
    Arbiter priority levels — determines which evidence wins in a conflict.
    Tie-break: same-priority ties resolved by rule_id ascending.

    P1: ground_truth_mismatch  — expected_output present and output differs
    P2: rule_match             — deterministic rule fired
    P3: workflow_violation     — workflow validator flagged handoff issue
    P4: statistical_anomaly    — metrics analyzer detected outlier
    P5: unknown                — no evidence matched
    """

    P1 = "P1"
    P2 = "P2"
    P3 = "P3"
    P4 = "P4"
    P5 = "P5"


class EvidenceSource(StrEnum):
    """Which analyzer produced an EvidenceRecord."""

    RULE_ENGINE = "rule_engine"
    WORKFLOW_VALIDATOR = "workflow_validator"
    CONSISTENCY_VALIDATOR = "consistency_validator"
    METRICS_ANALYZER = "metrics_analyzer"
    STATISTICAL_ANOMALY = "statistical_anomaly"  # Day 27 — P4 stddev outlier detector
    EVIDENCE_EXTRACTION = "evidence_extraction"
    DIFF_ENGINE = "diff_engine"
    GROUND_TRUTH = "ground_truth"


class RuleSeverity(StrEnum):
    """How serious a rule match is — used for dashboard display priority."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


# ─────────────────────────────────────────────────────────────────────────────
# Sub-models (building blocks used inside the main models)
# ─────────────────────────────────────────────────────────────────────────────


class TokenUsage(BaseModel):
    """Token counts for a single agent step."""

    prompt: int = 0
    completion: int = 0
    total: int = 0

    def model_post_init(self, __context: Any) -> None:
        """Auto-compute total if not explicitly provided."""
        if self.total == 0 and (self.prompt > 0 or self.completion > 0):
            object.__setattr__(self, "total", self.prompt + self.completion)


class GenerationParams(BaseModel):
    """LLM generation parameters captured per step."""

    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 2048
    seed: int | None = None


# ─────────────────────────────────────────────────────────────────────────────
# Model 1: HandoffState
# ─────────────────────────────────────────────────────────────────────────────


class HandoffState(BaseModel):
    """
    Records the shared state at each agent handoff.

    This three-field snapshot is what makes information-loss detection possible:
        input_state:    what the agent received from the previous agent
        filtered_state: what it selected / processed internally
        output_state:   what it passed forward to the next agent

    Comparing input_state vs output_state reveals dropped keys, mutated values,
    and silent context loss — failure modes invisible in plain input/output logs.
    """

    input_state: dict[str, Any] = Field(
        default_factory=dict, description="State received from the previous agent or pipeline entry"
    )
    filtered_state: dict[str, Any] = Field(
        default_factory=dict,
        description="Intermediate state after agent's internal filtering/processing",
    )
    output_state: dict[str, Any] = Field(
        default_factory=dict, description="State passed forward to the next agent"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Model 2: WorkflowState
# ─────────────────────────────────────────────────────────────────────────────


class WorkflowState(BaseModel):
    """
    The shared state object flowing through the entire LangGraph pipeline.
    Captured at the workflow level (not per individual step).

    Used by the Workflow Validator to detect graph-level anomalies:
    skipped nodes, unexpected transitions, missing required keys.
    """

    schema_version: str = Field(
        default=SCHEMA_VERSION, description="Schema version — stamped on every record"
    )
    run_id: str = Field(description="Shared run identifier across all steps")
    step_index: int = Field(description="Position of this state snapshot in the workflow")
    state_data: dict[str, Any] = Field(
        default_factory=dict,
        description="The full LangGraph state dict at this point in the pipeline",
    )
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


# ─────────────────────────────────────────────────────────────────────────────
# Model 3: AgentStep
# ─────────────────────────────────────────────────────────────────────────────


class AgentStep(BaseModel):
    """
    A single agent invocation — the atomic unit of analysis in AgentLens.

    Captured by the @trace_step decorator on every agent call.
    Fields map directly to the Canonical Trace Schema (Appendix A of the ARD).

    The handoff field is the key differentiator from plain input/output logging:
    it records the full state transformation, enabling information-loss detection.
    """

    schema_version: str = Field(default=SCHEMA_VERSION)
    run_id: str = Field(description="Links this step to its parent RunTrace")
    step: int = Field(description="Sequential step number within the run (1-indexed)")
    agent: str = Field(description="Agent name, e.g. 'researcher', 'writer', 'verifier'")
    node_type: NodeType = Field(default=NodeType.LLM)
    tenant_id: str = Field(
        default="default", description="Tenant identifier for multi-tenant isolation"
    )
    org_id: str = Field(
        default="default", description="Organization identifier for multi-tenant grouping"
    )

    # Input / output
    input: str = Field(default="", description="Raw input passed to this agent")
    output: str = Field(default="", description="Raw output produced by this agent")
    expected_output: str | None = Field(
        default=None,
        description="Ground-truth expected output, if available (enables P1 grounded evaluation)",
    )

    # Prompt details
    prompt: str = Field(default="", description="User-turn prompt sent to the LLM")
    system_prompt: str = Field(default="", description="System prompt sent to the LLM")
    model: str = Field(default="", description="Model ID used for this step")
    generation_params: GenerationParams = Field(default_factory=GenerationParams)

    # Performance metrics
    latency_ms: float = Field(default=0.0, description="Wall-clock time for this step in ms")
    tokens: TokenUsage = Field(default_factory=TokenUsage)

    # Tool usage
    tool_calls: list[dict[str, Any]] = Field(
        default_factory=list, description="List of tool invocations made during this step"
    )

    # Handoff — captures state transformation (not just input/output)
    handoff: HandoffState = Field(default_factory=HandoffState)

    # Graph relationships & Reflection loops
    parent_step: str | None = Field(
        default=None, description="Step ID of the agent that produced input to this step"
    )
    child_step: str | None = Field(
        default=None, description="Step ID of the agent that will receive this step's output"
    )
    iteration_index: int = Field(
        default=0, description="0-indexed loop iteration index for reflection cycles"
    )

    # Status
    status: StepStatus = Field(default=StepStatus.SUCCESS)
    error: str | None = Field(
        default=None, description="Error message if status is FAILURE or ERROR"
    )
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_serializer("timestamp")
    def serialize_timestamp(self, v: datetime) -> str:
        return v.isoformat()

    model_config = {}


# ─────────────────────────────────────────────────────────────────────────────
# Model 4: RunTrace
# ─────────────────────────────────────────────────────────────────────────────


class RunTrace(BaseModel):
    """
    Top-level container for a complete workflow execution.

    One RunTrace groups all AgentSteps under a shared run_id.
    Stored as a JSON blob in data/traces/ and indexed in SQLite.

    The trace_path field links the SQLite record to its full JSON payload,
    keeping traces portable and human-readable while SQLite handles queries.
    """

    schema_version: str = Field(default=SCHEMA_VERSION)
    run_id: str = Field(
        default_factory=lambda: f"run_{uuid.uuid4().hex[:8]}",
        description="Unique run identifier, e.g. 'run_8f21ac'",
    )
    workflow: str = Field(description="Workflow name, e.g. 'research_report_pipeline'")
    tenant_id: str = Field(
        default="default", description="Tenant identifier for multi-tenant isolation"
    )
    org_id: str = Field(
        default="default", description="Organization identifier for multi-tenant grouping"
    )
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(UTC), description="When this run started"
    )

    # All steps in this run, in order (legacy linear representation)
    steps: list[AgentStep] = Field(default_factory=list)

    # Hierarchical OpenInference span DAG representation (v2.0)
    spans: list[TraceSpan] = Field(
        default_factory=list,
        description="Hierarchical OpenInference span DAG representation",
    )

    # Aggregate metrics (computed after capture)
    total_latency_ms: float = Field(default=0.0)
    total_tokens: int = Field(default=0)
    status: StepStatus = Field(
        default=StepStatus.SUCCESS, description="Overall run status — FAILURE if any step failed"
    )

    # Ground truth (optional — enables P1 grounded evaluation in Arbiter)
    expected_output: str | None = Field(
        default=None, description="Expected final output for this run, if labeled"
    )

    # Storage reference
    trace_path: str | None = Field(
        default=None, description="Relative path to the full JSON trace blob in data/traces/"
    )

    def ensure_spans(self) -> list[TraceSpan]:
        """Ensure `self.spans` is populated from `self.steps` if currently empty."""
        if not self.spans and self.steps:
            from schema.span import steps_to_spans

            self.spans = steps_to_spans(self.steps, self.run_id)
        return self.spans

    def ensure_steps(self) -> list[AgentStep]:
        """Ensure `self.steps` is populated from `self.spans` if currently empty."""
        if not self.steps and self.spans:
            from schema.span import spans_to_steps

            self.steps = spans_to_steps(self.spans, self.run_id)
        return self.steps

    @field_serializer("timestamp")
    def serialize_timestamp(self, v: datetime) -> str:
        return v.isoformat()

    model_config = {}


# ─────────────────────────────────────────────────────────────────────────────
# Model 5: RuleMatch
# ─────────────────────────────────────────────────────────────────────────────


class RuleMatch(BaseModel):
    """
    A single fired rule from the rule engine or validators.

    Produced by:
        rule_engine.py          → Execution, Reasoning, Verification rules
        workflow_validator.py   → Workflow rules (handoff, skipped nodes)
        consistency_validator.py → Verification rules (verifier approved bad answer)

    Consumed by the Arbiter as P2 or P3 evidence.
    """

    rule_id: str = Field(description="Unique rule identifier, e.g. 'R-WF-001'")
    rule_version: str = Field(default="1.0.0", description="Version of the rule that fired")
    category: FailureCategory = Field(description="Which failure category this rule belongs to")
    description: str = Field(description="Human-readable description of what was detected")
    severity: RuleSeverity = Field(default=RuleSeverity.MEDIUM)
    agent: str | None = Field(
        default=None, description="Which agent triggered this rule (if attributable)"
    )
    step: int | None = Field(default=None, description="Which step index triggered this rule")
    evidence_detail: str | None = Field(
        default=None,
        description="Specific detail about what was found, e.g. 'sources dropped: 10 → 3'",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Model 6: EvidenceRecord
# ─────────────────────────────────────────────────────────────────────────────


class EvidenceRecord(BaseModel):
    """
    A single piece of evidence from any analyzer.

    The Arbiter collects EvidenceRecords from all analyzers and resolves
    them into a single verdict using the P1–P5 priority system.

    Standardizing all evidence into this shape means the Arbiter compares
    apples to apples — it doesn't need to know which analyzer produced what.
    """

    source: EvidenceSource = Field(description="Which analyzer produced this evidence")
    description: str = Field(description="What was found")
    value: Any = Field(
        default=None, description="Numeric value, boolean, or string — the raw finding"
    )
    rule_match: RuleMatch | None = Field(
        default=None, description="Populated when source is rule_engine or a validator"
    )
    agent: str | None = Field(
        default=None, description="Which agent this evidence is attributed to"
    )
    step: int | None = Field(default=None, description="Which step this evidence came from")
    confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Confidence 0.0–1.0; deterministic rules = 1.0, statistical = variable",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Model 7: BlastRadiusReport
# ─────────────────────────────────────────────────────────────────────────────


class BlastRadiusReport(BaseModel):
    """
    Quantified blast radius report measuring computational and financial waste.
    Calculated by BlastRadiusCalculator (Phase D Day 63).
    """

    schema_version: str = Field(default=SCHEMA_VERSION)
    run_id: str = Field(description="Run ID of the evaluated trace")
    root_cause_agent: str | None = Field(
        default=None,
        description="Agent name responsible for originating the failure",
    )
    root_cause_node_id: str | None = Field(
        default=None,
        description="Node identifier where the fault originated",
    )
    tainted_steps_ratio: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Fraction of total workflow steps executed with corrupted state (0.0 to 1.0)",
    )
    total_steps: int = Field(default=0, description="Total steps or spans in the workflow")
    tainted_steps_count: int = Field(default=0, description="Count of tainted steps/spans executed")
    wasted_tokens: TokenUsage = Field(
        default_factory=TokenUsage,
        description="Tokens consumed by downstream tainted steps",
    )
    wasted_cost_usd: float = Field(
        default=0.0,
        ge=0.0,
        description="Estimated USD financial waste from running tainted operations",
    )
    wasted_latency_ms: float = Field(
        default=0.0,
        ge=0.0,
        description="Wall-clock milliseconds spent computing tainted steps",
    )
    impacted_agents: list[str] = Field(
        default_factory=list,
        description="Names of downstream victim agents tainted by the failure",
    )
    pricing_model: str = Field(
        default="default",
        description="Pricing model or preset used to calculate financial impact",
    )
    model_cost_breakdown: dict[str, float] = Field(
        default_factory=dict,
        description="Per-model USD financial waste breakdown for heterogeneous workflows (Day 77)",
    )
    summary: str = Field(
        default="",
        description="Human-readable summary of the computational and financial impact",
    )

    def format_summary(self) -> str:
        """Return formatted multi-line summary of the blast radius."""
        if self.tainted_steps_count == 0:
            return f"Run {self.run_id}: Clean execution. Zero computational waste ($0.00 USD, 0 tokens)."

        return (
            f"Blast Radius Impact (Run: {self.run_id}):\n"
            f"  - Root Cause Agent    : {self.root_cause_agent or 'Unknown'}\n"
            f"  - Tainted Steps Ratio : {self.tainted_steps_count}/{self.total_steps} ({self.tainted_steps_ratio:.1%})\n"
            f"  - Wasted Cost (USD)   : ${self.wasted_cost_usd:.6f}\n"
            f"  - Wasted Tokens       : {self.wasted_tokens.total:,} "
            f"(Prompt: {self.wasted_tokens.prompt:,}, Completion: {self.wasted_tokens.completion:,})\n"
            f"  - Wasted Latency      : {self.wasted_latency_ms:,.1f} ms\n"
            f"  - Impacted Agents     : {', '.join(self.impacted_agents) if self.impacted_agents else 'None'}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Model 8: RemediationPatch
# ─────────────────────────────────────────────────────────────────────────────


class RemediationPatch(BaseModel):
    """
    Automated prompt remediation recommendation generated by PromptFixer (Day 64).
    Contains targeted constraint injections and a GitHub-style unified diff.
    """

    schema_version: str = Field(default=SCHEMA_VERSION)
    run_id: str = Field(description="Run ID of the evaluated trace")
    agent: str = Field(description="Target agent requiring prompt modification")
    rule_id: str | None = Field(
        default=None,
        description="Fired rule ID that triggered this remediation (e.g. 'R-IL-001')",
    )
    category: FailureCategory = Field(
        default=FailureCategory.UNKNOWN,
        description="Failure category requiring remediation",
    )
    constraint_type: str = Field(
        default="GENERIC_GUARD",
        description="Type of constraint (e.g. SOURCE_PRESERVATION, ENTITY_FIDELITY)",
    )
    target_prompt_type: str = Field(
        default="system",
        description="Which prompt tier to modify ('system' or 'user')",
    )
    original_prompt_snippet: str = Field(
        default="",
        description="Original prompt baseline before remediation",
    )
    recommended_constraint: str = Field(
        default="",
        description="Specific constraint text to add to the agent prompt",
    )
    diff_patch: str = Field(
        default="",
        description="Unified GitHub-diff formatted prompt patch",
    )
    confidence: float = Field(
        default=0.9,
        ge=0.0,
        le=1.0,
        description="Confidence that this patch resolves the failure mode",
    )
    regression_risk: float = Field(
        default=0.1,
        ge=0.0,
        le=1.0,
        description="Estimated risk that this constraint affects clean execution",
    )
    explanation: str = Field(
        default="",
        description="Human-readable rationale for why this patch prevents the error",
    )
    historical_reference_run_id: str | None = Field(
        default=None,
        description="Optional clean historical run ID used as baseline comparator",
    )
    applied: bool = Field(
        default=False,
        description="Whether this remediation patch has been applied to configuration",
    )
    # Day 80 — Structured XML/JSON/Markdown AST-aware remediation metadata
    prompt_format: str = Field(
        default="plain",
        description="Detected prompt syntax format ('xml', 'json', 'markdown', or 'plain')",
    )
    injection_target: str | None = Field(
        default=None,
        description="Contextual AST target where the constraint was injected (e.g. '<constraints>', '## Constraints', '$.constraints')",
    )
    duplicate_suppressed: bool = Field(
        default=False,
        description="True when an equivalent constraint was already present and duplicate injection was suppressed",
    )
    conflict_warnings: list[str] = Field(
        default_factory=list,
        description="Warnings raised when the recommended constraint contradicts existing prompt instructions",
    )

    def format_diff(self) -> str:
        """Return formatted unified diff string."""
        return self.diff_patch

    def format_summary(self) -> str:
        """Return human-readable summary of the remediation patch."""
        rule_str = f" | Rule: {self.rule_id}" if self.rule_id else ""
        lines = [
            f"Remediation Patch (Agent: {self.agent}{rule_str}):",
            f"  - Constraint Type  : {self.constraint_type}",
            f"  - Target Prompt    : {self.target_prompt_type.upper()}",
            f"  - Prompt Format    : {self.prompt_format.upper()}",
            f"  - Confidence       : {self.confidence:.0%}",
            f"  - Regression Risk  : {self.regression_risk:.0%}",
        ]
        if self.injection_target:
            lines.append(f"  - Injection Target : {self.injection_target}")
        if self.duplicate_suppressed:
            lines.append("  - Duplicate Status : SUPPRESSED (constraint already present)")
        if self.conflict_warnings:
            lines.append(f"  - Conflict Warnings: {len(self.conflict_warnings)} detected")
            for warn in self.conflict_warnings:
                lines.append(f"      * {warn}")
        lines.append(f"  - Recommended Fix  :\n    {self.recommended_constraint}")
        return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Model 9: AnalysisBundle
# ─────────────────────────────────────────────────────────────────────────────


class AnalysisBundle(BaseModel):
    """
    The Arbiter's final output — the complete analysis verdict for one run.

    CRITICAL: This is the ONLY thing the LLM Explainer ever sees.
    The LLM never touches the raw RunTrace or AgentStep data.
    This is the architectural property that makes verdicts trustworthy:
    the model explains what deterministic analysis established, not what it guesses.

    The 'grounded' flag is the most important field for trust:
        True  → verdict backed by expected_output comparison (P1 evidence)
        False → verdict is heuristic only (P2–P5), hedging language should be used
    """

    schema_version: str = Field(default=SCHEMA_VERSION)
    run_id: str = Field(description="Links this bundle to its RunTrace")
    tenant_id: str = Field(
        default="default", description="Tenant identifier for multi-tenant isolation"
    )
    org_id: str = Field(
        default="default", description="Organization identifier for multi-tenant grouping"
    )

    # Arbiter verdict
    primary_cause: FailureCategory = Field(description="The single most likely failure category")
    priority_level: PriorityLevel = Field(
        description="Which priority tier produced the primary cause"
    )
    grounded: bool = Field(description="True if expected_output was available for comparison")

    # Evidence used to reach the verdict
    evidence: list[EvidenceRecord] = Field(
        default_factory=list, description="All evidence records considered by the Arbiter"
    )
    rule_matches: list[RuleMatch] = Field(
        default_factory=list, description="All rules that fired during analysis"
    )

    # Attribution
    primary_agent: str | None = Field(
        default=None, description="Which agent is most responsible for the primary cause"
    )

    # Causal & Blast Radius Impact (Phase D, Days 62–63)
    blast_radius: BlastRadiusReport | None = Field(
        default=None,
        description="Quantified computational & financial waste from the root cause failure",
    )

    # Automated Prompt Remediation (Phase D, Day 64)
    remediation_patch: RemediationPatch | None = Field(
        default=None,
        description="Automated prompt auto-diff and self-healing recommendation",
    )

    # LLM Explainer output (populated after explanation step)
    summary: str | None = Field(
        default=None, description="LLM-generated root cause summary (filled by explanation layer)"
    )
    suggested_fix: str | None = Field(
        default=None, description="LLM-generated suggested fix (filled by explanation layer)"
    )

    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_serializer("timestamp")
    def serialize_timestamp(self, v: datetime) -> str:
        return v.isoformat()

    model_config = {}


# Resolve circular type references for RunTrace.spans
from schema.span import TraceSpan  # noqa: E402

RunTrace.model_rebuild()
