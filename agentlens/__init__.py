"""
AgentLens v2.0 — Public Developer SDK (Thin-Client Core + Lazy Server Exports)
==============================================================================
Multi-Agent Failure Attribution, Trace Diffing & Explainability Platform.

Day 81 (Client SDK Packaging Decoupling):
  - `import agentlens`, `agentlens.trace_run(...)`, and `@agentlens.trace_agent`
    require ONLY ultra-lightweight core dependencies (`pydantic`, `pyyaml`,
    `httpx`, `python-dotenv`) and work cleanly without `nicegui`, `fastapi`,
    `sqlalchemy`, `alembic`, `langchain`, or `langgraph` installed.
  - Heavy server, dashboard, analyzer, and framework integration symbols are
    lazily resolved via PEP 562 module-level `__getattr__`.

Usage in under 5 lines of code:
    import agentlens

    @agentlens.trace_agent(role="researcher")
    def research(topic: str) -> dict:
        return {"findings": f"Notes on {topic}", "source_count": 3}

    @agentlens.trace_agent(role="writer")
    def write(findings: dict) -> dict:
        return {"report": f"Report on {findings}"}

    with agentlens.trace_run("my_pipeline") as run:
        write(research("Quantum Computing"))

    bundle = agentlens.evaluate_run(run)
    print(bundle.primary_cause, bundle.primary_agent)
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from capture.session import CaptureSession
from schema.models import (
    AgentStep,
    AnalysisBundle,
    FailureCategory,
    PriorityLevel,
    RunTrace,
    StepStatus,
    TokenUsage,
)
from schema.span import SpanType, TraceSpan

from .context_manager import TraceRunContext
from .decorator import trace_agent

if TYPE_CHECKING:
    from analyzers.arbiter import Arbiter as Arbiter
    from analyzers.causal import (
        BlastRadiusCalculator as BlastRadiusCalculator,
    )
    from analyzers.causal import (
        BlastRadiusReport as BlastRadiusReport,
    )
    from analyzers.causal import (
        CausalChain as CausalChain,
    )
    from analyzers.causal import (
        CausalGraph as CausalGraph,
    )
    from analyzers.causal import (
        CausalGraphEngine as CausalGraphEngine,
    )
    from analyzers.causal import (
        CausalNode as CausalNode,
    )
    from analyzers.causal import (
        CausalNodeState as CausalNodeState,
    )
    from analyzers.causal import (
        TokenPricing as TokenPricing,
    )
    from analyzers.detection.rule_engine import RuleEngine as RuleEngine
    from analyzers.remediation import (
        ConstraintTemplate as ConstraintTemplate,
    )
    from analyzers.remediation import (
        PromptFixer as PromptFixer,
    )
    from analyzers.remediation import (
        RemediationPatch as RemediationPatch,
    )
    from dashboard.dag_renderer import DAGRenderer as DAGRenderer
    from storage.db import DatabaseManager as DatabaseManager

    from .integrations.autogen import (
        AgentLensAutoGenHook as AgentLensAutoGenHook,
    )
    from .integrations.autogen import (
        AgentLensConversationTracer as AgentLensConversationTracer,
    )
    from .integrations.crewai import AgentLensCrewHook as AgentLensCrewHook
    from .integrations.langchain import (
        AgentLensCallbackHandler as AgentLensCallbackHandler,
    )

__version__ = "2.1.0"

logger = logging.getLogger("agentlens")

# Lazy-loaded server, analyzer, dashboard, and framework-integration symbols (PEP 562)
_LAZY_EXPORTS: dict[str, tuple[str, str, str]] = {
    # symbol: (module_path, attr_name, install_extra_hint)
    "Arbiter": ("analyzers.arbiter", "Arbiter", "server"),
    "RuleEngine": ("analyzers.detection.rule_engine", "RuleEngine", "server"),
    "BlastRadiusCalculator": ("analyzers.causal", "BlastRadiusCalculator", "server"),
    "BlastRadiusReport": ("analyzers.causal", "BlastRadiusReport", "server"),
    "CausalChain": ("analyzers.causal", "CausalChain", "server"),
    "CausalGraph": ("analyzers.causal", "CausalGraph", "server"),
    "CausalGraphEngine": ("analyzers.causal", "CausalGraphEngine", "server"),
    "CausalNode": ("analyzers.causal", "CausalNode", "server"),
    "CausalNodeState": ("analyzers.causal", "CausalNodeState", "server"),
    "TokenPricing": ("analyzers.causal", "TokenPricing", "server"),
    "ConstraintTemplate": ("analyzers.remediation", "ConstraintTemplate", "server"),
    "PromptFixer": ("analyzers.remediation", "PromptFixer", "server"),
    "RemediationPatch": ("analyzers.remediation", "RemediationPatch", "server"),
    "DAGRenderer": ("dashboard.dag_renderer", "DAGRenderer", "server"),
    "DatabaseManager": ("storage.db", "DatabaseManager", "server"),
    "AgentLensCallbackHandler": (
        "agentlens.integrations.langchain",
        "AgentLensCallbackHandler",
        "langchain",
    ),
    "AgentLensCrewHook": ("agentlens.integrations.crewai", "AgentLensCrewHook", "crewai"),
    "AgentLensAutoGenHook": (
        "agentlens.integrations.autogen",
        "AgentLensAutoGenHook",
        "autogen",
    ),
    "AgentLensConversationTracer": (
        "agentlens.integrations.autogen",
        "AgentLensConversationTracer",
        "autogen",
    ),
}

# Global SDK Configuration State
_SDK_CONFIG: dict[str, Any] = {
    "initialized": False,
    "storage_path": None,
    "auto_evaluate": False,
    "endpoint": None,
    "api_key": None,
}


def __getattr__(name: str) -> Any:
    """Lazily resolve heavy server/analyzer/integration exports on first access (PEP 562)."""
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_path, attr_name, extra = target
    try:
        mod = importlib.import_module(module_path)
    except ImportError as exc:
        raise ImportError(
            f"`agentlens.{name}` requires optional dependencies from `agentlens[{extra}]`. "
            f'Install with: pip install "agentlens[{extra}]"'
        ) from exc
    value = getattr(mod, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Include lazy exports in dir(agentlens) for interactive discovery."""
    return sorted(set(globals()) | set(__all__) | set(_LAZY_EXPORTS))


def _module_available(module_name: str) -> bool:
    """Return True if `module_name` is importable without eagerly importing it."""
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def get_capabilities() -> dict[str, bool]:
    """
    Report which optional AgentLens capabilities are available in the current environment
    without eagerly importing server or framework packages.
    """
    return {
        "core": True,
        "server": _module_available("fastapi") and _module_available("nicegui"),
        "dashboard": _module_available("nicegui"),
        "api": _module_available("fastapi"),
        "migrations": _module_available("alembic") and _module_available("sqlalchemy"),
        "langchain": _module_available("langchain_core") or _module_available("langchain"),
        "crewai": _module_available("crewai"),
        "autogen": _module_available("autogen"),
        "otlp": _module_available("opentelemetry"),
        "semantic": _module_available("sentence_transformers"),
    }


def init(
    storage_path: str | Path | None = None,
    db_path: str | Path | None = None,
    auto_evaluate: bool = False,
    async_logging: bool = True,
    endpoint: str | None = None,
    api_key: str | None = None,
) -> None:
    """
    Initialize global AgentLens SDK configuration.

    Supports both thin-client remote ingestion (`endpoint`, `api_key`) with zero
    server dependencies and local SQLite persistence (`db_path` / `storage_path`).

    Args:
        storage_path: Path to database file or directory.
        db_path: Explicit SQLite database path.
        auto_evaluate: Automatically run Arbiter analysis when trace_run completes.
        async_logging: Enable non-blocking asynchronous trace telemetry ingestion.
        endpoint: Optional remote AgentLens API endpoint URL for thin-client shipping.
        api_key: Optional scoped API key for remote ingestion.
    """
    import os

    target_path = db_path or storage_path
    if target_path:
        from storage.db import DatabaseManager

        os.environ["DB_PATH"] = str(target_path)
        db = DatabaseManager(db_path=Path(target_path))
        db.initialize()
        _SDK_CONFIG["storage_path"] = str(target_path)

    if endpoint:
        os.environ["AGENTLENS_ENDPOINT"] = endpoint
        _SDK_CONFIG["endpoint"] = endpoint

    if api_key:
        os.environ["AGENTLENS_API_KEY"] = api_key
        _SDK_CONFIG["api_key"] = api_key

    _SDK_CONFIG["auto_evaluate"] = auto_evaluate
    _SDK_CONFIG["initialized"] = True
    logger.info(
        "AgentLens SDK v%s initialized (storage=%s, endpoint=%s)",
        __version__,
        target_path,
        endpoint,
    )


def trace_run(
    workflow: str = "default_workflow",
    run_id: str | None = None,
    expected_output: Any = None,
    sync: bool | None = None,
) -> TraceRunContext:
    """
    Context manager managing the lifecycle of an agent execution trace.

    Usage:
        with agentlens.trace_run("document_pipeline") as run:
            agent1()
            agent2()
    """
    return TraceRunContext(
        workflow=workflow,
        run_id=run_id,
        expected_output=expected_output,
        sync=sync,
    )


def get_current_trace() -> RunTrace | None:
    """Return the active RunTrace for the current execution context, or None."""
    return CaptureSession.get_current_trace()


def evaluate_run(
    trace: RunTrace | str | None = None,
    *,
    db_path: str | Path | None = None,
) -> AnalysisBundle:
    """
    Evaluate an agent trace using the Arbiter and deterministic RuleEngine.

    Args:
        trace: RunTrace instance, run_id string, or None (evaluates active trace).
        db_path: Optional path to SQLite database when loading by run_id string.

    Returns:
        AnalysisBundle containing the primary root cause, priority level, and primary agent.
    """
    trace_to_evaluate: RunTrace | None = None

    if isinstance(trace, RunTrace):
        trace_to_evaluate = trace
    elif isinstance(trace, str):
        from storage.db import DatabaseManager

        db = DatabaseManager(db_path=Path(db_path)) if db_path else DatabaseManager()
        run_row = db.get_run(trace)
        if not run_row:
            raise ValueError(f"Run ID '{trace}' not found in database.")
        raw_json = run_row.get("trace_json")
        if not raw_json:
            raise ValueError(f"Run ID '{trace}' contains no trace_json payload.")
        trace_to_evaluate = RunTrace.model_validate_json(raw_json)
    elif trace is None:
        trace_to_evaluate = get_current_trace()

    if trace_to_evaluate is None:
        raise ValueError("No trace provided and no active trace session found.")

    from analyzers.arbiter import Arbiter
    from analyzers.detection.rule_engine import RuleEngine

    rule_engine = RuleEngine()
    analysis_res = rule_engine.analyze(trace_to_evaluate)
    arbiter = Arbiter()
    bundle = arbiter.run(run_id=trace_to_evaluate.run_id, evidence=analysis_res.evidence)
    return bundle


__all__ = [
    "__version__",
    "init",
    "get_capabilities",
    "trace_run",
    "trace_agent",
    "AgentLensCallbackHandler",
    "AgentLensCrewHook",
    "AgentLensAutoGenHook",
    "AgentLensConversationTracer",
    "get_current_trace",
    "evaluate_run",
    "RunTrace",
    "AgentStep",
    "TraceSpan",
    "SpanType",
    "AnalysisBundle",
    "FailureCategory",
    "PriorityLevel",
    "StepStatus",
    "TokenUsage",
    "CausalNodeState",
    "CausalNode",
    "CausalChain",
    "CausalGraph",
    "CausalGraphEngine",
    "BlastRadiusCalculator",
    "BlastRadiusReport",
    "TokenPricing",
    "ConstraintTemplate",
    "PromptFixer",
    "RemediationPatch",
    "DAGRenderer",
]
