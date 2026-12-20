"""
agentlens/integrations — Framework Auto-Instrumentation Integrations (Lazy)
===========================================================================
Day 58: LangGraph & LangChain (AgentLensCallbackHandler)
Day 59: CrewAI (AgentLensCrewHook) & AutoGen (AgentLensAutoGenHook)
Day 81: Lazy PEP 562 exports so thin-client imports never load optional
        framework SDKs until explicitly accessed.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .autogen import (
        AgentLensAutoGenHook as AgentLensAutoGenHook,
    )
    from .autogen import (
        AgentLensConversationTracer as AgentLensConversationTracer,
    )
    from .crewai import AgentLensCrewHook as AgentLensCrewHook
    from .langchain import AgentLensCallbackHandler as AgentLensCallbackHandler

_LAZY_INTEGRATIONS: dict[str, tuple[str, str]] = {
    "AgentLensCallbackHandler": (".langchain", "AgentLensCallbackHandler"),
    "AgentLensCrewHook": (".crewai", "AgentLensCrewHook"),
    "AgentLensAutoGenHook": (".autogen", "AgentLensAutoGenHook"),
    "AgentLensConversationTracer": (".autogen", "AgentLensConversationTracer"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_INTEGRATIONS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    rel_module, attr_name = target
    mod = importlib.import_module(rel_module, package=__name__)
    value = getattr(mod, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "AgentLensCallbackHandler",
    "AgentLensCrewHook",
    "AgentLensAutoGenHook",
    "AgentLensConversationTracer",
]
