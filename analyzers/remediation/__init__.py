"""
analyzers/remediation — Automated Prompt Auto-Diff & Self-Healing Engine
========================================================================
Day 64 + Day 80: Automated prompt remediation generating targeted constraints,
AST-aware XML/JSON/Markdown contextual injection, deduplication, conflict
detection, GitHub-style unified diffs, and regression avoidance scoring.
"""

from __future__ import annotations

from .prompt_fixer import (
    ConstraintTemplate,
    InjectionResult,
    PromptFixer,
    PromptFormat,
    RemediationPatch,
    detect_prompt_conflicts,
    detect_prompt_format,
    inject_constraint_structured,
    is_duplicate_constraint,
)

__all__ = [
    "ConstraintTemplate",
    "InjectionResult",
    "PromptFixer",
    "PromptFormat",
    "RemediationPatch",
    "detect_prompt_conflicts",
    "detect_prompt_format",
    "inject_constraint_structured",
    "is_duplicate_constraint",
]
