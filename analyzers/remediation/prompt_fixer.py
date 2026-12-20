"""
analyzers/remediation/prompt_fixer.py — Automated Prompt Auto-Diff Engine
==========================================================================
Day 64 + Day 80 (Structured XML/JSON/Markdown AST-Aware Remediation):
Generates targeted prompt constraints, GitHub-style unified diffs, and
regression-avoidance scores by comparing failed agent runs against
historical clean executions.

Day 80 Enhancements:
  - PromptFormat detection (XML, JSON / JSON Schema, Markdown, Plain).
  - AST-aware contextual injection into matching `<constraints>` / `<rules>`
    XML blocks, `## Constraints` Markdown sections, or JSON prompt/schema keys,
    guaranteeing well-formed XML/JSON output and clean surgical diffs.
  - Prompt deduplication preventing duplicate constraint injection (idempotent).
  - Instruction conflict detection warning when a proposed constraint
    contradicts existing prompt directives.

Classes & Helpers:
  - PromptFormat: Detected prompt syntax format enum.
  - InjectionResult: Structured outcome of AST-aware constraint injection.
  - ConstraintTemplate: Definition of a targeted constraint rule.
  - PromptFixer: Engine that analyzes failures and generates RemediationPatches.
"""

from __future__ import annotations

import copy
import difflib
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any
from xml.sax.saxutils import escape as xml_escape

from schema.models import (
    AgentStep,
    AnalysisBundle,
    FailureCategory,
    RemediationPatch,
    RuleMatch,
    RunTrace,
    StepStatus,
)
from storage.db import DatabaseManager


class PromptFormat(StrEnum):
    """Detected syntax structure of an agent system prompt."""

    XML = "xml"
    JSON = "json"
    MARKDOWN = "markdown"
    PLAIN = "plain"


@dataclass(frozen=True)
class InjectionResult:
    """Structured result of AST-aware prompt constraint injection."""

    remediated_prompt: str
    prompt_format: PromptFormat
    injection_target: str | None = None
    duplicate_suppressed: bool = False
    conflict_warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ConstraintTemplate:
    """A parameterized prompt constraint template."""

    constraint_type: str
    rule_prefix: str
    category: FailureCategory
    name: str
    constraint_text: str
    explanation: str
    default_regression_risk: float = 0.10


# ─────────────────────────────────────────────────────────────────────────────
# Built-in Targeted Constraint Catalog
# ─────────────────────────────────────────────────────────────────────────────

CONSTRAINT_CATALOG: list[ConstraintTemplate] = [
    ConstraintTemplate(
        constraint_type="SOURCE_PRESERVATION",
        rule_prefix="R-IL",
        category=FailureCategory.REASONING,
        name="Source Citation & Evidence Retention",
        constraint_text=(
            "CRITICAL CONSTRAINT: You must preserve all source citations ([1], [2], ...) "
            "and retain all factual claims and numerical figures from the input research findings. "
            "Do not omit, condense away, or drop any verified sources."
        ),
        explanation=(
            "Forces the synthesizer agent to retain all citations and facts from upstream gatherers, "
            "directly preventing information loss failures (R-IL)."
        ),
        default_regression_risk=0.05,
    ),
    ConstraintTemplate(
        constraint_type="ENTITY_FIDELITY",
        rule_prefix="R-HL",
        category=FailureCategory.REASONING,
        name="Closed-Domain Grounding & Entity Fidelity",
        constraint_text=(
            "CRITICAL CONSTRAINT: Strictly ground your synthesis on the provided context only. "
            "Do not introduce external named entities, unverified companies, or facts not present "
            "in the input. If information is missing, state that it is unavailable."
        ),
        explanation=(
            "Enforces closed-domain hallucination boundaries, forbidding the agent from hallucinating "
            "or inventing entities not present in input context (R-HL)."
        ),
        default_regression_risk=0.08,
    ),
    ConstraintTemplate(
        constraint_type="CONTRADICTION_GUARD",
        rule_prefix="R-CT",
        category=FailureCategory.REASONING,
        name="Logical Premise & Consistency Guard",
        constraint_text=(
            "CRITICAL CONSTRAINT: Do not contradict any established premise or finding from "
            "upstream agent outputs. Ensure logical entailment with input facts and maintain "
            "consistent timelines and factual attributions."
        ),
        explanation=(
            "Prevents the agent from asserting claims that contradict upstream evidence or premises (R-CT)."
        ),
        default_regression_risk=0.07,
    ),
    ConstraintTemplate(
        constraint_type="SCHEMA_CONFORMANCE",
        rule_prefix="R-WF",
        category=FailureCategory.WORKFLOW,
        name="State Handoff & Schema Integrity",
        constraint_text=(
            "CRITICAL CONSTRAINT: Preserve all expected dictionary keys in the output payload. "
            "Never delete, omit, or overwrite upstream state keys. Concur with the strict JSON output schema."
        ),
        explanation=(
            "Enforces dictionary schema integrity and prevents dropped state variables during agent handoffs (R-WF)."
        ),
        default_regression_risk=0.04,
    ),
    ConstraintTemplate(
        constraint_type="EXECUTION_FALLBACK",
        rule_prefix="R-EX",
        category=FailureCategory.EXECUTION,
        name="Execution Timeout & Error Resilience",
        constraint_text=(
            "CRITICAL CONSTRAINT: Handle tool timeouts and external API errors gracefully. "
            "Provide valid fallback responses with explicit error metadata rather than unhandled aborts."
        ),
        explanation=(
            "Ensures external tool failures are captured and returned safely rather than crashing the pipeline (R-EX)."
        ),
        default_regression_risk=0.05,
    ),
    ConstraintTemplate(
        constraint_type="QUALITY_GUARD",
        rule_prefix="R-VF",
        category=FailureCategory.VERIFICATION,
        name="Independent Verification & Rigor",
        constraint_text=(
            "CRITICAL CONSTRAINT: Explicitly cross-check all claims against source findings. "
            "Reject and flag any ungrounded assertions or missing citations rather than approving questionable outputs."
        ),
        explanation=("Prevents verifiers from rubber-stamping invalid upstream outputs (R-VF)."),
        default_regression_risk=0.06,
    ),
]

_FALLBACK_TEMPLATE = ConstraintTemplate(
    constraint_type="GENERIC_GUARD",
    rule_prefix="",
    category=FailureCategory.UNKNOWN,
    name="Execution Integrity Guard",
    constraint_text=(
        "CRITICAL CONSTRAINT: Adhere strictly to the required task instructions and preserve "
        "all required input context, citations, and structural constraints without dropping information."
    ),
    explanation="Adds strict task integrity and context retention constraints to prevent failures.",
    default_regression_risk=0.10,
)


# ─────────────────────────────────────────────────────────────────────────────
# Structured AST Helpers: Format Detection, Deduplication & Conflict Detection
# ─────────────────────────────────────────────────────────────────────────────

# Priority order for contextual injection blocks across XML, Markdown, and JSON
_PREFERRED_BLOCK_NAMES: tuple[str, ...] = (
    "constraints",
    "constraint",
    "rules",
    "rule",
    "guardrails",
    "guidelines",
    "requirements",
    "instructions",
    "system_instructions",
    "directives",
    "policies",
    "x-constraints",
)

_PREFERRED_STRING_JSON_KEYS: tuple[str, ...] = (
    "constraints",
    "rules",
    "guardrails",
    "guidelines",
    "system_prompt",
    "instructions",
    "system",
    "description",
)

_CHILD_TAG_MAP: dict[str, str] = {
    "constraints": "constraint",
    "rules": "rule",
    "guardrails": "guardrail",
    "guidelines": "guideline",
    "requirements": "requirement",
    "instructions": "instruction",
    "directives": "directive",
    "policies": "policy",
}

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "by",
        "critical",
        "constraint",
        "do",
        "for",
        "from",
        "if",
        "in",
        "into",
        "is",
        "it",
        "must",
        "not",
        "of",
        "on",
        "or",
        "rather",
        "should",
        "than",
        "that",
        "the",
        "to",
        "with",
        "you",
        "your",
    }
)

# Contradiction patterns per constraint type: (compiled regex, short conflict rationale)
_CONFLICT_PATTERNS: dict[str, tuple[tuple[re.Pattern[str], str], ...]] = {
    "SOURCE_PRESERVATION": (
        (
            re.compile(
                r"\b(?:omit|drop|remove|strip|skip|exclude|delete|ignore)\s+"
                r"(?:all\s+|any\s+|the\s+)?(?:source\s+)?(?:citations?|references?|sources?|footnotes?)\b",
                re.IGNORECASE,
            ),
            "instructs the agent to drop or omit source citations",
        ),
        (
            re.compile(
                r"\b(?:do\s+not|never|don't|avoid)\s+(?:include|retain|preserve|keep|show)\s+"
                r"(?:any\s+|all\s+)?(?:source\s+)?(?:citations?|references?|sources?|numerical\s+figures?)\b",
                re.IGNORECASE,
            ),
            "forbids retaining citations or numerical figures",
        ),
        (
            re.compile(
                r"\bwithout\s+(?:any\s+)?(?:source\s+)?(?:citations?|references?|sources?)\b",
                re.IGNORECASE,
            ),
            "requests citation-free output",
        ),
    ),
    "ENTITY_FIDELITY": (
        (
            re.compile(
                r"\b(?:freely\s+)?(?:extrapolate|speculate|invent|fabricate|hallucinate)\b",
                re.IGNORECASE,
            ),
            "encourages extrapolation or inventing ungrounded facts",
        ),
        (
            re.compile(
                r"\b(?:use|add|bring\s+in|introduce|include)\s+"
                r"(?:your\s+own\s+|outside\s+|external\s+|additional\s+)?"
                r"(?:external\s+knowledge|outside\s+facts|unverified\s+entities|external\s+entities|background\s+knowledge)\b",
                re.IGNORECASE,
            ),
            "instructs introducing external knowledge or entities beyond the provided context",
        ),
        (
            re.compile(
                r"\b(?:do\s+not|don't|never)\s+restrict\s+(?:yourself\s+)?to\s+(?:the\s+)?(?:provided\s+)?context\b",
                re.IGNORECASE,
            ),
            "explicitly relaxes closed-domain context grounding",
        ),
    ),
    "CONTRADICTION_GUARD": (
        (
            re.compile(
                r"\b(?:ignore|disregard|override|contradict|discard)\s+"
                r"(?:all\s+|any\s+|the\s+)?(?:upstream|previous|earlier)\s+"
                r"(?:agent\s+)?(?:findings?|outputs?|premises?|results?|steps?)\b",
                re.IGNORECASE,
            ),
            "instructs overriding or disregarding upstream agent premises",
        ),
    ),
    "SCHEMA_CONFORMANCE": (
        (
            re.compile(
                r"\b(?:drop|omit|remove|delete|prune|strip)\s+"
                r"(?:all\s+|any\s+|unused\s+|optional\s+|upstream\s+)?(?:dictionary\s+|state\s+|json\s+)?keys?\b",
                re.IGNORECASE,
            ),
            "instructs dropping or removing state/schema keys",
        ),
        (
            re.compile(
                r"\b(?:ignore|bypass|skip)\s+(?:the\s+)?(?:strict\s+)?(?:json\s+)?schema\b"
                r"|\bfree[- ]form\s+(?:prose|text)\s+instead\s+of\s+json\b",
                re.IGNORECASE,
            ),
            "conflicts with strict JSON schema conformance",
        ),
    ),
    "EXECUTION_FALLBACK": (
        (
            re.compile(
                r"\b(?:abort|crash|fail|terminate)\s+immediately\s+(?:on|upon)\s+(?:any\s+)?(?:tool\s+|api\s+)?errors?\b"
                r"|\b(?:never|do\s+not|don't)\s+(?:provide|return|use)\s+(?:a\s+)?fallback\b",
                re.IGNORECASE,
            ),
            "forbids graceful fallback responses on tool/API errors",
        ),
    ),
    "QUALITY_GUARD": (
        (
            re.compile(
                r"\b(?:auto[- ]?approve|rubber[- ]?stamp)\b"
                r"|\b(?:approve|accept)\s+(?:all\s+|every\s+)?(?:outputs?|claims?|drafts?)?\s*without\s+(?:checking|verifying|verification)\b"
                r"|\bskip\s+(?:claim\s+|source\s+)?verification\b",
                re.IGNORECASE,
            ),
            "instructs approving outputs without independent verification",
        ),
    ),
}

_XML_DECL_RE = re.compile(r"^\s*(<\?xml[^?]*\?>\s*)", re.IGNORECASE)
_XML_TAG_RE = re.compile(r"<([A-Za-z_][\w:.-]*)(?:\s[^>]*)?>")
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")


def _parse_xml_structure(prompt: str) -> tuple[ET.Element | None, bool]:
    """
    Attempt to parse `prompt` as well-formed XML.

    Returns:
        `(root_element, is_fragment)`:
          - `(elem, False)` when `prompt` is a complete single-root XML document.
          - `(synthetic_root, True)` when `prompt` is a well-formed multi-tag XML fragment
            (e.g. `<role>...</role>\\n<constraints>...</constraints>`).
          - `(None, False)` when `prompt` is not valid XML.
    """
    stripped = prompt.strip()
    if not stripped or not _XML_TAG_RE.search(stripped):
        return None, False

    # Strip optional XML declaration for fragment wrapping test
    body = _XML_DECL_RE.sub("", stripped)
    if not body.startswith("<"):
        return None, False

    try:
        root = ET.fromstring(stripped)
        return root, False
    except ET.ParseError:
        pass

    try:
        wrapped = f"<__agentlens_fragment__>\n{body}\n</__agentlens_fragment__>"
        frag_root = ET.fromstring(wrapped)
        # Must have at least one actual child XML element
        if len(list(frag_root)) > 0:
            return frag_root, True
    except ET.ParseError:
        pass

    return None, False


def detect_prompt_format(prompt: str) -> PromptFormat:
    """
    Inspect `prompt` syntax and classify it into XML, JSON, Markdown, or Plain text.
    """
    stripped = prompt.strip()
    if not stripped:
        return PromptFormat.PLAIN

    # 1. JSON / JSON Schema (must be a valid JSON object)
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return PromptFormat.JSON
        except (json.JSONDecodeError, ValueError):
            pass

    # 2. XML document or well-formed XML tag fragment
    xml_root, _ = _parse_xml_structure(stripped)
    if xml_root is not None:
        return PromptFormat.XML

    # 3. Markdown (ATX headings outside fenced code blocks)
    if _parse_markdown_sections(stripped):
        return PromptFormat.MARKDOWN

    return PromptFormat.PLAIN


def _normalize_text(text: str) -> str:
    """Normalize whitespace, punctuation spacing, and case for deduplication."""
    cleaned = re.sub(r"^\s*critical\s+constraint\s*:\s*", "", text.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned


def _content_tokens(text: str) -> set[str]:
    """Extract normalized non-stopword alphanumeric tokens for overlap checks."""
    raw_tokens = re.findall(r"[a-z0-9_]+", _normalize_text(text))
    return {t for t in raw_tokens if len(t) > 2 and t not in _STOPWORDS}


def _extract_prompt_segments(prompt: str, fmt: PromptFormat) -> list[str]:
    """Extract individual textual instructions/clauses from a prompt for dedup & conflict checks."""
    segments: list[str] = []

    if fmt == PromptFormat.JSON:
        try:
            parsed = json.loads(prompt)
            stack: list[Any] = [parsed]
            while stack:
                cur = stack.pop()
                if isinstance(cur, str):
                    segments.append(cur)
                    for line in cur.splitlines():
                        if line.strip():
                            segments.append(line.strip())
                elif isinstance(cur, dict):
                    stack.extend(cur.values())
                elif isinstance(cur, list):
                    stack.extend(cur)
        except Exception:
            pass
    elif fmt == PromptFormat.XML:
        root, _ = _parse_xml_structure(prompt)
        if root is not None:
            for elem in root.iter():
                if elem.text and elem.text.strip():
                    segments.append(elem.text.strip())
                    for line in elem.text.splitlines():
                        cleaned = line.strip().lstrip("-*• ").strip()
                        if cleaned:
                            segments.append(cleaned)
                if elem.tail and elem.tail.strip():
                    segments.append(elem.tail.strip())

    # Always include raw line & sentence segments as fallback coverage
    for line in prompt.splitlines():
        cleaned = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line).strip()
        # Strip inline XML tags for sentence analysis
        cleaned_no_tags = re.sub(r"</?[^>]+>", " ", cleaned).strip()
        if cleaned_no_tags:
            segments.append(cleaned_no_tags)
            for sent in re.split(r"(?<=[.!?])\s+", cleaned_no_tags):
                if sent.strip():
                    segments.append(sent.strip())

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for seg in segments:
        key = seg.strip()
        if key and key not in seen:
            seen.add(key)
            unique.append(key)
    return unique


def is_duplicate_constraint(
    prompt: str,
    constraint_text: str,
    constraint_type: str = "",
    fmt: PromptFormat | None = None,
) -> bool:
    """
    Return True if `prompt` already contains an equivalent instruction to `constraint_text`.
    Checks exact normalized match, core-body substring match, and high token-containment overlap.
    """
    if not prompt.strip() or not constraint_text.strip():
        return False

    detected_fmt = fmt or detect_prompt_format(prompt)
    norm_full_prompt = re.sub(r"\s+", " ", prompt).lower()
    norm_constraint_full = re.sub(r"\s+", " ", constraint_text.strip()).lower()
    norm_constraint_body = _normalize_text(constraint_text)

    # 1. Exact or prefix-stripped substring match in normalized full prompt
    if norm_constraint_full in norm_full_prompt:
        return True
    if norm_constraint_body and len(norm_constraint_body) >= 24:
        if norm_constraint_body in norm_full_prompt:
            return True

    # 2. High token-containment overlap against individual existing instruction segments
    target_tokens = _content_tokens(constraint_text)
    if len(target_tokens) >= 4:
        segments = _extract_prompt_segments(prompt, detected_fmt)
        for seg in segments:
            seg_norm = _normalize_text(seg)
            if seg_norm == norm_constraint_body:
                return True
            seg_tokens = _content_tokens(seg)
            if not seg_tokens:
                continue
            overlap = len(target_tokens & seg_tokens)
            containment = overlap / len(target_tokens)
            jaccard = overlap / len(target_tokens | seg_tokens)
            if containment >= 0.72 or jaccard >= 0.65:
                return True

        # Check combined first-sentence containment (for slightly paraphrased constraints)
        first_sentence = re.split(r"(?<=[.!?])\s+", norm_constraint_body)[0]
        first_tokens = _content_tokens(first_sentence)
        if len(first_tokens) >= 5:
            for seg in segments:
                seg_tokens = _content_tokens(seg)
                if seg_tokens and (len(first_tokens & seg_tokens) / len(first_tokens)) >= 0.85:
                    return True

    # 3. Constraint-type semantic fingerprint check (prevents paraphrased duplicates)
    if constraint_type == "SOURCE_PRESERVATION":
        has_cite = bool(
            re.search(
                r"\b(?:preserve|retain|keep|maintain)\b.{0,40}\b(?:citations?|sources?)\b",
                norm_full_prompt,
            )
        )
        has_no_drop = bool(
            re.search(
                r"\b(?:do not|never|don't)\b.{0,30}\b(?:omit|drop|remove|condense)\b.{0,30}\b(?:citations?|sources?|facts?|claims?)\b",
                norm_full_prompt,
            )
        )
        if has_cite and has_no_drop:
            return True
    elif constraint_type == "ENTITY_FIDELITY":
        has_ground = bool(
            re.search(
                r"\b(?:strictly\s+)?ground\b.{0,40}\b(?:provided\s+context|input)\b",
                norm_full_prompt,
            )
        )
        has_no_invent = bool(
            re.search(
                r"\b(?:do not|never|don't)\b.{0,30}\b(?:introduce|invent|hallucinate|fabricate)\b.{0,30}\b(?:entities?|companies|facts?)\b",
                norm_full_prompt,
            )
        )
        if has_ground and has_no_invent:
            return True

    return False


def detect_prompt_conflicts(
    prompt: str,
    constraint_type: str,
    constraint_text: str = "",
    fmt: PromptFormat | None = None,
) -> list[str]:
    """
    Detect existing instructions in `prompt` that contradict the proposed constraint.
    Returns a list of human-readable conflict warnings.
    """
    if not prompt.strip():
        return []

    detected_fmt = fmt or detect_prompt_format(prompt)
    patterns = _CONFLICT_PATTERNS.get(constraint_type, ())
    if not patterns:
        return []

    segments = _extract_prompt_segments(prompt, detected_fmt)
    warnings: list[str] = []
    seen_reasons: set[str] = set()

    for seg in segments:
        # Ignore our own injected CRITICAL CONSTRAINT text if already present
        if seg.upper().startswith("CRITICAL CONSTRAINT:"):
            continue
        for regex, rationale in patterns:
            if rationale in seen_reasons:
                continue
            if regex.search(seg):
                snippet = seg if len(seg) <= 120 else seg[:117] + "..."
                warnings.append(
                    f"Conflict with {constraint_type}: existing instruction '{snippet}' {rationale}."
                )
                seen_reasons.add(rationale)

    return warnings


# ─────────────────────────────────────────────────────────────────────────────
# XML AST-Aware Injector
# ─────────────────────────────────────────────────────────────────────────────


def _find_xml_element_span(xml_text: str, tag_name: str) -> tuple[int, int, bool] | None:
    """
    Find the source character span `(open_end, close_start, is_self_closing)` for the first
    XML element matching `tag_name` (case-insensitive) using depth tracking.
    For self-closing tags `<tag .../>`, returns `(match_start, match_end, True)`.
    """
    token_re = re.compile(
        rf"<(?P<close>/)?(?P<name>{re.escape(tag_name)})(?P<attrs>(?:\s+[^>]*)?)(?P<self>/)?>",
        re.IGNORECASE,
    )
    depth = 0
    open_end = -1
    for match in token_re.finditer(xml_text):
        is_close = bool(match.group("close"))
        is_self = bool(match.group("self"))
        if is_self and depth == 0:
            return (match.start(), match.end(), True)
        if not is_close and not is_self:
            if depth == 0:
                open_end = match.end()
            depth += 1
        elif is_close and depth > 0:
            depth -= 1
            if depth == 0 and open_end != -1:
                return (open_end, match.start(), False)
    return None


def _line_indent_at(text: str, pos: int) -> str:
    """Return the leading whitespace on the line containing character offset `pos`."""
    line_start = text.rfind("\n", 0, pos) + 1
    m = re.match(r"[ \t]*", text[line_start:pos])
    return m.group(0) if m else ""


def _inject_xml_constraint(prompt: str, constraint: str) -> tuple[str, str]:
    """
    Contextually inject `constraint` into an XML-formatted prompt while guaranteeing
    well-formed XML output and minimal surgical diffs.

    Returns:
        `(remediated_prompt, injection_target)`
    """
    root, is_fragment = _parse_xml_structure(prompt)
    if root is None:
        clean_orig = prompt.rstrip()
        return f"{clean_orig}\n\n{constraint.strip()}", "plain:append"

    escaped = xml_escape(constraint.strip())

    # Search parsed AST for a matching container tag in priority order
    matched_elem: ET.Element | None = None
    all_elems = list(root.iter())
    for preferred in _PREFERRED_BLOCK_NAMES:
        for elem in all_elems:
            if elem.tag == "__agentlens_fragment__":
                continue
            local_tag = elem.tag.split("}")[-1].lower()
            if local_tag == preferred:
                matched_elem = elem
                break
        if matched_elem is not None:
            break

    if matched_elem is not None:
        tag_name = matched_elem.tag.split("}")[-1]
        span = _find_xml_element_span(prompt, tag_name)
        if span is not None:
            start_pos, end_pos, is_self_closing = span
            tag_indent = _line_indent_at(prompt, start_pos if is_self_closing else end_pos)
            child_indent = tag_indent + "  "

            # Determine child item style from AST children or text bullets
            children = list(matched_elem)
            if is_self_closing:
                child_tag = _CHILD_TAG_MAP.get(tag_name.lower(), "constraint")
                replacement = (
                    f"<{tag_name}>\n{child_indent}<{child_tag}>{escaped}</{child_tag}>\n"
                    f"{tag_indent}</{tag_name}>"
                )
                candidate = prompt[:start_pos] + replacement + prompt[end_pos:]
            elif children:
                child_tag = children[-1].tag.split("}")[-1]
                # Match existing child indentation if present
                inner = prompt[start_pos:end_pos]
                child_m = re.search(rf"\n([ \t]*)<{re.escape(child_tag)}\b", inner)
                if child_m:
                    child_indent = child_m.group(1)
                insert_line = f"{child_indent}<{child_tag}>{escaped}</{child_tag}>\n"
                before_close = prompt[:end_pos].rstrip(" \t")
                if not before_close.endswith("\n"):
                    before_close += "\n"
                candidate = before_close + insert_line + tag_indent + prompt[end_pos:].lstrip(" \t")
            else:
                inner = prompt[start_pos:end_pos]
                # Detect bullet style or indentation inside the container text
                lines = [ln for ln in inner.splitlines() if ln.strip()]
                bullet_prefix = ""
                if lines:
                    first_m = re.match(r"^([ \t]*)([-*•]\s+)?", lines[-1])
                    if first_m:
                        if first_m.group(1):
                            child_indent = first_m.group(1)
                        if first_m.group(2):
                            bullet_prefix = first_m.group(2)

                if "\n" not in inner:
                    # Inline single-line tag like `<constraints>Keep concise.</constraints>`
                    existing_inner = inner.strip()
                    if existing_inner:
                        new_inner = (
                            f"\n{child_indent}- {existing_inner}\n"
                            f"{child_indent}- {escaped}\n{tag_indent}"
                        )
                    else:
                        new_inner = f"\n{child_indent}{escaped}\n{tag_indent}"
                    candidate = prompt[:start_pos] + new_inner + prompt[end_pos:]
                else:
                    insert_line = f"{child_indent}{bullet_prefix}{escaped}\n"
                    before_close = prompt[:end_pos].rstrip(" \t")
                    if not before_close.endswith("\n"):
                        before_close += "\n"
                    candidate = (
                        before_close + insert_line + tag_indent + prompt[end_pos:].lstrip(" \t")
                    )

            # Verify well-formed XML post-injection
            verified_root, _ = _parse_xml_structure(candidate)
            if verified_root is not None:
                return candidate, f"<{tag_name}>"

    # Case B: Single-root XML document without a `<constraints>` container -> inject inside root
    if not is_fragment:
        root_tag = root.tag.split("}")[-1]
        close_token = f"</{root_tag}>"
        close_idx = prompt.rfind(close_token)
        if close_idx != -1:
            root_indent = _line_indent_at(prompt, close_idx)
            block_indent = root_indent + "  "
            item_indent = block_indent + "  "
            block = (
                f"{block_indent}<constraints>\n"
                f"{item_indent}<constraint>{escaped}</constraint>\n"
                f"{block_indent}</constraints>\n"
            )
            before = prompt[:close_idx].rstrip(" \t")
            if not before.endswith("\n"):
                before += "\n"
            candidate = before + block + root_indent + prompt[close_idx:].lstrip(" \t")
            verified_root, _ = _parse_xml_structure(candidate)
            if verified_root is not None:
                return candidate, f"<{root_tag}>/<constraints>"

    # Case C: Multi-tag XML fragment without `<constraints>` -> append new XML block
    block = f"<constraints>\n  <constraint>{escaped}</constraint>\n</constraints>"
    candidate = f"{prompt.rstrip()}\n\n{block}"
    return candidate, "<constraints>"


# ─────────────────────────────────────────────────────────────────────────────
# Markdown AST-Aware Injector
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class _MarkdownSection:
    level: int
    raw_heading: str
    title: str
    heading_line_idx: int
    end_line_idx: int  # exclusive


def _parse_markdown_sections(prompt: str) -> list[_MarkdownSection]:
    """Parse ATX Markdown headings outside fenced code blocks into an ordered section AST."""
    lines = prompt.splitlines()
    sections: list[_MarkdownSection] = []
    in_fence = False
    fence_char = ""

    for idx, line in enumerate(lines):
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
            elif marker[0] == fence_char:
                in_fence = False
                fence_char = ""
            continue
        if in_fence:
            continue

        heading_match = _MD_HEADING_RE.match(line)
        if heading_match:
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            sections.append(
                _MarkdownSection(
                    level=level,
                    raw_heading=line.strip(),
                    title=title,
                    heading_line_idx=idx,
                    end_line_idx=len(lines),
                )
            )

    for i in range(len(sections) - 1):
        sections[i].end_line_idx = sections[i + 1].heading_line_idx

    return sections


def _inject_markdown_constraint(prompt: str, constraint: str) -> tuple[str, str]:
    """
    Contextually inject `constraint` into the matching Markdown section (e.g. `## Constraints`),
    preserving bullet/numbered list style and all surrounding sections.
    """
    lines = prompt.splitlines()
    sections = _parse_markdown_sections(prompt)
    clean_constraint = constraint.strip()

    # Match section by preferred keyword priority
    target_section: _MarkdownSection | None = None
    for kw in _PREFERRED_BLOCK_NAMES:
        for sec in sections:
            norm_title = re.sub(r"[^a-z0-9]+", " ", sec.title.lower()).strip()
            if norm_title == kw or kw in norm_title.split():
                target_section = sec
                break
        if target_section is not None:
            break

    if target_section is not None:
        body_start = target_section.heading_line_idx + 1
        body_end = target_section.end_line_idx

        # Find last non-blank line inside this section
        last_content_idx = target_section.heading_line_idx
        for idx in range(body_end - 1, target_section.heading_line_idx, -1):
            if lines[idx].strip():
                last_content_idx = idx
                break

        # Detect list style inside the section (numbered vs bullet)
        bullet_prefix = "- "
        max_num = 0
        for idx in range(body_start, last_content_idx + 1):
            ln = lines[idx]
            num_m = re.match(r"^(\s*)(\d+)\.\s+", ln)
            if num_m:
                max_num = max(max_num, int(num_m.group(2)))
                bullet_prefix = f"{num_m.group(1)}{max_num + 1}. "
                continue
            bul_m = re.match(r"^(\s*[-*]\s+)", ln)
            if bul_m and max_num == 0:
                bullet_prefix = bul_m.group(1)

        new_line = f"{bullet_prefix}{clean_constraint}"
        updated_lines = lines[: last_content_idx + 1] + [new_line] + lines[last_content_idx + 1 :]
        return "\n".join(updated_lines), target_section.raw_heading

    # No matching section found -> append a structured section matching dominant heading level
    level = 2
    if sections:
        levels = [s.level for s in sections]
        level = 2 if 2 in levels else min(max(levels), 3)
    heading = f"{'#' * level} Constraints"
    remediated = f"{prompt.rstrip()}\n\n{heading}\n- {clean_constraint}"
    return remediated, heading


# ─────────────────────────────────────────────────────────────────────────────
# JSON / JSON Schema AST-Aware Injector
# ─────────────────────────────────────────────────────────────────────────────


def _detect_json_indent(raw_json: str) -> int:
    for line in raw_json.splitlines():
        m = re.match(r"^( +)\"", line)
        if m:
            return len(m.group(1))
    return 2


def _inject_json_constraint(prompt: str, constraint: str) -> tuple[str, str]:
    """
    Contextually inject `constraint` into a JSON prompt configuration or JSON Schema,
    returning valid formatted JSON and the JSONPath injection target.
    """
    parsed = json.loads(prompt)
    if not isinstance(parsed, dict):
        clean_orig = prompt.rstrip()
        return f"{clean_orig}\n\n{constraint.strip()}", "plain:append"

    data: dict[str, Any] = copy.deepcopy(parsed)
    indent = _detect_json_indent(prompt)
    clean_constraint = constraint.strip()

    key_lookup = {k.lower(): k for k in data}

    # 1. Existing list field matching preferred constraint keys
    for pref in _PREFERRED_BLOCK_NAMES:
        actual = key_lookup.get(pref)
        if actual is not None and isinstance(data[actual], list):
            data[actual].append(clean_constraint)
            return json.dumps(data, indent=indent, ensure_ascii=False), f"$.{actual}"

    # 2. Nested `system` or `prompt` dict containing a matching list/string key
    for wrapper_key in ("system", "prompt", "system_prompt"):
        actual_wrap = key_lookup.get(wrapper_key)
        if actual_wrap is not None and isinstance(data[actual_wrap], dict):
            sub_dict = data[actual_wrap]
            sub_lookup = {k.lower(): k for k in sub_dict}
            for pref in _PREFERRED_BLOCK_NAMES:
                sub_actual = sub_lookup.get(pref)
                if sub_actual is not None and isinstance(sub_dict[sub_actual], list):
                    sub_dict[sub_actual].append(clean_constraint)
                    return (
                        json.dumps(data, indent=indent, ensure_ascii=False),
                        f"$.{actual_wrap}.{sub_actual}",
                    )
                if sub_actual is not None and isinstance(sub_dict[sub_actual], str):
                    existing = sub_dict[sub_actual].rstrip()
                    sub_dict[sub_actual] = (
                        f"{existing}\n{clean_constraint}" if existing else clean_constraint
                    )
                    return (
                        json.dumps(data, indent=indent, ensure_ascii=False),
                        f"$.{actual_wrap}.{sub_actual}",
                    )

    # 3. Existing top-level string field matching preferred keys (except JSON Schema description)
    is_json_schema = "$schema" in data or ("type" in data and "properties" in data)
    for pref in _PREFERRED_STRING_JSON_KEYS:
        if is_json_schema and pref == "description":
            continue
        actual = key_lookup.get(pref)
        if actual is not None and isinstance(data[actual], str):
            existing = data[actual].rstrip()
            data[actual] = f"{existing}\n{clean_constraint}" if existing else clean_constraint
            return json.dumps(data, indent=indent, ensure_ascii=False), f"$.{actual}"

    # 4. JSON Schema -> use standard `x-constraints` extension list so schema stays valid
    if is_json_schema:
        existing_ext = data.get("x-constraints")
        if isinstance(existing_ext, list):
            existing_ext.append(clean_constraint)
        else:
            data["x-constraints"] = [clean_constraint]
        return json.dumps(data, indent=indent, ensure_ascii=False), "$.x-constraints"

    # 5. Generic JSON prompt object -> add `"constraints": [...]`
    data["constraints"] = [clean_constraint]
    return json.dumps(data, indent=indent, ensure_ascii=False), "$.constraints"


def inject_constraint_structured(
    original_prompt: str,
    constraint: str,
    *,
    constraint_type: str = "",
) -> InjectionResult:
    """
    AST-aware constraint injector with deduplication and instruction conflict detection.

    Inspects `original_prompt` syntax (XML, JSON/JSON Schema, Markdown, or Plain),
    suppresses duplicate constraints, detects contradicting instructions, and injects
    the constraint into the most appropriate structural block.
    """
    clean_orig = original_prompt.rstrip()
    clean_constraint = constraint.strip()
    fmt = detect_prompt_format(clean_orig)

    # Detect existing instructions that contradict this constraint
    conflicts = detect_prompt_conflicts(
        clean_orig,
        constraint_type=constraint_type,
        constraint_text=clean_constraint,
        fmt=fmt,
    )

    if not clean_orig:
        return InjectionResult(
            remediated_prompt=clean_constraint,
            prompt_format=PromptFormat.PLAIN,
            injection_target="plain:new",
            duplicate_suppressed=False,
            conflict_warnings=conflicts,
        )

    # Suppress duplicate constraint injection
    if is_duplicate_constraint(
        clean_orig,
        clean_constraint,
        constraint_type=constraint_type,
        fmt=fmt,
    ):
        return InjectionResult(
            remediated_prompt=original_prompt,
            prompt_format=fmt,
            injection_target=None,
            duplicate_suppressed=True,
            conflict_warnings=conflicts,
        )

    # Dispatch to syntax-specific AST injector
    if fmt == PromptFormat.XML:
        remediated, target = _inject_xml_constraint(clean_orig, clean_constraint)
    elif fmt == PromptFormat.JSON:
        remediated, target = _inject_json_constraint(clean_orig, clean_constraint)
    elif fmt == PromptFormat.MARKDOWN:
        remediated, target = _inject_markdown_constraint(clean_orig, clean_constraint)
    else:
        remediated = f"{clean_orig}\n\n{clean_constraint}"
        target = "plain:append"

    return InjectionResult(
        remediated_prompt=remediated,
        prompt_format=fmt,
        injection_target=target,
        duplicate_suppressed=False,
        conflict_warnings=conflicts,
    )


# ─────────────────────────────────────────────────────────────────────────────
# PromptFixer Engine
# ─────────────────────────────────────────────────────────────────────────────


class PromptFixer:
    """
    Automated prompt remediation engine.

    Analyzes trace failures, matches them against the constraint catalog,
    inspects prompt AST structure (XML, JSON, Markdown, Plain), deduplicates
    and checks for instruction conflicts, compares against historical successful
    runs, and outputs GitHub-style unified diff recommendations.
    """

    def __init__(
        self,
        db: DatabaseManager | None = None,
        default_prompts: dict[str, str] | None = None,
    ) -> None:
        self.db = db
        self.default_prompts: dict[str, str] = default_prompts or {
            "researcher": (
                "You are an expert research agent. Gather verified sources, citations, and named entities "
                "on the given topic."
            ),
            "writer": (
                "You are an expert synthesis agent. Summarize the research findings into a comprehensive report "
                "with introduction, key findings, and conclusion."
            ),
            "verifier": (
                "You are a quality-control verification agent. Review the synthesis report for accuracy, "
                "completeness, and adherence to source findings."
            ),
        }

    def generate_patch(
        self,
        run_trace: RunTrace,
        analysis_bundle: AnalysisBundle | None = None,
        causal_graph: Any | None = None,
        historical_traces: list[RunTrace] | None = None,
        target_agent: str | None = None,
        override_prompt: str | None = None,
    ) -> RemediationPatch | None:
        """
        Generate an automated prompt remediation patch for a failed run.

        Args:
            run_trace: The trace containing the failure.
            analysis_bundle: Optional Arbiter verdict bundle.
            causal_graph: Optional CausalGraph from Day 62.
            historical_traces: Optional list of past successful runs for baseline comparison.
            target_agent: Optional explicit agent to remediate.
            override_prompt: Optional base prompt string to patch.

        Returns:
            RemediationPatch if failure is remediable, or None if clean run.
        """
        # Clean run check: if run succeeded and no rules fired, no patch needed
        all_rules: list[RuleMatch] = []
        if analysis_bundle and analysis_bundle.rule_matches:
            all_rules.extend(analysis_bundle.rule_matches)

        has_failure = run_trace.status in (StepStatus.FAILURE, StepStatus.ERROR)
        if not has_failure and not all_rules and not (causal_graph and causal_graph.root_causes):
            return None

        # Determine target agent
        agent = target_agent
        if not agent and analysis_bundle and analysis_bundle.primary_agent:
            agent = analysis_bundle.primary_agent
        if not agent and causal_graph:
            root_node = causal_graph.get_root_cause()
            if root_node:
                agent = root_node.name
        if not agent:
            # Pick first step with error/failure
            for step in run_trace.steps:
                if step.status in (StepStatus.ERROR, StepStatus.FAILURE):
                    agent = step.agent
                    break
        if not agent:
            agent = "writer"

        # Find matching rule and category
        category = analysis_bundle.primary_cause if analysis_bundle else FailureCategory.REASONING
        rule_match: RuleMatch | None = None
        for rm in all_rules:
            if rm.agent == agent or not rule_match:
                rule_match = rm

        rule_id = rule_match.rule_id if rule_match else None
        if rule_match and rule_match.category:
            category = rule_match.category

        # Select constraint template
        template = self._select_template(rule_id, category)

        # Retrieve original base prompt
        original_prompt = self._resolve_prompt(
            agent=agent,
            run_trace=run_trace,
            override_prompt=override_prompt,
        )

        # Build remediated prompt using Day 80 AST-aware structured injection
        injection = inject_constraint_structured(
            original_prompt,
            template.constraint_text,
            constraint_type=template.constraint_type,
        )

        # Generate GitHub-style unified diff (empty when duplicate suppressed)
        if injection.duplicate_suppressed:
            diff_patch = ""
        else:
            diff_patch = self._format_unified_diff(
                agent=agent,
                original_prompt=original_prompt,
                remediated_prompt=injection.remediated_prompt,
            )

        # Compare against historical successful runs if available
        baseline_stats = self._compare_with_history(
            agent=agent,
            current_trace=run_trace,
            historical_traces=historical_traces,
        )

        confidence = 0.90
        regression_risk = template.default_regression_risk
        ref_run_id = baseline_stats.get("reference_run_id")

        if baseline_stats.get("historical_match"):
            confidence = min(0.98, confidence + 0.05)
            # If historical clean runs exhibited clean outputs, regression risk is lower
            regression_risk = max(0.02, regression_risk - 0.03)

        if injection.conflict_warnings:
            regression_risk = min(0.95, regression_risk + 0.10 * len(injection.conflict_warnings))

        explanation = template.explanation
        if injection.duplicate_suppressed:
            explanation = (
                f"{explanation} Duplicate patch suppressed: an equivalent constraint is already "
                f"present in the {injection.prompt_format.value} prompt."
            )
        if injection.conflict_warnings:
            explanation = f"{explanation} WARNING: {'; '.join(injection.conflict_warnings)}"

        return RemediationPatch(
            run_id=run_trace.run_id,
            agent=agent,
            rule_id=rule_id,
            category=category,
            constraint_type=template.constraint_type,
            target_prompt_type="system",
            original_prompt_snippet=original_prompt,
            recommended_constraint=template.constraint_text,
            diff_patch=diff_patch,
            confidence=round(confidence, 2),
            regression_risk=round(regression_risk, 2),
            explanation=explanation,
            historical_reference_run_id=ref_run_id,
            applied=False,
            prompt_format=injection.prompt_format.value,
            injection_target=injection.injection_target,
            duplicate_suppressed=injection.duplicate_suppressed,
            conflict_warnings=list(injection.conflict_warnings),
        )

    def apply_patch(self, patch: RemediationPatch, base_prompt: str | None = None) -> str:
        """
        Apply a RemediationPatch constraint contextually to a base prompt string.
        Idempotent: re-applying an already-present constraint returns the prompt unchanged.
        """
        prompt = base_prompt if base_prompt is not None else patch.original_prompt_snippet
        result = inject_constraint_structured(
            prompt,
            patch.recommended_constraint,
            constraint_type=patch.constraint_type,
        )
        return result.remediated_prompt

    def _select_template(
        self,
        rule_id: str | None,
        category: FailureCategory,
    ) -> ConstraintTemplate:
        """Select the best matching constraint template for the failure."""
        if rule_id:
            rule_upper = rule_id.upper()
            for tmpl in CONSTRAINT_CATALOG:
                if tmpl.rule_prefix and rule_upper.startswith(tmpl.rule_prefix):
                    return tmpl

        for tmpl in CONSTRAINT_CATALOG:
            if tmpl.category == category:
                return tmpl

        return _FALLBACK_TEMPLATE

    def _resolve_prompt(
        self,
        agent: str,
        run_trace: RunTrace,
        override_prompt: str | None = None,
    ) -> str:
        """Resolve the base prompt text for the target agent."""
        if override_prompt:
            return override_prompt.strip()

        # Check trace steps for an explicit prompt
        for step in run_trace.steps:
            if step.agent == agent:
                if step.system_prompt and step.system_prompt.strip():
                    return step.system_prompt.strip()
                if step.prompt and step.prompt.strip():
                    return step.prompt.strip()

        # Check configured / default prompts
        if agent in self.default_prompts:
            return self.default_prompts[agent].strip()

        return f"You are the {agent} agent. Execute your assigned multi-agent workflow task."

    def _inject_constraint(
        self,
        original_prompt: str,
        constraint: str,
        constraint_type: str = "",
    ) -> str:
        """Contextually inject the constraint into the prompt using AST-aware parsing."""
        return inject_constraint_structured(
            original_prompt,
            constraint,
            constraint_type=constraint_type,
        ).remediated_prompt

    def _format_unified_diff(
        self,
        agent: str,
        original_prompt: str,
        remediated_prompt: str,
    ) -> str:
        """Generate a standard unified Git diff string."""
        orig_lines = original_prompt.splitlines(keepends=True)
        rem_lines = remediated_prompt.splitlines(keepends=True)

        # Ensure trailing newlines for difflib consistency
        orig_lines = [line if line.endswith("\n") else line + "\n" for line in orig_lines]
        rem_lines = [line if line.endswith("\n") else line + "\n" for line in rem_lines]

        diff_gen = difflib.unified_diff(
            orig_lines,
            rem_lines,
            fromfile=f"SYSTEM PROMPT (agent={agent}:original)",
            tofile=f"SYSTEM PROMPT (agent={agent}:remediated)",
            lineterm="",
        )
        return "\n".join(diff_gen)

    def _compare_with_history(
        self,
        agent: str,
        current_trace: RunTrace,
        historical_traces: list[RunTrace] | None = None,
    ) -> dict[str, Any]:
        """Compare current run against historical successful runs."""
        clean_traces: list[RunTrace] = []

        if historical_traces:
            clean_traces = [
                t
                for t in historical_traces
                if t.status == StepStatus.SUCCESS and t.run_id != current_trace.run_id
            ]

        if not clean_traces and self.db:
            try:
                successful_rows = self.db.list_runs(limit=10, status_filter="SUCCESS")
                for row in successful_rows:
                    rid = row.get("run_id")
                    if rid and rid != current_trace.run_id:
                        full_row = self.db.get_run(rid)
                        if full_row and full_row.get("trace_json"):
                            t = RunTrace(**json.loads(full_row["trace_json"]))
                            clean_traces.append(t)
            except Exception:
                pass

        if not clean_traces:
            return {"historical_match": False, "reference_run_id": None}

        # Select the closest historical run of the same workflow
        ref_trace = next(
            (t for t in clean_traces if t.workflow == current_trace.workflow),
            clean_traces[0],
        )

        ref_step: AgentStep | None = None
        for step in ref_trace.steps:
            if step.agent == agent and step.status == StepStatus.SUCCESS:
                ref_step = step
                break

        return {
            "historical_match": True,
            "reference_run_id": ref_trace.run_id,
            "reference_agent_status": ref_step.status if ref_step else None,
            "clean_run_count": len(clean_traces),
        }
