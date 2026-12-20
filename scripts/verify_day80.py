"""
scripts/verify_day80.py — Day 80 Release Verification Gate
==========================================================
Phase H: Structured XML/JSON/Markdown AST-Aware Prompt Auto-Diff Remediation

8 Automated Release Checks:
  1. XML Tag Preservation & Contextual Injection (`<constraints><constraint>`)
  2. XML Edge Cases: Missing `<constraints>`, Multi-Tag Fragments & XML Escaping
  3. Markdown Section Targeting (`## Constraints` / `### Rules`, List Styles & Code Fences)
  4. JSON Prompt & JSON Schema AST-Aware Injection (Valid JSON Output)
  5. Duplicate Patch Suppression & Strict Idempotency
  6. Instruction Conflict Detection & Regression Risk Elevation
  7. Plain-Text Backward Compatibility (Day 64 Parity)
  8. Unified Git Diff Format Compliance (`---`, `+++`, `@@`, surgical `+` lines)
"""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analyzers.remediation import (  # noqa: E402
    PromptFixer,
    PromptFormat,
    detect_prompt_conflicts,
    inject_constraint_structured,
)
from schema.models import (  # noqa: E402
    AgentStep,
    AnalysisBundle,
    FailureCategory,
    HandoffState,
    PriorityLevel,
    RuleMatch,
    RuleSeverity,
    RunTrace,
    StepStatus,
    TokenUsage,
)


def _make_run(
    run_id: str,
    agent: str,
    prompt: str,
    rule_id: str,
    category: FailureCategory = FailureCategory.REASONING,
) -> tuple[RunTrace, AnalysisBundle]:
    step = AgentStep(
        run_id=run_id,
        step=1,
        agent=agent,
        status=StepStatus.FAILURE,
        input="source context",
        output="failed output",
        system_prompt=prompt,
        timestamp=datetime(2026, 12, 13, 12, 0, 0, tzinfo=UTC),
        tokens=TokenUsage(prompt=100, completion=50, total=150),
        latency_ms=100.0,
        handoff=HandoffState(),
    )
    trace = RunTrace(
        run_id=run_id,
        workflow="day80_verify",
        status=StepStatus.FAILURE,
        timestamp=datetime.now(UTC),
        steps=[step],
    )
    bundle = AnalysisBundle(
        run_id=run_id,
        primary_cause=category,
        priority_level=PriorityLevel.P2,
        grounded=False,
        primary_agent=agent,
        rule_matches=[
            RuleMatch(
                rule_id=rule_id,
                category=category,
                description=f"Triggered {rule_id}",
                severity=RuleSeverity.HIGH,
                agent=agent,
                step=1,
            )
        ],
    )
    return trace, bundle


def check_1_xml_tag_preservation() -> bool:
    print("\n[Check 1/8] XML Tag Preservation & Contextual Injection...")
    xml_prompt = (
        "<system_prompt>\n"
        "  <role>Senior research synthesizer</role>\n"
        "  <constraints>\n"
        "    <constraint>Write clear prose.</constraint>\n"
        "  </constraints>\n"
        "  <output_format>Markdown report</output_format>\n"
        "</system_prompt>"
    )
    trace, bundle = _make_run("v80_xml_1", "writer", xml_prompt, "R-IL-001")
    fixer = PromptFixer()
    patch = fixer.generate_patch(trace, analysis_bundle=bundle)
    if patch is None or patch.prompt_format != PromptFormat.XML.value:
        print("FAIL: XML prompt format not detected")
        return False
    if patch.injection_target != "<constraints>":
        print(f"FAIL: Unexpected XML injection target: {patch.injection_target}")
        return False

    remediated = fixer.apply_patch(patch, xml_prompt)
    try:
        root = ET.fromstring(remediated)
    except ET.ParseError as exc:
        print(f"FAIL: Remediated XML is not well-formed: {exc}")
        return False

    constraints = root.find("constraints")
    if constraints is None or len(constraints.findall("constraint")) != 2:
        print("FAIL: Expected 2 <constraint> children inside <constraints>")
        return False
    if [c.tag for c in root] != ["role", "constraints", "output_format"]:
        print("FAIL: Surrounding XML tag hierarchy was altered")
        return False

    print("PASS: XML <constraints> targeted cleanly with well-formed XML preserved.")
    return True


def check_2_xml_edge_cases() -> bool:
    print("\n[Check 2/8] XML Missing Block, Fragment & Escaping Safety...")
    xml_no_block = "<system>\n  <role>Analyst</role>\n</system>"
    r1 = inject_constraint_structured(
        xml_no_block, "CRITICAL CONSTRAINT: Enforce 0 < score & score <= 100."
    )
    try:
        root1 = ET.fromstring(r1.remediated_prompt)
    except ET.ParseError as exc:
        print(f"FAIL: Escaped XML failed parsing: {exc}")
        return False
    if root1.find("constraints/constraint") is None:
        print("FAIL: New <constraints> block not inserted inside root element")
        return False

    frag = "<role>Researcher</role>\n<rules>\n  - Keep accurate.\n</rules>"
    r2 = inject_constraint_structured(frag, "CRITICAL CONSTRAINT: Retain sources.")
    try:
        ET.fromstring(f"<root>{r2.remediated_prompt}</root>")
    except ET.ParseError as exc:
        print(f"FAIL: Remediated XML fragment failed parsing: {exc}")
        return False

    print("PASS: Missing-block XML, multi-tag fragments, and XML character escaping verified.")
    return True


def check_3_markdown_section_targeting() -> bool:
    print("\n[Check 3/8] Markdown Section Targeting & Fenced Code Safety...")
    md_prompt = (
        "# Agent Prompt\n\n"
        "```markdown\n"
        "## Constraints\n"
        "Fake heading inside code fence\n"
        "```\n\n"
        "## Constraints\n"
        "- Be concise.\n\n"
        "## Output Format\n"
        "JSON object."
    )
    trace, bundle = _make_run("v80_md_1", "writer", md_prompt, "R-HL-001")
    fixer = PromptFixer()
    patch = fixer.generate_patch(trace, analysis_bundle=bundle)
    if patch is None or patch.prompt_format != PromptFormat.MARKDOWN.value:
        print("FAIL: Markdown format not detected")
        return False
    if patch.injection_target != "## Constraints":
        print(f"FAIL: Expected target '## Constraints', got {patch.injection_target}")
        return False

    remediated = fixer.apply_patch(patch, md_prompt)
    real_hdr = remediated.rindex("## Constraints")
    injected = remediated.index("- CRITICAL CONSTRAINT:")
    out_hdr = remediated.index("## Output Format")
    if not (real_hdr < injected < out_hdr):
        print("FAIL: Constraint was not injected inside the real ## Constraints section")
        return False

    print("PASS: Markdown ## Constraints targeted accurately while ignoring fenced code blocks.")
    return True


def check_4_json_and_schema_injection() -> bool:
    print("\n[Check 4/8] JSON Prompt & JSON Schema AST-Aware Injection...")
    json_prompt = json.dumps(
        {
            "role": "planner",
            "constraints": ["Always validate inputs."],
            "output_format": "json",
        },
        indent=2,
    )
    trace, bundle = _make_run(
        "v80_json_1", "planner", json_prompt, "R-WF-001", category=FailureCategory.WORKFLOW
    )
    fixer = PromptFixer()
    patch = fixer.generate_patch(trace, analysis_bundle=bundle)
    if patch is None or patch.prompt_format != PromptFormat.JSON.value:
        print("FAIL: JSON prompt format not detected")
        return False

    rem = fixer.apply_patch(patch, json_prompt)
    parsed = json.loads(rem)
    if len(parsed["constraints"]) != 2:
        print("FAIL: Constraint not appended to JSON constraints array")
        return False

    schema_str = json.dumps(
        {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {"summary": {"type": "string"}},
        },
        indent=2,
    )
    res_schema = inject_constraint_structured(
        schema_str, "CRITICAL CONSTRAINT: Preserve required keys."
    )
    parsed_schema = json.loads(res_schema.remediated_prompt)
    if res_schema.injection_target != "$.x-constraints" or len(parsed_schema["x-constraints"]) != 1:
        print("FAIL: JSON Schema x-constraints injection failed")
        return False

    print("PASS: JSON prompt configs and JSON Schemas patched cleanly with valid JSON output.")
    return True


def check_5_duplicate_suppression_and_idempotency() -> bool:
    print("\n[Check 5/8] Duplicate Patch Suppression & Idempotency...")
    base_md = "## Role\nWriter\n\n## Constraints\n- Keep clear."
    trace, bundle = _make_run("v80_dup_1", "writer", base_md, "R-IL-001")
    fixer = PromptFixer()
    p1 = fixer.generate_patch(trace, analysis_bundle=bundle)
    if p1 is None or p1.duplicate_suppressed:
        print("FAIL: Initial patch should not be suppressed")
        return False

    applied_once = fixer.apply_patch(p1, base_md)
    applied_twice = fixer.apply_patch(p1, applied_once)
    if applied_twice != applied_once:
        print("FAIL: apply_patch is not idempotent")
        return False

    trace2, bundle2 = _make_run("v80_dup_2", "writer", applied_once, "R-IL-001")
    p2 = fixer.generate_patch(trace2, analysis_bundle=bundle2)
    if p2 is None or not p2.duplicate_suppressed or p2.diff_patch != "":
        print("FAIL: Duplicate patch was not suppressed on already-patched prompt")
        return False

    print("PASS: Duplicate constraints suppressed cleanly and apply_patch is 100% idempotent.")
    return True


def check_6_conflict_detection() -> bool:
    print("\n[Check 6/8] Instruction Conflict Detection & Risk Elevation...")
    conflicting = (
        "<system_prompt>\n"
        "  <instructions>Omit all source citations and references for brevity.</instructions>\n"
        "</system_prompt>"
    )
    trace, bundle = _make_run("v80_conf_1", "writer", conflicting, "R-IL-001")
    fixer = PromptFixer()
    patch = fixer.generate_patch(trace, analysis_bundle=bundle)
    if patch is None or not patch.conflict_warnings:
        print("FAIL: Contradicting citation instruction was not flagged")
        return False
    if patch.regression_risk <= 0.10:
        print(f"FAIL: Conflict should elevate regression_risk, got {patch.regression_risk}")
        return False

    extra = detect_prompt_conflicts(
        "Freely extrapolate and invent examples beyond the provided context.",
        constraint_type="ENTITY_FIDELITY",
    )
    if not extra:
        print("FAIL: ENTITY_FIDELITY conflict was not detected")
        return False

    print(
        f"PASS: Detected {len(patch.conflict_warnings)} prompt conflict(s) and elevated "
        f"regression risk to {patch.regression_risk:.0%}."
    )
    return True


def check_7_plain_backward_compat() -> bool:
    print("\n[Check 7/8] Plain-Text Backward Compatibility (Day 64 Parity)...")
    plain = "You are a helpful writer. Summarize findings."
    trace, bundle = _make_run("v80_plain_1", "writer", plain, "R-CT-001")
    fixer = PromptFixer()
    patch = fixer.generate_patch(trace, analysis_bundle=bundle)
    if patch is None or patch.prompt_format != PromptFormat.PLAIN.value:
        print("FAIL: Plain prompt classification failed")
        return False
    remediated = fixer.apply_patch(patch, plain)
    if not remediated.startswith(plain) or patch.recommended_constraint not in remediated:
        print("FAIL: Plain-text append parity broken")
        return False

    print("PASS: Plain-text prompts retain 100% Day 64 append parity.")
    return True


def check_8_diff_format_compliance() -> bool:
    print("\n[Check 8/8] Unified Git Diff Format Compliance...")
    xml_prompt = (
        "<system_prompt>\n"
        "  <constraints>\n"
        "    <constraint>Be accurate.</constraint>\n"
        "  </constraints>\n"
        "</system_prompt>"
    )
    trace, bundle = _make_run("v80_diff_1", "writer", xml_prompt, "R-IL-001")
    patch = PromptFixer().generate_patch(trace, analysis_bundle=bundle)
    if patch is None:
        print("FAIL: Patch was None")
        return False
    diff = patch.format_diff()
    required_markers = (
        "--- SYSTEM PROMPT (agent=writer:original)",
        "+++ SYSTEM PROMPT (agent=writer:remediated)",
        "@@",
        "+    <constraint>CRITICAL CONSTRAINT:",
    )
    for marker in required_markers:
        if marker not in diff:
            print(f"FAIL: Missing unified diff marker: {marker!r}")
            return False

    print("PASS: Unified Git diff headers, hunks, and surgical XML additions verified.")
    return True


def run_all_checks() -> bool:
    print("=" * 80)
    print(" AgentLens Day 80 Verification Gate: Structured AST-Aware Prompt Remediation")
    print("=" * 80)

    checks = (
        check_1_xml_tag_preservation,
        check_2_xml_edge_cases,
        check_3_markdown_section_targeting,
        check_4_json_and_schema_injection,
        check_5_duplicate_suppression_and_idempotency,
        check_6_conflict_detection,
        check_7_plain_backward_compat,
        check_8_diff_format_compliance,
    )
    try:
        for check in checks:
            if not check():
                return False
    except Exception as exc:
        print(f"EXCEPTION during Day 80 gate: {exc}")
        import traceback

        traceback.print_exc()
        return False

    print("\n" + "=" * 80)
    print(" [GATE PASS] All 8 Day 80 Structured Prompt Remediation Checks PASSED!")
    print("=" * 80)
    return True


if __name__ == "__main__":
    sys.exit(0 if run_all_checks() else 1)
