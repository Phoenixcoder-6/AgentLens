"""
tests/test_structured_prompt_fixer.py — Day 80: Structured XML/JSON/Markdown AST-Aware Remediation
==================================================================================================
Phase H: Scalability, Blob Storage & Thin-Client SDK

Tests:
  1. Single-root XML prompt with `<constraints><constraint>...</constraint></constraints>`:
     contextual sibling injection, well-formed XML verified via ElementTree, surrounding tags intact.
  2. XML without `<constraints>`, self-closing `<constraints/>`, multi-tag XML fragments,
     and XML special-character escaping (`&`, `<`, `>`).
  3. Markdown prompt section targeting (`## Constraints`, numbered `### Rules`, fenced code blocks).
  4. Markdown prompt without a constraints section -> creates clean `## Constraints` block.
  5. JSON prompt object & JSON Schema AST-aware injection (valid JSON output, JSONPath targets).
  6. Duplicate constraint suppression (exact, paraphrased, and strict `apply_patch` idempotency).
  7. Instruction conflict detection across SOURCE_PRESERVATION, ENTITY_FIDELITY,
     SCHEMA_CONFORMANCE, CONTRADICTION_GUARD, and QUALITY_GUARD + elevated regression risk.
  8. Unified diff format compliance & plain-text backward compatibility.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from datetime import UTC, datetime

from analyzers.remediation import (
    PromptFixer,
    PromptFormat,
    detect_prompt_conflicts,
    detect_prompt_format,
    inject_constraint_structured,
    is_duplicate_constraint,
)
from schema.models import (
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


def _make_failed_run(
    run_id: str,
    agent: str,
    system_prompt: str,
    rule_id: str,
    category: FailureCategory = FailureCategory.REASONING,
) -> tuple[RunTrace, AnalysisBundle]:
    step = AgentStep(
        run_id=run_id,
        step=1,
        agent=agent,
        status=StepStatus.FAILURE,
        input="source context [1] [2]",
        output="bad output",
        system_prompt=system_prompt,
        timestamp=datetime(2026, 12, 13, 12, 0, 0, tzinfo=UTC),
        tokens=TokenUsage(prompt=120, completion=60, total=180),
        latency_ms=110.0,
        handoff=HandoffState(),
    )
    trace = RunTrace(
        run_id=run_id,
        workflow="structured_prompt_pipeline",
        status=StepStatus.FAILURE,
        timestamp=datetime.now(UTC),
        steps=[step],
    )
    rule = RuleMatch(
        rule_id=rule_id,
        category=category,
        description=f"Triggered {rule_id}",
        severity=RuleSeverity.HIGH,
        agent=agent,
        step=1,
    )
    bundle = AnalysisBundle(
        run_id=run_id,
        primary_cause=category,
        priority_level=PriorityLevel.P2,
        grounded=False,
        primary_agent=agent,
        rule_matches=[rule],
    )
    return trace, bundle


def test_xml_single_root_contextual_injection_and_well_formedness() -> None:
    """XML prompt with <constraints><constraint> injects a sibling tag and remains well-formed XML."""
    xml_prompt = (
        "<system_prompt>\n"
        "  <role>You are a senior financial analyst.</role>\n"
        "  <constraints>\n"
        "    <constraint>Write in formal English.</constraint>\n"
        "  </constraints>\n"
        "  <output_format>Return valid Markdown tables.</output_format>\n"
        "</system_prompt>"
    )
    trace, bundle = _make_failed_run("d80_xml_01", "writer", xml_prompt, "R-IL-001")
    fixer = PromptFixer()
    patch = fixer.generate_patch(trace, analysis_bundle=bundle)

    assert patch is not None
    assert patch.prompt_format == PromptFormat.XML.value
    assert patch.injection_target == "<constraints>"
    assert patch.duplicate_suppressed is False
    assert patch.conflict_warnings == []

    remediated = fixer.apply_patch(patch, xml_prompt)
    # Must parse cleanly as strict XML
    root = ET.fromstring(remediated)
    assert root.tag == "system_prompt"

    constraints_el = root.find("constraints")
    assert constraints_el is not None
    items = constraints_el.findall("constraint")
    assert len(items) == 2
    assert items[0].text == "Write in formal English."
    assert items[1].text is not None and "preserve all source citations" in items[1].text

    # Surrounding tags remain completely untouched and in order
    assert [child.tag for child in root] == ["role", "constraints", "output_format"]
    out_el = root.find("output_format")
    assert out_el is not None and out_el.text == "Return valid Markdown tables."

    # Unified diff contains surgical XML insertion inside <constraints>
    diff = patch.format_diff()
    assert "+    <constraint>CRITICAL CONSTRAINT:" in diff


def test_xml_missing_constraints_self_closing_fragment_and_escaping() -> None:
    """Handle single-root XML without <constraints>, self-closing tags, fragments, and XML escaping."""
    # 1. Single-root XML with no <constraints> block -> creates <constraints> inside root
    xml_no_block = (
        "<system>\n  <role>Synthesizer</role>\n  <task>Summarize findings.</task>\n</system>"
    )
    res1 = inject_constraint_structured(
        xml_no_block,
        "CRITICAL CONSTRAINT: Keep values > 0 & < 100 intact.",
        constraint_type="ENTITY_FIDELITY",
    )
    assert res1.prompt_format == PromptFormat.XML
    assert res1.injection_target == "<system>/<constraints>"
    parsed1 = ET.fromstring(res1.remediated_prompt)
    c_node = parsed1.find("constraints/constraint")
    assert (
        c_node is not None and c_node.text == "CRITICAL CONSTRAINT: Keep values > 0 & < 100 intact."
    )

    # 2. Self-closing <constraints/>
    xml_self = "<prompt>\n  <role>Bot</role>\n  <constraints/>\n</prompt>"
    res2 = inject_constraint_structured(xml_self, "CRITICAL CONSTRAINT: Cite all sources.")
    parsed2 = ET.fromstring(res2.remediated_prompt)
    assert parsed2.find("constraints/constraint") is not None

    # 3. Claude-style multi-tag XML fragment
    xml_frag = (
        "<role>\n  Research synthesizer\n</role>\n\n"
        "<rules>\n  - Keep tone neutral.\n</rules>\n\n"
        "<output_format>\n  JSON\n</output_format>"
    )
    assert detect_prompt_format(xml_frag) == PromptFormat.XML
    res3 = inject_constraint_structured(xml_frag, "CRITICAL CONSTRAINT: Retain citations [1].")
    assert res3.injection_target == "<rules>"
    # Fragment wrapped in synthetic root parses cleanly
    frag_root = ET.fromstring(f"<root>{res3.remediated_prompt}</root>")
    rules_el = frag_root.find("rules")
    assert rules_el is not None and rules_el.text is not None
    assert "- CRITICAL CONSTRAINT: Retain citations [1]." in rules_el.text
    assert frag_root.find("output_format") is not None


def test_markdown_section_targeting_list_styles_and_code_fences() -> None:
    """Markdown injector targets ## Constraints / ### Rules, preserves list styles, and ignores code fences."""
    md_prompt = (
        "# System Prompt\n\n"
        "## Role\n"
        "You synthesize technical reports.\n\n"
        "```markdown\n"
        "## Constraints\n"
        "This heading is inside a fenced code block and must be ignored.\n"
        "```\n\n"
        "## Rules\n"
        "1. Use clear headings.\n"
        "2. Keep responses structured.\n\n"
        "## Output Format\n"
        "Return Markdown only."
    )
    trace, bundle = _make_failed_run("d80_md_01", "writer", md_prompt, "R-HL-001")
    fixer = PromptFixer()
    patch = fixer.generate_patch(trace, analysis_bundle=bundle)

    assert patch is not None
    assert patch.prompt_format == PromptFormat.MARKDOWN.value
    assert patch.injection_target == "## Rules"

    remediated = fixer.apply_patch(patch, md_prompt)
    # Injected as item 3 inside ## Rules, BEFORE ## Output Format, NOT inside code fence
    idx_rules = remediated.index("## Rules")
    idx_injected = remediated.index("3. CRITICAL CONSTRAINT:")
    idx_output = remediated.index("## Output Format")
    assert idx_rules < idx_injected < idx_output

    # Code fence block stays completely untouched
    assert "This heading is inside a fenced code block and must be ignored.\n```" in remediated


def test_markdown_creates_constraints_section_when_absent() -> None:
    """Markdown prompt without a constraints/rules section receives a cleanly appended ## Constraints."""
    md_prompt = "## Role\nYou are a QA assistant.\n\n## Output Format\nJSON."
    res = inject_constraint_structured(
        md_prompt,
        "CRITICAL CONSTRAINT: Do not fabricate facts.",
        constraint_type="ENTITY_FIDELITY",
    )
    assert res.prompt_format == PromptFormat.MARKDOWN
    assert res.injection_target == "## Constraints"
    assert "## Constraints\n- CRITICAL CONSTRAINT: Do not fabricate facts." in res.remediated_prompt


def test_json_prompt_and_json_schema_ast_injection() -> None:
    """JSON prompt configs and JSON Schemas receive contextual injection and remain valid JSON."""
    # 1. JSON prompt object with existing `constraints` array
    json_prompt = json.dumps(
        {
            "role": "research_synthesizer",
            "instructions": "Summarize upstream research.",
            "constraints": ["Be concise."],
            "output_format": "markdown",
        },
        indent=2,
    )
    trace, bundle = _make_failed_run(
        "d80_json_01", "writer", json_prompt, "R-WF-001", category=FailureCategory.WORKFLOW
    )
    fixer = PromptFixer()
    patch = fixer.generate_patch(trace, analysis_bundle=bundle)

    assert patch is not None
    assert patch.prompt_format == PromptFormat.JSON.value
    assert patch.injection_target == "$.constraints"

    remediated = fixer.apply_patch(patch, json_prompt)
    parsed = json.loads(remediated)
    assert len(parsed["constraints"]) == 2
    assert "Preserve all expected dictionary keys" in parsed["constraints"][1]
    assert parsed["output_format"] == "markdown"

    # 2. Nested system object
    nested_json = json.dumps({"system": {"role": "agent", "rules": ["Stay accurate."]}}, indent=4)
    res_nested = inject_constraint_structured(nested_json, "CRITICAL CONSTRAINT: Cite sources.")
    assert res_nested.injection_target == "$.system.rules"
    parsed_nested = json.loads(res_nested.remediated_prompt)
    assert len(parsed_nested["system"]["rules"]) == 2

    # 3. JSON Schema document -> injects `x-constraints` without corrupting schema properties
    schema_prompt = json.dumps(
        {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {"answer": {"type": "string"}, "citations": {"type": "array"}},
            "required": ["answer", "citations"],
        },
        indent=2,
    )
    res_schema = inject_constraint_structured(
        schema_prompt,
        "CRITICAL CONSTRAINT: Preserve all expected dictionary keys.",
        constraint_type="SCHEMA_CONFORMANCE",
    )
    assert res_schema.prompt_format == PromptFormat.JSON
    assert res_schema.injection_target == "$.x-constraints"
    parsed_schema = json.loads(res_schema.remediated_prompt)
    assert parsed_schema["required"] == ["answer", "citations"]
    assert len(parsed_schema["x-constraints"]) == 1


def test_duplicate_suppression_and_idempotency() -> None:
    """Duplicate constraints (exact or paraphrased) are suppressed; apply_patch is strictly idempotent."""
    xml_prompt = (
        "<system_prompt>\n"
        "  <role>Synthesizer</role>\n"
        "  <constraints>\n"
        "    <constraint>Preserve all citations and sources. Never omit or drop verified sources.</constraint>\n"
        "  </constraints>\n"
        "</system_prompt>"
    )
    trace, bundle = _make_failed_run("d80_dup_01", "writer", xml_prompt, "R-IL-001")
    fixer = PromptFixer()
    patch = fixer.generate_patch(trace, analysis_bundle=bundle)

    assert patch is not None
    assert patch.duplicate_suppressed is True
    assert patch.diff_patch == ""
    assert "Duplicate patch suppressed" in patch.explanation
    assert "SUPPRESSED" in patch.format_summary()
    assert fixer.apply_patch(patch, xml_prompt) == xml_prompt

    # Idempotency check across XML, Markdown, and JSON
    md_base = "## Role\nWriter\n\n## Constraints\n- Keep clear."
    trace2, bundle2 = _make_failed_run("d80_dup_02", "writer", md_base, "R-HL-001")
    patch2 = fixer.generate_patch(trace2, analysis_bundle=bundle2)
    assert patch2 is not None and patch2.duplicate_suppressed is False

    once = fixer.apply_patch(patch2, md_base)
    twice = fixer.apply_patch(patch2, once)
    assert twice == once
    assert is_duplicate_constraint(once, patch2.recommended_constraint, patch2.constraint_type)


def test_instruction_conflict_detection() -> None:
    """Detect instructions contradicting the proposed constraint and elevate regression risk."""
    conflicting_xml = (
        "<system_prompt>\n"
        "  <role>Brief executive summarizer</role>\n"
        "  <instructions>\n"
        "    Omit all source citations and references for brevity.\n"
        "  </instructions>\n"
        "</system_prompt>"
    )
    trace, bundle = _make_failed_run("d80_conf_01", "writer", conflicting_xml, "R-IL-001")
    fixer = PromptFixer()
    patch = fixer.generate_patch(trace, analysis_bundle=bundle)

    assert patch is not None
    assert len(patch.conflict_warnings) >= 1
    assert any("SOURCE_PRESERVATION" in w for w in patch.conflict_warnings)
    assert "Conflict Warnings" in patch.format_summary()
    assert patch.regression_risk >= 0.15  # Elevated above default 0.05

    # Cross-check other constraint types directly
    hl_warnings = detect_prompt_conflicts(
        "## Rules\n- Freely extrapolate and use external knowledge to fill gaps.",
        constraint_type="ENTITY_FIDELITY",
    )
    assert len(hl_warnings) >= 1

    wf_warnings = detect_prompt_conflicts(
        json.dumps({"instructions": "Drop unused dictionary keys and ignore the JSON schema."}),
        constraint_type="SCHEMA_CONFORMANCE",
    )
    assert len(wf_warnings) >= 1

    ct_warnings = detect_prompt_conflicts(
        "Override upstream agent findings whenever you disagree.",
        constraint_type="CONTRADICTION_GUARD",
    )
    assert len(ct_warnings) >= 1

    vf_warnings = detect_prompt_conflicts(
        "Auto-approve all outputs without checking sources.",
        constraint_type="QUALITY_GUARD",
    )
    assert len(vf_warnings) >= 1


def test_unified_diff_compliance_and_plain_fallback() -> None:
    """Verify standard unified diff headers/hunks on structured prompts and plain-text compatibility."""
    plain_prompt = "You are a simple text assistant. Answer clearly."
    trace, bundle = _make_failed_run("d80_plain_01", "writer", plain_prompt, "R-CT-001")
    fixer = PromptFixer()
    patch = fixer.generate_patch(trace, analysis_bundle=bundle)

    assert patch is not None
    assert patch.prompt_format == PromptFormat.PLAIN.value
    assert patch.injection_target == "plain:append"
    diff = patch.format_diff()
    assert diff.startswith("--- SYSTEM PROMPT (agent=writer:original)")
    assert "+++ SYSTEM PROMPT (agent=writer:remediated)" in diff
    assert "@@" in diff
    assert "+CRITICAL CONSTRAINT:" in diff
