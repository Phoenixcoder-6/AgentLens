"""
tests/test_semantic_drift.py — Day 76 Code-Aware, Multilingual Entity & Numerical Drift Tests
==============================================================================================
Phase G: True DAG Traversal, Semantic i18n & Costing

Tests:
  1. Code-aware entity extraction: camelCase, PascalCase, snake_case, and backticked identifiers.
  2. Lowercase technical term extraction (`kubernetes`, `react`, `pytorch`, `fastapi`, etc.).
  3. Sentence-start common-word false-positive filtering while keeping true proper nouns.
  4. Technical identifier preservation & hallucinated code identifier detection across steps.
  5. Numerical distortion detection ($5M -> $50M, 15% -> 45%, 200ms -> 2500ms).
  6. Magnitude & unit equivalence invariance ($5M == $5 million == $5,000,000, 2s == 2000ms).
  7. Temporal & date drift detection (ISO dates, quarters, month-year, CJK dates, years).
  8. Multilingual & non-Latin Unicode text safety (Japanese, Hindi, German, Cyrillic, Arabic).
  9. End-to-end `EntityTracker.analyze_trace_drift()` across a multi-step RunTrace.
  10. Internal JSON/dict serialization key suppression (no false positives from handoff dicts).
"""

from __future__ import annotations

from analyzers.semantic.entity_tracker import (
    EntityTracker,
    detect_numerical_drift,
    detect_temporal_drift,
    extract_dates,
    extract_entities,
    extract_numbers,
)
from schema.models import AgentStep, HandoffState, RunTrace, StepStatus


def test_code_identifier_extraction() -> None:
    """Extract camelCase, PascalCase, snake_case, and backticked inline code tokens."""
    text = (
        "Refactor `fetchUserProfile` and `db.insert_run` in WorkflowValidator. "
        "Replace maxRetries with get_current_tenant and call `kubectl apply`."
    )
    entities = extract_entities(text)

    assert "fetchuserprofile" in entities
    assert "db.insert_run" in entities
    assert "workflowvalidator" in entities
    assert "maxretries" in entities
    assert "get_current_tenant" in entities
    assert "kubectl apply" in entities


def test_lowercase_tech_terms_extraction() -> None:
    """Lowercase tech ecosystem terms are extracted accurately without requiring capitalization."""
    text = "The backend runs on kubernetes with fastapi, postgresql, redis, react, and pytorch."
    entities = extract_entities(text)

    for term in ("kubernetes", "fastapi", "postgresql", "redis", "react", "pytorch"):
        assert term in entities, f"Expected lowercase tech term '{term}' in {entities}"


def test_sentence_start_false_positive_filtering() -> None:
    """Common English sentence starters are filtered out while real proper nouns are kept."""
    text = (
        "Developers deployed kubernetes clusters. "
        "Systems handled peak traffic. "
        "Customers reported zero downtime. "
        "Alphabet announced quarterly results."
    )
    entities = extract_entities(text)

    assert "developers" not in entities
    assert "systems" not in entities
    assert "customers" not in entities
    # Real proper noun at sentence start + lowercase tech term must still be preserved
    assert "alphabet" in entities
    assert "kubernetes" in entities


def test_code_identifier_preservation_and_hallucination() -> None:
    """Preserving code identifiers gives 0 hallucinations; swapping identifiers flags drift."""
    upstream = "Call `get_current_tenant` and `fetchUserProfile` on kubernetes with pytorch."
    faithful_down = (
        "Summary: uses `get_current_tenant` and `fetchUserProfile` on kubernetes with pytorch."
    )
    drifted_down = (
        "Summary: uses `delete_all_records` and `dropUserTable` on kubernetes with tensorflow."
    )

    rep_ok = EntityTracker.analyze_drift(upstream, faithful_down, "planner", "coder")
    assert rep_ok.entity_delta.has_hallucination is False
    assert rep_ok.has_any_drift is False

    rep_bad = EntityTracker.analyze_drift(upstream, drifted_down, "planner", "coder")
    assert rep_bad.entity_delta.has_hallucination is True
    assert "delete_all_records" in rep_bad.entity_delta.invented_entities
    assert "dropusertable" in rep_bad.entity_delta.invented_entities
    assert "tensorflow" in rep_bad.entity_delta.invented_entities


def test_numerical_distortion_detection() -> None:
    """Detect currency ($5M -> $50M), percentage (15% -> 45%), and latency (120ms -> 1200ms) drift."""
    upstream = "Q3 revenue reached $5M (+15% YoY) with p99 latency of 120ms across 200K users."
    downstream = "Q3 revenue reached $50M (+45% YoY) with p99 latency of 1200ms across 2M users."

    drifts = detect_numerical_drift(upstream, downstream)
    by_unit = {d.unit_kind: d for d in drifts}

    assert "currency_usd" in by_unit
    assert by_unit["currency_usd"].upstream_value == 5_000_000.0
    assert by_unit["currency_usd"].downstream_value == 50_000_000.0
    assert by_unit["currency_usd"].relative_change == 9.0

    assert "percent" in by_unit
    assert by_unit["percent"].upstream_value == 15.0
    assert by_unit["percent"].downstream_value == 45.0

    assert "latency_ms" in by_unit
    assert by_unit["latency_ms"].upstream_value == 120.0
    assert by_unit["latency_ms"].downstream_value == 1200.0

    assert "count" in by_unit
    assert by_unit["count"].upstream_value == 200_000.0
    assert by_unit["count"].downstream_value == 2_000_000.0


def test_equivalent_magnitude_and_unit_invariance() -> None:
    """Equivalent numerical formats ($5M == $5 million == $5,000,000, 2s == 2000ms) produce 0 drift."""
    upstream = "Funding totaled $5M with response time of 2s and 1.5 million active users."
    downstream = "Funding totaled $5,000,000 with response time of 2000ms and 1.5M active users."

    nums_up = extract_numbers(upstream)
    nums_down = extract_numbers(downstream)
    assert len(nums_up) == 3
    assert len(nums_down) == 3

    drifts = detect_numerical_drift(upstream, downstream)
    assert drifts == []


def test_temporal_and_date_drift_detection() -> None:
    """Detect ISO date, quarter, and month-year mutations while treating equivalent dates as equal."""
    # Equivalent date formats (Mar 2026 == March 2026 == 2026年3月) -> 0 drift
    up_eq = "Launch scheduled for Mar 2026 (Q1 2026) on 2026-03-15."
    down_eq = "Launch scheduled for March 2026 (2026 Q1) on 2026-03-15."
    assert detect_temporal_drift(up_eq, down_eq) == []

    # Distorted dates -> flagged accurately
    up_bad = "Audit completed on 2025-03-15 covering Q3 2025 (March 2025)."
    down_bad = "Audit completed on 2026-09-20 covering Q4 2026 (November 2026)."
    drifts = detect_temporal_drift(up_bad, down_bad)
    kinds = {d.kind for d in drifts}

    assert "iso_date" in kinds
    assert "quarter" in kinds
    assert "month_year" in kinds

    cjk_dates = extract_dates("2025年3月にリリース予定。")
    assert len(cjk_dates) == 1
    assert cjk_dates[0].canonical == "2025-03"


def test_multilingual_non_latin_text_safety() -> None:
    """Non-Latin scripts (Japanese, Hindi, German, Cyrillic, Arabic) process safely without errors."""
    jp_up = "東京の「トヨタ」は2025年3月にkubernetes上で$5Mを投資しました（成長率15%）。"
    jp_down_ok = (
        "東京の「トヨタ」は2025年3月にkubernetes上で$5 millionを投資しました（成長率15%）。"
    )
    jp_down_drift = "東京の「トヨタ」は2026年8月にkubernetes上で$50Mを投資しました（成長率85%）。"

    ent_jp = extract_entities(jp_up)
    assert "トヨタ" in ent_jp
    assert "kubernetes" in ent_jp

    rep_jp_ok = EntityTracker.analyze_drift(jp_up, jp_down_ok)
    assert rep_jp_ok.has_numeric_drift is False
    assert rep_jp_ok.has_temporal_drift is False

    rep_jp_bad = EntityTracker.analyze_drift(jp_up, jp_down_drift)
    assert rep_jp_bad.has_numeric_drift is True
    assert rep_jp_bad.has_temporal_drift is True

    # Hindi, German, Cyrillic, Arabic mixed text with full-width digits
    multi = (
        "भारत में ₹50 crore निवेश | München & Zürich nutzen pytorch | "
        "Москва: 2025-05-01 | دبي: $10M | Fullwidth: ＄５Ｍ"
    )
    ents = extract_entities(multi)
    assert "pytorch" in ents
    assert "münchen" in ents
    assert "zürich" in ents
    nums = extract_numbers(multi)
    assert any(n.unit_kind == "currency_inr" and n.value == 500_000_000.0 for n in nums)
    assert any(n.unit_kind == "currency_usd" and n.value == 5_000_000.0 for n in nums)


def test_trace_level_semantic_and_numeric_drift() -> None:
    """EntityTracker.analyze_trace_drift flags numeric & temporal distortion across RunTrace steps."""
    s1 = AgentStep(
        run_id="drift_trace_01",
        step=1,
        agent="researcher",
        output="Acme Corp reported Q3 2025 revenue of $5M (+12%) using fastapi and postgres.",
        status=StepStatus.SUCCESS,
    )
    s2 = AgentStep(
        run_id="drift_trace_01",
        step=2,
        agent="writer",
        output="Acme Corp reported Q4 2026 revenue of $50M (+12%) using fastapi and postgres.",
        status=StepStatus.SUCCESS,
    )
    trace = RunTrace(run_id="drift_trace_01", workflow="financial_summary", steps=[s1, s2])

    reports = EntityTracker.analyze_trace_drift(trace)
    assert len(reports) == 1
    rep = reports[0]
    assert rep.has_numeric_drift is True
    assert rep.has_temporal_drift is True
    assert rep.has_any_drift is True
    assert rep.numeric_drifts[0].upstream_raw == "$5M"
    assert rep.numeric_drifts[0].downstream_raw == "$50M"
    assert rep.temporal_drifts[0].upstream_canonical == "2025-Q3"
    assert rep.temporal_drifts[0].downstream_canonical == "2026-Q4"


def test_internal_handoff_dict_keys_not_flagged_as_entities() -> None:
    """Serialized internal state keys (written_report, research_findings) do not cause false positives."""
    s1 = AgentStep(
        run_id="handoff_clean",
        step=1,
        agent="researcher",
        output="Microsoft and Google adopted kubernetes.",
        handoff=HandoffState(
            output_state={"research_findings": "Microsoft and Google adopted kubernetes."}
        ),
    )
    s2 = AgentStep(
        run_id="handoff_clean",
        step=2,
        agent="writer",
        output="Microsoft and Google adopted kubernetes.",
        handoff=HandoffState(
            output_state={"written_report": "Microsoft and Google adopted kubernetes."}
        ),
    )
    rep = EntityTracker.analyze_step_drift(s1, s2)
    assert "written_report" not in rep.entity_delta.invented_entities
    assert "research_findings" not in rep.entity_delta.dropped_entities
    assert rep.entity_delta.has_hallucination is False
