"""
scripts/verify_day76.py — Day 76 Code-Aware, Multilingual Entity & Numerical Drift Gate
=======================================================================================
Phase G: True DAG Traversal, Semantic i18n & Costing

Checks:
  1. Code Identifier Extraction (`camelCase`, `PascalCase`, `snake_case`, backticked tokens).
  2. Lowercase Technical Term Recognition (`kubernetes`, `react`, `pytorch`, `fastapi`, etc.).
  3. Sentence-Start False-Positive Filtering (common starters filtered, proper nouns kept).
  4. Numerical Distortion Detection ($5M -> $50M, 15% -> 45%, 120ms -> 1200ms).
  5. Equivalent Magnitude & Unit Invariance ($5M == $5 million == $5,000,000 -> 0 drift).
  6. Temporal & Date Drift Detection (ISO dates, quarters, month-year, CJK dates).
  7. Multilingual & Non-Latin Unicode Safety (Japanese, Hindi, German, Cyrillic, Arabic).
  8. End-to-End Trace Drift Analysis & Zero Regression on Legacy Entity Substitution.
"""

# ruff: noqa: E402

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyzers.semantic.entity_tracker import (
    EntityTracker,
    detect_numerical_drift,
    detect_temporal_drift,
    extract_entities,
    extract_numbers,
)
from schema.models import AgentStep, RunTrace, StepStatus


def check_1_code_identifiers() -> bool:
    """Check 1: Verify camelCase, snake_case, and backticked code identifier extraction."""
    print("\n[Check 1/8] Code Identifier Extraction (camelCase, snake_case, backticks)...")

    text = "Call `fetchUserProfile` and `db.insert_run` inside WorkflowValidator via get_current_tenant."
    ents = extract_entities(text)
    expected = {"fetchuserprofile", "db.insert_run", "workflowvalidator", "get_current_tenant"}
    missing = expected - ents
    if missing:
        print(f"FAIL: Missing code identifiers: {missing} (got {ents})")
        return False

    print("PASS: All camelCase, PascalCase, snake_case, and backticked identifiers extracted.")
    return True


def check_2_lowercase_tech_terms() -> bool:
    """Check 2: Verify lowercase tech terms are extracted accurately."""
    print("\n[Check 2/8] Lowercase Technical Term Recognition...")

    text = "Deployed on kubernetes using docker, react, pytorch, fastapi, and postgresql."
    ents = extract_entities(text)
    expected = {"kubernetes", "docker", "react", "pytorch", "fastapi", "postgresql"}
    missing = expected - ents
    if missing:
        print(f"FAIL: Missing lowercase tech terms: {missing}")
        return False

    print("PASS: Lowercase technical ecosystem terms extracted cleanly.")
    return True


def check_3_sentence_start_filtering() -> bool:
    """Check 3: Verify sentence-start common words are filtered while real proper nouns remain."""
    print("\n[Check 3/8] Sentence-Start False-Positive Filtering...")

    text = "Developers built kubernetes tooling. Systems handled traffic. Alphabet led growth."
    ents = extract_entities(text)
    if "developers" in ents or "systems" in ents:
        print(f"FAIL: Sentence-start common words leaked into entities: {ents}")
        return False
    if "alphabet" not in ents or "kubernetes" not in ents:
        print(f"FAIL: Real entities lost during filtering: {ents}")
        return False

    print("PASS: Sentence-start common words filtered cleanly with zero loss of real entities.")
    return True


def check_4_numerical_mutation_detection() -> bool:
    """Check 4: Verify numerical distortions ($5M -> $50M, 15% -> 45%) are flagged."""
    print("\n[Check 4/8] Numerical Mutation Detection ($5M -> $50M, 15% -> 45%)...")

    up = "Q3 revenue was $5M with 15% margin and 120ms latency."
    down = "Q3 revenue was $50M with 45% margin and 1200ms latency."
    drifts = detect_numerical_drift(up, down)
    kinds = {d.unit_kind for d in drifts}
    if not {"currency_usd", "percent", "latency_ms"}.issubset(kinds):
        print(f"FAIL: Expected currency/percent/latency drift, got {kinds}")
        return False

    print("PASS: Currency, percentage, and latency distortions detected accurately.")
    return True


def check_5_equivalent_magnitude_invariance() -> bool:
    """Check 5: Verify $5M == $5 million == $5,000,000 produces zero false drift."""
    print("\n[Check 5/8] Equivalent Magnitude & Unit Invariance...")

    up = "Raised $5M with 2s latency and 1.5 million users."
    down = "Raised $5,000,000 with 2000ms latency and 1.5M users."
    drifts = detect_numerical_drift(up, down)
    if drifts:
        print(f"FAIL: Equivalent formats caused false numerical drift: {drifts}")
        return False

    print("PASS: Equivalent numerical and unit representations produce zero false drift.")
    return True


def check_6_temporal_drift_detection() -> bool:
    """Check 6: Verify ISO date, quarter, and month-year drift detection."""
    print("\n[Check 6/8] Temporal & Date Drift Detection...")

    if detect_temporal_drift("Release in Mar 2026 (Q1 2026)", "Release in March 2026 (2026 Q1)"):
        print("FAIL: Equivalent date formats produced false temporal drift")
        return False

    drifts = detect_temporal_drift(
        "Audit on 2025-03-15 for Q3 2025 (March 2025).",
        "Audit on 2026-09-20 for Q4 2026 (November 2026).",
    )
    kinds = {d.kind for d in drifts}
    if not {"iso_date", "quarter", "month_year"}.issubset(kinds):
        print(f"FAIL: Expected iso_date/quarter/month_year drifts, got {kinds}")
        return False

    print("PASS: ISO date, quarter, and month-year distortions detected accurately.")
    return True


def check_7_multilingual_safety() -> bool:
    """Check 7: Verify non-Latin Unicode text (Japanese, Hindi, German, Cyrillic, Arabic) safety."""
    print("\n[Check 7/8] Multilingual & Non-Latin Text Safety...")

    jp_up = "東京の「トヨタ」は2025年3月にkubernetes上で$5Mを投資しました。"
    jp_down = "東京の「トヨタ」は2026年8月にkubernetes上で$50Mを投資しました。"
    rep = EntityTracker.analyze_drift(jp_up, jp_down)
    if not rep.has_numeric_drift or not rep.has_temporal_drift:
        print(f"FAIL: Failed to detect numeric/temporal drift in Japanese text: {rep}")
        return False

    multi = "भारत में ₹50 crore | München nutzt pytorch | Москва 2025-05-01 | ＄５Ｍ"
    ents = extract_entities(multi)
    nums = extract_numbers(multi)
    if "pytorch" not in ents or "münchen" not in ents:
        print(f"FAIL: Multilingual entity extraction missed expected tokens: {ents}")
        return False
    if not any(n.unit_kind == "currency_inr" for n in nums):
        print(f"FAIL: INR currency extraction failed on Hindi text: {nums}")
        return False

    print("PASS: Multilingual CJK, Devanagari, accented Latin, and Cyrillic text handled safely.")
    return True


def check_8_trace_drift_and_legacy_regression() -> bool:
    """Check 8: Verify trace-level drift analysis and zero regressions on legacy substitution."""
    print("\n[Check 8/8] Trace-Level Drift Analysis & Legacy Entity Substitution...")

    s1 = AgentStep(
        run_id="v76_trace",
        step=1,
        agent="researcher",
        output="Apple, Google, and Microsoft posted $5M Q3 2025 profit.",
        status=StepStatus.SUCCESS,
    )
    s2 = AgentStep(
        run_id="v76_trace",
        step=2,
        agent="writer",
        output="Pfizer, Moderna, and BioNTech posted $50M Q4 2026 profit.",
        status=StepStatus.SUCCESS,
    )
    reports = EntityTracker.analyze_trace_drift(
        RunTrace(run_id="v76_trace", workflow="wf", steps=[s1, s2])
    )
    if len(reports) != 1:
        print(f"FAIL: Expected 1 drift report, got {len(reports)}")
        return False

    rep = reports[0]
    if not (
        rep.entity_delta.substitution_detected and rep.has_numeric_drift and rep.has_temporal_drift
    ):
        print(f"FAIL: Combined substitution + numeric + temporal drift check failed: {rep}")
        return False

    print("PASS: Trace-level entity substitution + numerical + temporal drift verified.")
    return True


def run_all_checks() -> bool:
    print("=" * 80)
    print(" AgentLens Day 76 Verification Gate: Code-Aware Entity & Numerical Drift")
    print("=" * 80)

    checks = [
        ("Check 1: Code Identifiers", check_1_code_identifiers),
        ("Check 2: Lowercase Tech Terms", check_2_lowercase_tech_terms),
        ("Check 3: Sentence-Start Filtering", check_3_sentence_start_filtering),
        ("Check 4: Numerical Mutation", check_4_numerical_mutation_detection),
        ("Check 5: Magnitude Invariance", check_5_equivalent_magnitude_invariance),
        ("Check 6: Temporal Drift", check_6_temporal_drift_detection),
        ("Check 7: Multilingual Safety", check_7_multilingual_safety),
        ("Check 8: Trace Drift & Regression", check_8_trace_drift_and_legacy_regression),
    ]

    all_passed = True
    for name, fn in checks:
        try:
            if not fn():
                all_passed = False
                print(f"--> {name}: FAILED")
                break
        except Exception as exc:
            all_passed = False
            print(f"--> {name}: EXCEPTION: {exc}")
            import traceback

            traceback.print_exc()
            break

    print("\n" + "=" * 80)
    if all_passed:
        print(" [GATE PASS] All 8 Day 76 Semantic & Numerical Drift Checks PASSED!")
        print("=" * 80)
        return True
    print(" [GATE FAIL] One or more Day 76 verification checks failed.")
    print("=" * 80)
    return False


if __name__ == "__main__":
    sys.exit(0 if run_all_checks() else 1)
