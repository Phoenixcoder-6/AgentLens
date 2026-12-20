"""
tests/test_v2_1_enterprise_gate.py — Day 82: AgentLens v2.1 Enterprise Final Release Gate Tests
===============================================================================================
Certifies the 50-trace extended enterprise regression benchmark, version consistency
(v2.1.0), and end-to-end Phase E–H enterprise feature readiness.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import agentlens
from scripts.run_v2_1_regression import (
    MIN_BASELINE_ACCURACY,
    MIN_V21_BINARY_ACCURACY,
    MIN_V21_EXACT_ACCURACY,
    run_v2_1_regression,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_v21_release_version_consistency() -> None:
    """Verify v2.1.0 release version is aligned across root, core manifest, setup.py, and SDK."""
    root_toml = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    core_toml = tomllib.loads(
        (REPO_ROOT / "packaging" / "agentlens-core" / "pyproject.toml").read_text(encoding="utf-8")
    )
    setup_text = (REPO_ROOT / "setup.py").read_text(encoding="utf-8")

    assert root_toml["project"]["version"] == "2.1.0"
    assert core_toml["project"]["version"] == "2.1.0"
    assert 'version="2.1.0"' in setup_text
    assert agentlens.__version__ == "2.1.0"


def test_v21_50_trace_regression_runner(tmp_path: Path) -> None:
    """Execute the full 50-trace v2.1 enterprise regression suite and certify all gates."""
    out_json = tmp_path / "regression_v2_1.json"
    out_md = tmp_path / "REGRESSION_REPORT_V2_1.md"

    result = run_v2_1_regression(output_json=out_json, output_md=out_md)

    assert result["passed"] is True
    assert result["release_version"] == "v2.1.0"
    assert result["total_traces"] == 50
    assert out_json.exists()
    assert out_md.exists()

    gates = result["gates"]
    assert gates["exact_attribution_gate"]["achieved"] >= MIN_V21_EXACT_ACCURACY
    assert gates["exact_attribution_gate"]["passed"] is True

    assert gates["binary_detection_gate"]["achieved"] == MIN_V21_BINARY_ACCURACY
    assert gates["binary_detection_gate"]["passed"] is True

    assert gates["baseline_preservation_gate"]["achieved"] >= MIN_BASELINE_ACCURACY
    assert gates["baseline_preservation_gate"]["correct"] >= 16
    assert gates["baseline_preservation_gate"]["passed"] is True

    v21_gate = gates["v21_enterprise_features_gate"]
    assert v21_gate["v21_total"] == 20
    assert v21_gate["v21_exact"] == 20
    assert v21_gate["v21_binary"] == 20
    assert v21_gate["passed"] is True

    md_text = out_md.read_text(encoding="utf-8")
    assert "AgentLens v2.1 Enterprise 50-Trace Regression & Benchmark Report" in md_text
    assert "RELEASE GATE PASSED" in md_text


def test_v21_persisted_validation_artifacts() -> None:
    """Verify committed validation/regression_v2_1.json & REGRESSION_REPORT_V2_1.md are certified."""
    reg_json = REPO_ROOT / "validation" / "regression_v2_1.json"
    reg_md = REPO_ROOT / "validation" / "REGRESSION_REPORT_V2_1.md"

    assert reg_json.exists(), "validation/regression_v2_1.json must exist"
    assert reg_md.exists(), "validation/REGRESSION_REPORT_V2_1.md must exist"

    data = json.loads(reg_json.read_text(encoding="utf-8"))
    assert data["passed"] is True
    assert data["release_version"] == "v2.1.0"
    assert data["total_traces"] == 50
    assert data["gates"]["exact_attribution_gate"]["achieved"] >= 0.90
    assert data["gates"]["binary_detection_gate"]["achieved"] == 1.00
    assert len(data["comparisons"]) == 50


def test_v21_all_enterprise_subsets_represented() -> None:
    """Verify the 50-trace benchmark covers frozen, v2, demo, and all 4 v2.1 enterprise subsets."""
    reg_json = REPO_ROOT / "validation" / "regression_v2_1.json"
    data = json.loads(reg_json.read_text(encoding="utf-8"))
    subsets = {row["corpus_subset"] for row in data["comparisons"]}

    expected_subsets = {
        "frozen_labeled",
        "phase_b_multi_agent",
        "enterprise_demo",
        "v21_multitenant",
        "v21_dag_cycles",
        "v21_semantic_drift",
        "v21_hetero_costing",
        "v21_otlp_blob_ast",
    }
    assert expected_subsets.issubset(subsets)


def test_v21_phase_verification_scripts_present() -> None:
    """Verify all Phase E–H verification gate scripts (Days 67–82) exist in scripts/."""
    scripts_dir = REPO_ROOT / "scripts"
    for day in range(67, 83):
        script_path = scripts_dir / f"verify_day{day}.py"
        assert script_path.exists(), f"Missing release gate script: {script_path.name}"
