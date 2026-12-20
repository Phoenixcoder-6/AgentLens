# AgentLens v2.1 Enterprise 50-Trace Regression & Benchmark Report

- **Release Version:** `v2.1.0`
- **Generated:** `2026-12-20T20:25:28.592829+00:00`
- **Overall Gate:** **RELEASE GATE PASSED**

## Certification Summary

| Gate | Target | Achieved | Status |
| :--- | :---: | :---: | :---: |
| Exact Causal Attribution (50 traces) | >= 90.0% | **92.0% (46/50)** | PASS |
| Binary Failure Detection (50 traces) | == 100.0% | **100.0% (50/50)** | PASS |
| Frozen Day 43 Baseline Preservation | >= 80.0% | **80.0% (16/20)** | PASS |
| v2.1 Enterprise Feature Checks | 100.0% | **9/9 (20/20 exact)** | PASS |

## v2.1 Enterprise Trace Breakdown (20 Traces)

| Run ID | Subset | Expected | Predicted | Exact | Feature Check |
| :--- | :--- | :--- | :--- | :---: | :---: |
| `v21_mt_clean_01` | `v21_multitenant` | PASS (pass / None) | PASS (pass / None) | PASS | PASS |
| `v21_mt_clean_02` | `v21_multitenant` | PASS (pass / None) | PASS (pass / None) | PASS | PASS |
| `v21_mt_exec_fail_03` | `v21_multitenant` | FAIL (execution_failure / crm_executor) | FAIL (execution_failure / crm_executor) | PASS | PASS |
| `v21_mt_il_fail_04` | `v21_multitenant` | FAIL (workflow_failure / writer) | FAIL (workflow_failure / writer) | PASS | PASS |
| `v21_dag_diamond_pass_05` | `v21_dag_cycles` | PASS (pass / None) | PASS (pass / None) | PASS | PASS |
| `v21_dag_cycle_bound_06` | `v21_dag_cycles` | FAIL (workflow_failure / critic) | FAIL (workflow_failure / critic) | PASS | PASS |
| `v21_dag_skipped_branch_07` | `v21_dag_cycles` | FAIL (workflow_failure / worker_b) | FAIL (workflow_failure / worker_b) | PASS | PASS |
| `v21_dag_join_order_08` | `v21_dag_cycles` | FAIL (workflow_failure / aggregator) | FAIL (workflow_failure / aggregator) | PASS | PASS |
| `v21_sem_code_pass_09` | `v21_semantic_drift` | PASS (pass / None) | PASS (pass / None) | PASS | PASS |
| `v21_sem_num_drift_10` | `v21_semantic_drift` | FAIL (reasoning_failure / synthesizer) | FAIL (reasoning_failure / synthesizer) | PASS | PASS |
| `v21_sem_temporal_drift_11` | `v21_semantic_drift` | FAIL (reasoning_failure / reporter) | FAIL (reasoning_failure / reporter) | PASS | PASS |
| `v21_sem_hallucination_12` | `v21_semantic_drift` | FAIL (reasoning_failure / writer) | FAIL (reasoning_failure / writer) | PASS | PASS |
| `v21_cost_hetero_pass_13` | `v21_hetero_costing` | PASS (pass / None) | PASS (pass / None) | PASS | PASS |
| `v21_cost_parallel_iso_14` | `v21_hetero_costing` | FAIL (execution_failure / branch_a_o1) | FAIL (execution_failure / branch_a_o1) | PASS | PASS |
| `v21_cost_multimodel_il_15` | `v21_hetero_costing` | FAIL (workflow_failure / writer) | FAIL (workflow_failure / writer) | PASS | PASS |
| `v21_cost_grounded_p1_16` | `v21_hetero_costing` | FAIL (reasoning_failure / o1_reasoner) | FAIL (reasoning_failure / o1_reasoner) | PASS | PASS |
| `v21_otlp_stitched_pass_17` | `v21_otlp_blob_ast` | PASS (pass / None) | PASS (pass / None) | PASS | PASS |
| `v21_otlp_stitched_fail_18` | `v21_otlp_blob_ast` | FAIL (execution_failure / otlp_tool_runner) | FAIL (execution_failure / otlp_tool_runner) | PASS | PASS |
| `v21_blob_xml_remed_19` | `v21_otlp_blob_ast` | FAIL (workflow_failure / writer) | FAIL (workflow_failure / writer) | PASS | PASS |
| `v21_json_schema_remed_20` | `v21_otlp_blob_ast` | FAIL (workflow_failure / transformer) | FAIL (workflow_failure / transformer) | PASS | PASS |
