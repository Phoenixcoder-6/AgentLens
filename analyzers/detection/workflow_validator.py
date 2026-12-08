"""
analyzers/detection/workflow_validator.py — True DAG & Cycle-Bound Workflow Validator
=====================================================================================
Day 75 (Phase G — True DAG Traversal, Semantic i18n & Costing):
Validates linear chains, parallel fork/join DAGs, and cyclic reflection pipelines
without skipping non-linear topologies.

Capabilities:
  1. Kahn's algorithm topological sorting and BFS reachability checks for parallel DAGs.
  2. Parallel branch skip detection (`skipped_branch_v1`) and join synchronization
     ordering validation (`wrong_order_v1`) allowing sibling branches to run in any order.
  3. Reflection loop iteration bound enforcement (`cycle_bound_exceeded_v1`).
  4. Ping-pong / stagnant state oscillation detection between agents (`oscillating_cycle_v1`).
  5. Full backward compatibility on linear pipelines (`skipped_step_v1`, `wrong_order_v1`).
"""

from __future__ import annotations

from collections import Counter, deque

from app.interfaces import AnalysisResult, Analyzer
from config import config_loader
from config.topology import PipelineTopology, get_topology
from schema.models import (
    AgentStep,
    EvidenceRecord,
    EvidenceSource,
    FailureCategory,
    RuleMatch,
    RuleSeverity,
    RunTrace,
)

DEFAULT_MAX_ITERATIONS = 3
DEFAULT_MAX_OSCILLATIONS = 3


def kahn_topological_sort(
    nodes: list[str],
    edges: list[tuple[str, str]],
) -> tuple[list[str], bool]:
    """
    Run Kahn's algorithm on a directed graph `(nodes, edges)`.

    Returns:
        `(topo_order, has_cycle)`:
        - `topo_order`: list of nodes in valid topological order.
        - `has_cycle`: True if a cycle prevented visiting all nodes.
    """
    unique_nodes = list(dict.fromkeys(nodes))
    node_set = set(unique_nodes)
    adj: dict[str, list[str]] = {n: [] for n in unique_nodes}
    in_degree: dict[str, int] = {n: 0 for n in unique_nodes}

    for u, v in edges:
        if u in node_set and v in node_set:
            adj[u].append(v)
            in_degree[v] += 1

    queue: deque[str] = deque(n for n in unique_nodes if in_degree[n] == 0)
    topo_order: list[str] = []

    while queue:
        curr = queue.popleft()
        topo_order.append(curr)
        for nxt in adj[curr]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    has_cycle = len(topo_order) < len(unique_nodes)
    return topo_order, has_cycle


def _parse_parent_refs(parent_step: str | int | None) -> list[str]:
    """Parse single or comma-separated multi-parent step references (e.g. '2,3' -> ['2', '3'])."""
    if parent_step is None:
        return []
    raw = str(parent_step).strip()
    if not raw:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


class WorkflowValidator(Analyzer):
    """
    Validates that pipeline execution respects the expected DAG topology,
    parallel branch synchronization, and reflection loop cycle bounds.
    """

    def __init__(
        self,
        topology: PipelineTopology | None = None,
        max_iterations: int | None = None,
        max_oscillations: int | None = None,
    ) -> None:
        self._explicit_topology = topology
        self._explicit_max_iterations = max_iterations
        self._explicit_max_oscillations = max_oscillations

    @property
    def analyzer_id(self) -> str:
        return "workflow_validator"

    def _resolve_bounds(self) -> tuple[int, int]:
        wf_cfg = config_loader.get("arbiter", "workflow", {}) or {}
        max_iter = (
            self._explicit_max_iterations
            if self._explicit_max_iterations is not None
            else int(wf_cfg.get("max_iterations", DEFAULT_MAX_ITERATIONS))
        )
        max_osc = (
            self._explicit_max_oscillations
            if self._explicit_max_oscillations is not None
            else int(wf_cfg.get("max_oscillations", DEFAULT_MAX_OSCILLATIONS))
        )
        return max_iter, max_osc

    def analyze(self, trace: RunTrace) -> AnalysisResult:
        if not trace.steps:
            return AnalysisResult(
                skipped=True, skip_reason="No steps in trace", analyzer_id=self.analyzer_id
            )

        evidence: list[EvidenceRecord] = []
        max_iterations, max_oscillations = self._resolve_bounds()

        # Detect whether this trace exhibits cyclic iterations or parallel DAG branching
        has_cycles = bool(
            (trace.spans and any(getattr(s, "iteration_index", 0) > 0 for s in trace.spans))
            or len({s.agent for s in trace.steps}) < len(trace.steps)
        )
        has_parallel_fork = self._trace_has_parallel_structure(trace.steps)

        # 1. Structural DAG validation via step.parent_step & trace.spans (runs on all DAGs)
        evidence.extend(self._validate_structural_dag(trace))

        # 2. Expected topology validation via Kahn's topological sort & reachability
        topo = self._explicit_topology or get_topology()
        if self._should_apply_topology(trace, topo, has_cycles, has_parallel_fork):
            evidence.extend(self._validate_against_topology(trace, topo))

        # 3. Reflection cycle bounds & A <-> B oscillation detection
        evidence.extend(self._validate_cycle_bounds(trace, max_iterations))
        evidence.extend(self._validate_oscillations(trace, max_oscillations))

        return AnalysisResult(evidence=evidence, analyzer_id=self.analyzer_id)

    @staticmethod
    def _trace_has_parallel_structure(steps: list[AgentStep]) -> bool:
        """Return True if steps contain a fan-out fork (shared parent) or fan-in join (multi-parent)."""
        parent_children: Counter[str] = Counter()
        for step in steps:
            refs = _parse_parent_refs(step.parent_step)
            if len(refs) > 1:
                return True
            for ref in refs:
                parent_children[ref] += 1
                if parent_children[ref] > 1:
                    return True
        return False

    def _should_apply_topology(
        self,
        trace: RunTrace,
        topo: PipelineTopology,
        has_cycles: bool,
        has_parallel_fork: bool,
    ) -> bool:
        """
        Determine whether `topo` applies to `trace`.
        Always applies if caller explicitly injected a topology or if `trace.workflow == topo.name`.
        For default config topology, skips applying a foreign linear chain to unrelated
        self-describing cyclic or parallel workflows whose agents are outside `topo`.
        """
        if self._explicit_topology is not None:
            return True
        if trace.workflow == topo.name:
            return True

        topo_agents = set(topo.required_agent_order())
        executed_agents = {step.agent for step in trace.steps}

        if (has_cycles or has_parallel_fork) and not executed_agents.issubset(topo_agents):
            return False
        if not executed_agents.intersection(topo_agents) and (has_cycles or has_parallel_fork):
            return False

        return True

    def _validate_structural_dag(self, trace: RunTrace) -> list[EvidenceRecord]:
        """
        Validate explicit parent->child edges encoded on `trace.steps` (`parent_step`)
        using Kahn's algorithm and join-synchronization ordering checks.
        """
        evidence: list[EvidenceRecord] = []
        steps = trace.steps

        # Map step number string -> (execution position, AgentStep)
        step_by_ref: dict[str, tuple[int, AgentStep]] = {}
        nodes: list[str] = []
        for idx, step in enumerate(steps):
            ref = str(step.step)
            step_by_ref[ref] = (idx, step)
            nodes.append(ref)

        edges: list[tuple[str, str]] = []
        for idx, step in enumerate(steps):
            child_ref = str(step.step)
            parent_refs = _parse_parent_refs(step.parent_step)
            for p_ref in parent_refs:
                if p_ref not in step_by_ref:
                    evidence.append(
                        self._make_record(
                            rule_id="skipped_branch_v1",
                            category=FailureCategory.WORKFLOW,
                            description=(
                                f"Step {step.step} ('{step.agent}') references missing upstream "
                                f"branch/parent step '{p_ref}'."
                            ),
                            agent=step.agent,
                            step_idx=step.step,
                        )
                    )
                    continue

                p_idx, p_step = step_by_ref[p_ref]
                edges.append((p_ref, child_ref))
                if p_idx > idx:
                    evidence.append(
                        self._make_record(
                            rule_id="wrong_order_v1",
                            category=FailureCategory.WORKFLOW,
                            description=(
                                f"Join/downstream agent '{step.agent}' (step {step.step}) executed "
                                f"before upstream parent '{p_step.agent}' (step {p_step.step})."
                            ),
                            agent=step.agent,
                            step_idx=step.step,
                        )
                    )

        if edges:
            _order, has_static_cycle = kahn_topological_sort(nodes, edges)
            if has_static_cycle:
                last_step = steps[-1]
                evidence.append(
                    self._make_record(
                        rule_id="wrong_order_v1",
                        category=FailureCategory.WORKFLOW,
                        description=(
                            "Step parent references form an invalid dependency cycle in the "
                            "execution DAG (Kahn topological sort failed)."
                        ),
                        agent=last_step.agent,
                        step_idx=last_step.step,
                    )
                )

        return evidence

    def _validate_against_topology(
        self,
        trace: RunTrace,
        topo: PipelineTopology,
    ) -> list[EvidenceRecord]:
        """
        Validate `trace` against `topo` using Kahn's algorithm topological layers,
        reachability from roots, branch completeness, and directed edge ordering.
        """
        evidence: list[EvidenceRecord] = []
        required_agents = topo.required_agent_order()
        handoff_edges = topo.handoff_edges()
        is_dag = topo.is_dag()

        # Compute Kahn topological order & parallel branch membership
        topo_order, has_cycle = kahn_topological_sort(required_agents, handoff_edges)
        ordered_nodes = topo_order if not has_cycle else required_agents

        # Identify which nodes belong to parallel branches (fork children or join parents)
        out_degree: Counter[str] = Counter()
        in_degree: Counter[str] = Counter()
        adj: dict[str, list[str]] = {n: [] for n in ordered_nodes}
        for u, v in handoff_edges:
            out_degree[u] += 1
            in_degree[v] += 1
            if u in adj:
                adj[u].append(v)

        parallel_branch_nodes: set[str] = set()
        if is_dag:
            for u, v in handoff_edges:
                if out_degree[u] > 1 or in_degree[v] > 1:
                    if out_degree[u] > 1:
                        parallel_branch_nodes.add(v)
                    if in_degree[v] > 1:
                        parallel_branch_nodes.add(u)

        # Verify BFS reachability from root nodes in the topology
        roots = [n for n in ordered_nodes if in_degree[n] == 0]
        reachable: set[str] = set()
        bfs: deque[str] = deque(roots)
        while bfs:
            curr = bfs.popleft()
            if curr in reachable:
                continue
            reachable.add(curr)
            for nxt in adj.get(curr, []):
                if nxt not in reachable:
                    bfs.append(nxt)

        executed_agents = [step.agent for step in trace.steps]
        first_pos: dict[str, int] = {}
        for idx, agent_name in enumerate(executed_agents):
            if agent_name not in first_pos:
                first_pos[agent_name] = idx

        # 1. Missing required nodes / skipped parallel branches
        for required in ordered_nodes:
            if required not in first_pos:
                is_branch = is_dag and required in parallel_branch_nodes and required in reachable
                if is_branch:
                    evidence.append(
                        self._make_record(
                            rule_id="skipped_branch_v1",
                            category=FailureCategory.WORKFLOW,
                            description=(
                                f"Parallel DAG branch agent '{required}' was skipped and never "
                                f"executed."
                            ),
                            agent=required,
                            step_idx=-1,
                        )
                    )
                else:
                    evidence.append(
                        self._make_record(
                            rule_id="skipped_step_v1",
                            category=FailureCategory.WORKFLOW,
                            description=f"Required agent '{required}' is missing from the trace.",
                            agent=required,
                            step_idx=-1,
                        )
                    )

        # 2. Directed handoff / join synchronization ordering checks
        # Sibling parallel branches share no directed edge, so their relative order is unconstrained.
        for agent_a, agent_b in handoff_edges:
            if agent_a in first_pos and agent_b in first_pos:
                idx_a = first_pos[agent_a]
                idx_b = first_pos[agent_b]
                if idx_b < idx_a:
                    evidence.append(
                        self._make_record(
                            rule_id="wrong_order_v1",
                            category=FailureCategory.WORKFLOW,
                            description=f"Agent '{agent_b}' executed before '{agent_a}'.",
                            agent=agent_b,
                            step_idx=idx_b + 1,
                        )
                    )

        return evidence

    def _validate_cycle_bounds(
        self,
        trace: RunTrace,
        max_iterations: int,
    ) -> list[EvidenceRecord]:
        """
        Detect runaway reflection loops where `span.iteration_index > max_iterations`
        or an agent executes more than `max_iterations + 1` times in a trace.
        """
        evidence: list[EvidenceRecord] = []
        flagged_agents: set[str] = set()

        # 1. Check hierarchical TraceSpan iteration_index metadata
        if trace.spans:
            max_iter_by_agent: dict[str, int] = {}
            for span in trace.spans:
                it_idx = int(getattr(span, "iteration_index", 0) or 0)
                if it_idx > max_iterations:
                    prev = max_iter_by_agent.get(span.name, -1)
                    if it_idx > prev:
                        max_iter_by_agent[span.name] = it_idx

            for agent_name, peak_iter in max_iter_by_agent.items():
                flagged_agents.add(agent_name)
                matching_steps = [s.step for s in trace.steps if s.agent == agent_name]
                step_num = matching_steps[-1] if matching_steps else -1
                evidence.append(
                    self._make_record(
                        rule_id="cycle_bound_exceeded_v1",
                        category=FailureCategory.WORKFLOW,
                        description=(
                            f"Agent '{agent_name}' exceeded reflection loop bound: "
                            f"iteration_index={peak_iter} > max_iterations={max_iterations}."
                        ),
                        agent=agent_name,
                        step_idx=step_num,
                    )
                )

        # 2. Step-count fallback when spans do not carry iteration_index
        agent_counts: Counter[str] = Counter()
        for step in trace.steps:
            agent_counts[step.agent] += 1
            if agent_counts[step.agent] > max_iterations + 1 and step.agent not in flagged_agents:
                flagged_agents.add(step.agent)
                total_runs = sum(1 for s in trace.steps if s.agent == step.agent)
                evidence.append(
                    self._make_record(
                        rule_id="cycle_bound_exceeded_v1",
                        category=FailureCategory.WORKFLOW,
                        description=(
                            f"Agent '{step.agent}' executed {total_runs} times, exceeding "
                            f"maximum allowed iterations ({max_iterations + 1} total runs)."
                        ),
                        agent=step.agent,
                        step_idx=step.step,
                    )
                )

        return evidence

    def _validate_oscillations(
        self,
        trace: RunTrace,
        max_oscillations: int,
    ) -> list[EvidenceRecord]:
        """
        Detect alternating A <-> B ping-pong oscillation loops between two agents.
        Fires `oscillating_cycle_v1` if:
          - An alternating A -> B -> A -> B ... run reaches `max_oscillations` full round-trips, OR
          - An alternating run of >= 2 round-trips repeats identical non-empty outputs (stagnation).
        """
        evidence: list[EvidenceRecord] = []
        steps = trace.steps
        n = len(steps)
        if n < 4:
            return evidence

        reported_pairs: set[tuple[str, str]] = set()
        i = 0
        while i < n - 3:
            agent_a = steps[i].agent
            agent_b = steps[i + 1].agent
            if agent_a == agent_b:
                i += 1
                continue

            # Extend alternating sequence A, B, A, B, ...
            j = i + 2
            while j < n:
                expected = agent_a if (j - i) % 2 == 0 else agent_b
                if steps[j].agent == expected:
                    j += 1
                else:
                    break

            run_len = j - i
            round_trips = run_len // 2
            if round_trips >= 2:
                pair_key = (min(agent_a, agent_b), max(agent_a, agent_b))
                stagnant = self._has_stagnant_outputs(steps[i:j])

                if (round_trips >= max_oscillations or stagnant) and pair_key not in reported_pairs:
                    reported_pairs.add(pair_key)
                    end_step = steps[j - 1]
                    reason = (
                        "stagnant repeated outputs"
                        if stagnant and round_trips < max_oscillations
                        else f"{round_trips} alternating cycles >= limit {max_oscillations}"
                    )
                    evidence.append(
                        self._make_record(
                            rule_id="oscillating_cycle_v1",
                            category=FailureCategory.WORKFLOW,
                            description=(
                                f"Detected oscillating ping-pong loop between '{agent_a}' and "
                                f"'{agent_b}' ({reason})."
                            ),
                            agent=end_step.agent,
                            step_idx=end_step.step,
                        )
                    )
                i = j
            else:
                i += 1

        return evidence

    @staticmethod
    def _has_stagnant_outputs(osc_steps: list[AgentStep]) -> bool:
        """Return True if an agent in the alternating loop produces identical non-empty outputs."""
        last_output_by_agent: dict[str, str] = {}
        for step in osc_steps:
            out = (step.output or "").strip()
            if not out:
                continue
            prev = last_output_by_agent.get(step.agent)
            if prev is not None and prev == out:
                return True
            last_output_by_agent[step.agent] = out
        return False

    def _make_record(
        self, rule_id: str, category: FailureCategory, description: str, agent: str, step_idx: int
    ) -> EvidenceRecord:
        rule = RuleMatch(
            rule_id=rule_id,
            rule_version="1.0.0",
            category=category,
            description=description,
            severity=RuleSeverity.HIGH,
            agent=agent,
            step=step_idx if step_idx != -1 else None,
        )
        return EvidenceRecord(
            source=EvidenceSource.WORKFLOW_VALIDATOR,
            description=description,
            value="FAIL",
            rule_match=rule,
            agent=agent,
            step=step_idx if step_idx != -1 else None,
            confidence=1.0,
        )

    def run(self, trace: RunTrace) -> AnalysisResult:
        """Standard Analyzer execution alias."""
        return self.analyze(trace)
