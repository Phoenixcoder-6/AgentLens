"""
config/topology.py — Config-Driven Multi-Agent Topology Resolver
=================================================================
Day 40a: Decouples detection rules and workflow validation from hardcoded
agent names ("researcher", "writer", "verifier") by resolving agents via
their configured roles (`information_gatherer`, `synthesizer`, `quality_checker`)
and `receives_from` handoff edges in `config/config.yaml` (`pipeline.agents`).
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from config import config_loader
from schema.models import AgentStep

if TYPE_CHECKING:
    from schema.models import RunTrace

ROLE_GATHERER = "information_gatherer"
ROLE_SYNTHESIZER = "synthesizer"
ROLE_CHECKER = "quality_checker"

# Synonyms mapped to canonical roles when inferring topology from @trace_agent(role=...)
_ROLE_SYNONYMS: dict[str, str] = {
    # Gatherer aliases
    "information_gatherer": ROLE_GATHERER,
    "gatherer": ROLE_GATHERER,
    "researcher": ROLE_GATHERER,
    "retriever": ROLE_GATHERER,
    "fetcher": ROLE_GATHERER,
    "collector": ROLE_GATHERER,
    "search": ROLE_GATHERER,
    "searcher": ROLE_GATHERER,
    "rag": ROLE_GATHERER,
    "rag_retriever": ROLE_GATHERER,
    "loader": ROLE_GATHERER,
    "extractor": ROLE_GATHERER,
    # Synthesizer aliases
    "synthesizer": ROLE_SYNTHESIZER,
    "writer": ROLE_SYNTHESIZER,
    "summarizer": ROLE_SYNTHESIZER,
    "responder": ROLE_SYNTHESIZER,
    "generator": ROLE_SYNTHESIZER,
    "coder": ROLE_SYNTHESIZER,
    "author": ROLE_SYNTHESIZER,
    "drafter": ROLE_SYNTHESIZER,
    "analyst": ROLE_SYNTHESIZER,
    "reporter": ROLE_SYNTHESIZER,
    "composer": ROLE_SYNTHESIZER,
    "transformer": ROLE_SYNTHESIZER,
    # Quality checker aliases
    "quality_checker": ROLE_CHECKER,
    "checker": ROLE_CHECKER,
    "verifier": ROLE_CHECKER,
    "reviewer": ROLE_CHECKER,
    "auditor": ROLE_CHECKER,
    "critic": ROLE_CHECKER,
    "validator": ROLE_CHECKER,
    "judge": ROLE_CHECKER,
    "guardrail": ROLE_CHECKER,
    "qa": ROLE_CHECKER,
}

_PROMPT_ROLE_RE = re.compile(r"\bRole:\s*([A-Za-z0-9_-]+)", re.IGNORECASE)


def normalize_role_label(raw_role: str | None) -> str | None:
    """Normalize a user-declared role label (e.g. 'retriever', 'coder', 'reviewer') to a canonical role."""
    if not raw_role:
        return None
    cleaned = str(raw_role).strip().lower().replace(" ", "_").replace("-", "_")
    return _ROLE_SYNONYMS.get(cleaned)


DEFAULT_AGENTS: list[dict[str, str | None]] = [
    {"id": "researcher", "role": ROLE_GATHERER, "receives_from": None},
    {"id": "writer", "role": ROLE_SYNTHESIZER, "receives_from": "researcher"},
    {"id": "verifier", "role": ROLE_CHECKER, "receives_from": "writer"},
]

_DEFAULT_IDS = ["researcher", "writer", "verifier"]


@dataclass(frozen=True)
class AgentNodeSpec:
    """Topology specification for a single agent node (linear or multi-parent DAG)."""

    id: str
    role: str
    receives_from: str | None = None
    parents: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.parents and self.receives_from:
            object.__setattr__(self, "parents", (self.receives_from,))
        elif self.parents and self.receives_from is None:
            object.__setattr__(self, "receives_from", self.parents[0])


class PipelineTopology:
    """
    Resolves agent IDs, roles, and handoff edges from `pipeline.agents` in `config.yaml`.
    """

    def __init__(
        self,
        agents: list[dict[str, Any]] | None = None,
        workflow_required_agents: list[str] | None = None,
        pipeline_name: str | None = None,
    ) -> None:
        raw_agents = agents if agents is not None else self._load_raw_agents()
        self.name: str = pipeline_name or str(
            config_loader.get("pipeline", "name", "research_report_pipeline")
            or "research_report_pipeline"
        )

        parsed: list[AgentNodeSpec] = []
        for idx, item in enumerate(raw_agents):
            if not isinstance(item, dict) or not item.get("id"):
                continue
            agent_id = str(item["id"])
            role = str(item.get("role") or self._infer_role(idx, len(raw_agents)))
            raw_parents = item.get("receives_from")
            parents: tuple[str, ...]
            if isinstance(raw_parents, (list, tuple)):
                parents = tuple(str(p) for p in raw_parents if p)
            elif raw_parents is None and idx > 0 and parsed:
                parents = (parsed[-1].id,)
            elif raw_parents:
                parents = (str(raw_parents),)
            else:
                parents = ()

            parsed.append(
                AgentNodeSpec(
                    id=agent_id,
                    role=role,
                    receives_from=parents[0] if parents else None,
                    parents=parents,
                )
            )

        if not parsed:
            parsed = [
                AgentNodeSpec(
                    id=str(d["id"]),
                    role=str(d["role"]),
                    receives_from=d["receives_from"],
                )
                for d in DEFAULT_AGENTS
            ]

        self.nodes: list[AgentNodeSpec] = parsed
        self._workflow_override = workflow_required_agents

    @staticmethod
    def _infer_role(index: int, total: int) -> str:
        if index == 0:
            return ROLE_GATHERER
        if index == 1 or total == 2:
            return ROLE_SYNTHESIZER
        return ROLE_CHECKER

    @staticmethod
    def _load_raw_agents() -> list[dict[str, Any]]:
        try:
            configured = config_loader.get("pipeline", "agents", None)
            if isinstance(configured, list) and configured:
                return configured
        except Exception:
            pass
        return list(DEFAULT_AGENTS)

    def agent_ids_for_role(self, role: str) -> list[str]:
        """Return all configured agent IDs matching the given role."""
        return [node.id for node in self.nodes if node.role == role]

    def primary_agent_for_role(self, role: str) -> str | None:
        """Return the primary (first) agent ID for `role`, or None if role is absent."""
        ids = self.agent_ids_for_role(role)
        return ids[0] if ids else None

    def get_node(self, agent_id: str) -> AgentNodeSpec | None:
        """Look up AgentNodeSpec by agent ID."""
        for node in self.nodes:
            if node.id == agent_id:
                return node
        return None

    def upstream_agent_for(self, agent_id: str) -> str | None:
        """Return the `receives_from` upstream agent ID for `agent_id`."""
        node = self.get_node(agent_id)
        if node and node.receives_from:
            return node.receives_from
        return None

    def find_steps_for_role(self, steps: list[AgentStep], role: str) -> list[AgentStep]:
        """Return all trace steps executed by any agent configured with `role`."""
        target_ids = set(self.agent_ids_for_role(role))
        if not target_ids:
            return []
        return [s for s in steps if s.agent in target_ids]

    def find_step_for_role(self, steps: list[AgentStep], role: str) -> AgentStep | None:
        """Return the last trace step executed by an agent with `role`, or None."""
        matching = self.find_steps_for_role(steps, role)
        return matching[-1] if matching else None

    def find_upstream_step(
        self, steps: list[AgentStep], target_step: AgentStep | None
    ) -> AgentStep | None:
        """
        Find the upstream step that `target_step` receives from according to topology.
        Falls back to the `information_gatherer` step if no explicit upstream match exists.
        """
        if target_step is None:
            return None
        upstream_id = self.upstream_agent_for(target_step.agent)
        if upstream_id:
            upstream_steps = [
                s for s in steps if s.agent == upstream_id and s.step <= target_step.step
            ]
            if not upstream_steps:
                upstream_steps = [s for s in steps if s.agent == upstream_id]
            if upstream_steps:
                return upstream_steps[-1]
        return self.find_step_for_role(steps, ROLE_GATHERER)

    def required_agent_order(self) -> list[str]:
        """
        Return ordered list of required agent IDs for workflow validation.
        Honors `pipeline.agents` topology, while respecting explicit overrides to
        `arbiter.workflow.required_agents` when `pipeline.agents` is at default.
        """
        topo_ids = [node.id for node in self.nodes]
        if self._workflow_override is not None:
            return list(self._workflow_override)

        try:
            wf_cfg = config_loader.get("arbiter", "workflow", {}) or {}
            wf_req = wf_cfg.get("required_agents")
            if (
                isinstance(wf_req, list)
                and wf_req
                and topo_ids == _DEFAULT_IDS
                and wf_req != _DEFAULT_IDS
            ):
                return [str(a) for a in wf_req]
        except Exception:
            pass

        return topo_ids

    def handoff_edges(self) -> list[tuple[str, str]]:
        """
        Return ordered `(from_agent_id, to_agent_id)` handoff pairs.
        Supports multi-parent DAG edges when `receives_from` is a list of parents.
        """
        req = self.required_agent_order()
        topo_ids = [node.id for node in self.nodes]
        if req == topo_ids:
            edges: list[tuple[str, str]] = []
            for node in self.nodes:
                for parent in node.parents:
                    edges.append((parent, node.id))
            if edges:
                return edges

        return [(req[i], req[i + 1]) for i in range(len(req) - 1)]

    def is_dag(self) -> bool:
        """Return True if the topology contains a parallel fork (out-degree > 1) or join (in-degree > 1)."""
        out_deg: dict[str, int] = {}
        for u, _v in self.handoff_edges():
            out_deg[u] = out_deg.get(u, 0) + 1
            if out_deg[u] > 1:
                return True
        return any(len(node.parents) > 1 for node in self.nodes)

    def topological_layers(self) -> list[list[str]]:
        """
        Compute topological execution layers using Kahn's algorithm.
        Each layer contains nodes whose upstream dependencies are satisfied by prior layers
        (i.e. nodes in the same layer may execute in parallel in any relative order).
        Raises ValueError if the static topology graph contains a cycle.
        """
        node_ids = [node.id for node in self.nodes]
        node_set = set(node_ids)
        adj: dict[str, list[str]] = {nid: [] for nid in node_ids}
        in_degree: dict[str, int] = {nid: 0 for nid in node_ids}

        for u, v in self.handoff_edges():
            if u in node_set and v in node_set:
                adj[u].append(v)
                in_degree[v] += 1

        queue: deque[str] = deque(nid for nid in node_ids if in_degree[nid] == 0)
        layers: list[list[str]] = []
        visited = 0

        while queue:
            layer_size = len(queue)
            layer: list[str] = []
            for _ in range(layer_size):
                curr = queue.popleft()
                layer.append(curr)
                visited += 1
                for nxt in adj[curr]:
                    in_degree[nxt] -= 1
                    if in_degree[nxt] == 0:
                        queue.append(nxt)
            layers.append(layer)

        if visited != len(node_ids):
            raise ValueError(
                "Static pipeline topology contains a cycle and cannot be topologically sorted."
            )

        return layers

    def topological_order(self) -> list[str]:
        """Return a valid Kahn topological ordering of all topology nodes."""
        return [nid for layer in self.topological_layers() for nid in layer]

    @classmethod
    def from_trace(cls, trace: RunTrace) -> PipelineTopology | None:
        """
        Auto-infer a PipelineTopology directly from a RunTrace's `@trace_agent(role=...)`
        span attributes or prompt role tags (`Role: <role>`).

        Returns None if the trace contains no explicit role annotations so callers can
        safely fall back to configured defaults.
        """
        if not trace.steps:
            return None

        # Map agent name -> declared raw role from spans or step prompts
        declared_roles: dict[str, str] = {}
        for span in getattr(trace, "spans", None) or []:
            attrs = getattr(span, "attributes", None) or {}
            raw_role = attrs.get("role") or attrs.get("agent.role")
            if raw_role and span.name:
                norm = normalize_role_label(str(raw_role))
                if norm:
                    declared_roles[span.name] = norm

        for step in trace.steps:
            if step.agent in declared_roles:
                continue
            m = _PROMPT_ROLE_RE.search(step.prompt or "")
            if m:
                norm = normalize_role_label(m.group(1))
                if norm:
                    declared_roles[step.agent] = norm

        if not declared_roles:
            return None

        # Build ordered agent specs and parent links from trace execution order
        step_by_num: dict[str, str] = {str(s.step): s.agent for s in trace.steps}
        seen_agents: list[str] = []
        parents_by_agent: dict[str, list[str]] = {}
        for idx, step in enumerate(trace.steps):
            if step.agent not in seen_agents:
                seen_agents.append(step.agent)
            if step.agent not in parents_by_agent:
                parents_by_agent[step.agent] = []
            if step.parent_step:
                for pref in str(step.parent_step).split(","):
                    p_agent = step_by_num.get(pref.strip())
                    if (
                        p_agent
                        and p_agent != step.agent
                        and p_agent not in parents_by_agent[step.agent]
                    ):
                        parents_by_agent[step.agent].append(p_agent)
            elif idx > 0:
                prev_agent = trace.steps[idx - 1].agent
                if prev_agent != step.agent and prev_agent not in parents_by_agent[step.agent]:
                    parents_by_agent[step.agent].append(prev_agent)

        agent_specs: list[dict[str, Any]] = []
        for idx, aid in enumerate(seen_agents):
            role = declared_roles.get(aid) or cls._infer_role(idx, len(seen_agents))
            p_list = parents_by_agent.get(aid, [])
            receives_from: str | list[str] | None
            if len(p_list) > 1:
                receives_from = p_list
            elif len(p_list) == 1:
                receives_from = p_list[0]
            else:
                receives_from = None
            agent_specs.append({"id": aid, "role": role, "receives_from": receives_from})

        return cls(agents=agent_specs, pipeline_name=trace.workflow)


def _load_named_pipeline_agents(workflow: str) -> list[dict[str, Any]] | None:
    """Look up a per-workflow agent list under `pipelines.<workflow>.agents` in config.yaml."""
    if not workflow:
        return None
    try:
        pipelines_cfg = config_loader.get("pipelines", None, {}) or {}
        if isinstance(pipelines_cfg, dict):
            wf_entry = pipelines_cfg.get(workflow)
            if isinstance(wf_entry, dict):
                wf_agents = wf_entry.get("agents")
                if isinstance(wf_agents, list) and wf_agents:
                    return wf_agents
    except Exception:
        pass
    return None


def get_topology(
    agents: list[dict[str, Any]] | None = None,
    workflow_required_agents: list[str] | None = None,
    *,
    workflow: str | None = None,
    trace: RunTrace | None = None,
    infer_from_trace: bool = False,
) -> PipelineTopology:
    """
    Build and return the active PipelineTopology.

    Resolution order:
      1. Explicit `agents` override.
      2. Named workflow entry under `pipelines.<workflow>.agents` in `config.yaml`.
      3. When `infer_from_trace=True` and `trace` contains custom agents not matching
         the default configured topology, auto-infer roles from `@trace_agent(role=...)`
         span attributes / prompt role tags.
      4. Default `pipeline.agents` topology from `config.yaml`.
    """
    if agents is not None:
        return PipelineTopology(
            agents=agents,
            workflow_required_agents=workflow_required_agents,
            pipeline_name=workflow or (trace.workflow if trace else None),
        )

    wf_name = workflow or (trace.workflow if trace else None)
    if wf_name:
        named_agents = _load_named_pipeline_agents(wf_name)
        if named_agents:
            return PipelineTopology(
                agents=named_agents,
                workflow_required_agents=workflow_required_agents,
                pipeline_name=wf_name,
            )

    default_topo = PipelineTopology(
        agents=None,
        workflow_required_agents=workflow_required_agents,
    )

    if infer_from_trace and trace is not None and trace.steps:
        default_ids = {n.id for n in default_topo.nodes}
        trace_ids = {s.agent for s in trace.steps}
        if trace_ids.isdisjoint(default_ids):
            inferred = PipelineTopology.from_trace(trace)
            if inferred is not None:
                return inferred

    return default_topo
