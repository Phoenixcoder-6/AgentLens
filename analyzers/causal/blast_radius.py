"""
analyzers/causal/blast_radius.py — Heterogeneous Error Blast Radius & Financial Impact Calculator
=================================================================================================
Day 63 / Day 77 (Phase G — True DAG Traversal, Semantic i18n & Costing):
Quantifies the computational and financial waste caused by a root-cause error
in multi-agent workflows.

Capabilities:
  - Dynamic per-step / per-span model pricing resolution (o1, GPT-4o, Claude 3.5 Sonnet,
    Gemini 2.5 Pro, Llama-3, provider-prefixed & versioned model IDs, config overrides).
  - Directed graph reachability (BFS from root causes along directed DAG edges) to
    isolate independent parallel branches from false-positive waste accounting.
  - Per-model USD financial waste breakdown (`model_cost_breakdown`).
  - Full backward compatibility with explicit uniform `pricing` overrides and legacy presets.
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any

from pydantic import BaseModel

from analyzers.causal.fault_tree import CausalGraph, CausalGraphEngine, CausalNode
from schema.models import (
    AnalysisBundle,
    BlastRadiusReport,
    RunTrace,
    TokenUsage,
)

# Standard provider token pricing registry (USD per 1,000,000 tokens)
MODEL_PRICING_REGISTRY: dict[str, dict[str, Any]] = {
    "default": {"prompt_cost_per_million": 3.00, "completion_cost_per_million": 15.00},
    # OpenAI
    "o1": {"prompt_cost_per_million": 15.00, "completion_cost_per_million": 60.00},
    "o1-preview": {"prompt_cost_per_million": 15.00, "completion_cost_per_million": 60.00},
    "o1-mini": {"prompt_cost_per_million": 3.00, "completion_cost_per_million": 12.00},
    "o3-mini": {"prompt_cost_per_million": 1.10, "completion_cost_per_million": 4.40},
    "gpt-4o": {"prompt_cost_per_million": 2.50, "completion_cost_per_million": 10.00},
    "gpt-4o-mini": {"prompt_cost_per_million": 0.15, "completion_cost_per_million": 0.60},
    "gpt-4-turbo": {"prompt_cost_per_million": 10.00, "completion_cost_per_million": 30.00},
    "gpt-4": {"prompt_cost_per_million": 30.00, "completion_cost_per_million": 60.00},
    "gpt-3.5-turbo": {"prompt_cost_per_million": 0.50, "completion_cost_per_million": 1.50},
    "gpt-oss-120b": {"prompt_cost_per_million": 0.15, "completion_cost_per_million": 0.60},
    "gpt-oss-20b": {"prompt_cost_per_million": 0.075, "completion_cost_per_million": 0.30},
    # Anthropic
    "claude-3-5-sonnet": {"prompt_cost_per_million": 3.00, "completion_cost_per_million": 15.00},
    "claude-3.5-sonnet": {"prompt_cost_per_million": 3.00, "completion_cost_per_million": 15.00},
    "claude-3-5-haiku": {"prompt_cost_per_million": 0.80, "completion_cost_per_million": 4.00},
    "claude-3.5-haiku": {"prompt_cost_per_million": 0.80, "completion_cost_per_million": 4.00},
    "claude-3-opus": {"prompt_cost_per_million": 15.00, "completion_cost_per_million": 75.00},
    "claude-3-sonnet": {"prompt_cost_per_million": 3.00, "completion_cost_per_million": 15.00},
    "claude-3-haiku": {"prompt_cost_per_million": 0.25, "completion_cost_per_million": 1.25},
    "claude-sonnet-4": {"prompt_cost_per_million": 3.00, "completion_cost_per_million": 15.00},
    # Google Gemini
    "gemini-2.5-pro": {"prompt_cost_per_million": 1.25, "completion_cost_per_million": 10.00},
    "gemini-2.0-flash": {"prompt_cost_per_million": 0.10, "completion_cost_per_million": 0.40},
    "gemini-1.5-pro": {"prompt_cost_per_million": 1.25, "completion_cost_per_million": 5.00},
    "gemini-1.5-flash": {"prompt_cost_per_million": 0.075, "completion_cost_per_million": 0.30},
    # Meta Llama / Groq
    "llama-3-70b-groq": {"prompt_cost_per_million": 0.59, "completion_cost_per_million": 0.79},
    "llama-3-70b": {"prompt_cost_per_million": 0.59, "completion_cost_per_million": 0.79},
    "llama-3.1-70b": {"prompt_cost_per_million": 0.59, "completion_cost_per_million": 0.79},
    "llama-3.3-70b": {"prompt_cost_per_million": 0.59, "completion_cost_per_million": 0.79},
    "llama3-70b-8192": {"prompt_cost_per_million": 0.59, "completion_cost_per_million": 0.79},
    "llama-3-8b": {"prompt_cost_per_million": 0.05, "completion_cost_per_million": 0.08},
    "llama-3.1-8b": {"prompt_cost_per_million": 0.05, "completion_cost_per_million": 0.08},
    "llama3-8b-8192": {"prompt_cost_per_million": 0.05, "completion_cost_per_million": 0.08},
    # Flat config fallback
    "flat_config": {"flat_cost_per_token": 0.000005},
}

# Pre-sorted registry keys (longest first) so `gpt-4o-mini` matches before `gpt-4o`, `o1-mini` before `o1`
_SORTED_MODEL_KEYS: tuple[str, ...] = tuple(
    sorted(
        (k for k in MODEL_PRICING_REGISTRY if k not in ("default", "flat_config")),
        key=len,
        reverse=True,
    )
)


def compute_reachable_downstream(
    root_ids: list[str],
    edges: list[list[str]],
) -> set[str]:
    """
    Traverse directed edges (`source -> target`) via BFS starting strictly from `root_ids`.
    Returns all strictly downstream node IDs reachable from at least one root cause.
    Independent parallel branches and upstream ancestors are never included.
    """
    if not root_ids or not edges:
        return set()

    adj: dict[str, list[str]] = defaultdict(list)
    for edge in edges:
        if len(edge) >= 2:
            adj[edge[0]].append(edge[1])

    root_set = set(root_ids)
    visited: set[str] = set(root_set)
    queue: deque[str] = deque(root_ids)
    downstream: set[str] = set()

    while queue:
        curr = queue.popleft()
        for nxt in adj.get(curr, []):
            if nxt not in visited:
                visited.add(nxt)
                downstream.add(nxt)
                queue.append(nxt)

    return downstream


class TokenPricing(BaseModel):
    """
    Token pricing model for calculating USD financial cost.
    Prices are expressed in USD per 1,000,000 tokens (standard provider convention).
    """

    model_name: str = "default"
    prompt_cost_per_million: float = 3.00  # $3.00 / 1M prompt tokens
    completion_cost_per_million: float = 15.00  # $15.00 / 1M completion tokens
    flat_cost_per_token: float | None = None  # Optional uniform per-token rate

    def calculate_cost(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int | None = None,
    ) -> float:
        """Calculate total USD cost for the given token consumption."""
        if self.flat_cost_per_token is not None:
            total = (
                total_tokens if total_tokens is not None else (prompt_tokens + completion_tokens)
            )
            return round(total * self.flat_cost_per_token, 6)

        prompt_cost = (prompt_tokens / 1_000_000.0) * self.prompt_cost_per_million
        completion_cost = (completion_tokens / 1_000_000.0) * self.completion_cost_per_million
        return round(prompt_cost + completion_cost, 6)

    @classmethod
    def get_preset(cls, name: str) -> TokenPricing:
        """Return a predefined pricing preset."""
        cfg = MODEL_PRICING_REGISTRY.get(name.lower(), MODEL_PRICING_REGISTRY["default"])
        return cls(model_name=name, **cfg)

    @classmethod
    def resolve_model(
        cls,
        model_name: str | None,
        fallback: TokenPricing | None = None,
    ) -> TokenPricing:
        """
        Dynamically resolve token pricing for a given LLM model ID.
        Handles provider prefixes (e.g. 'openai/o1', 'anthropic/claude-3-5-sonnet-20241022'),
        version suffixes, and optional overrides in `config/config.yaml` (`llm.model_pricing`).
        """
        default_pricing = fallback or cls.get_preset("default")
        if not model_name or not str(model_name).strip():
            return default_pricing

        raw = str(model_name).strip()
        lower = raw.lower()
        stripped = lower.split("/", 1)[-1] if "/" in lower else lower

        # 1. Check optional config.yaml custom model pricing overrides
        try:
            from config.config_loader import get

            custom_map = get("llm", "model_pricing", {}) or {}
            if isinstance(custom_map, dict):
                for candidate in (lower, stripped):
                    if candidate in custom_map and isinstance(custom_map[candidate], dict):
                        return cls(model_name=candidate, **custom_map[candidate])
        except Exception:
            pass

        # 2. Exact match in built-in registry (full name or provider-stripped name)
        for candidate in (lower, stripped):
            if candidate in MODEL_PRICING_REGISTRY:
                return cls(model_name=candidate, **MODEL_PRICING_REGISTRY[candidate])

        # 3. Longest-prefix match (e.g. 'gpt-4o-2024-08-06' -> 'gpt-4o', 'o1-2024-12-17' -> 'o1')
        for key in _SORTED_MODEL_KEYS:
            if stripped == key or stripped.startswith(f"{key}-") or stripped.startswith(f"{key}:"):
                return cls(model_name=key, **MODEL_PRICING_REGISTRY[key])

        return default_pricing

    @classmethod
    def from_config(cls) -> TokenPricing:
        """Build a TokenPricing instance from config/config.yaml if available."""
        try:
            from config.config_loader import get

            rate = get("llm", "cost_per_token_usd")
            if rate is not None and float(rate) > 0:
                return cls(model_name="flat_config", flat_cost_per_token=float(rate))
        except Exception:
            pass
        return cls.get_preset("default")


class BlastRadiusCalculator:
    """
    Computes computational waste, token loss, and heterogeneous USD financial impact
    caused by root-cause errors in multi-agent workflows.
    """

    def __init__(self, default_pricing: TokenPricing | None = None) -> None:
        self.pricing: TokenPricing = default_pricing or TokenPricing.get_preset("default")
        self.graph_engine = CausalGraphEngine()

    @staticmethod
    def _build_model_lookup(run_trace: RunTrace) -> dict[str, str]:
        """Build node_id -> model_name lookup from TraceSpans and AgentSteps."""
        lookup: dict[str, str] = {}
        for span in run_trace.spans:
            model = CausalGraphEngine._extract_span_model(span)
            if model:
                lookup[span.span_id] = model
        for step in run_trace.steps:
            if step.model:
                lookup[f"step_{step.step}"] = step.model.strip()
        return lookup

    @staticmethod
    def _node_token_counts(node: CausalNode) -> tuple[int, int, int]:
        """Return `(prompt, completion, total)` tokens for a node with 60/40 split fallback."""
        p = node.tokens_prompt
        c = node.tokens_completion
        t = node.tokens_total
        if t > 0 and (p + c) == 0:
            p = int(t * 0.6)
            c = t - p
        return p, c, t

    def calculate(
        self,
        run_trace: RunTrace,
        causal_graph: CausalGraph | None = None,
        analysis_bundle: AnalysisBundle | None = None,
        pricing: TokenPricing | None = None,
        include_root_cause: bool = False,
    ) -> BlastRadiusReport:
        """
        Calculate the error blast radius and heterogeneous financial waste for a run.

        Args:
            run_trace: The trace containing spans or steps.
            causal_graph: Optional precomputed CausalGraph from Day 62.
            analysis_bundle: Optional Arbiter analysis bundle.
            pricing: Optional explicit uniform TokenPricing override (disables per-model resolution).
            include_root_cause: If True, include the root cause node in wasted compute.
                               Default is False (only downstream collateral waste is counted).

        Returns:
            BlastRadiusReport quantifying waste, reachability-isolated impact, and per-model costs.
        """
        active_pricing = pricing or self.pricing

        # Ensure causal graph is available
        graph = causal_graph
        if graph is None:
            graph = self.graph_engine.build_graph(
                run_trace,
                analysis_bundle=analysis_bundle,
            )

        total_steps = len(run_trace.spans) if run_trace.spans else len(run_trace.steps)

        # Clean run check: zero root causes
        if not graph.root_causes or total_steps == 0:
            return BlastRadiusReport(
                run_id=run_trace.run_id,
                total_steps=total_steps,
                tainted_steps_count=0,
                tainted_steps_ratio=0.0,
                wasted_tokens=TokenUsage(prompt=0, completion=0, total=0),
                wasted_cost_usd=0.0,
                wasted_latency_ms=0.0,
                impacted_agents=[],
                pricing_model=active_pricing.model_name,
                model_cost_breakdown={},
                summary="Clean pipeline run. Zero blast radius and zero financial waste.",
            )

        # Day 77.2: Directed graph reachability strictly isolates downstream tainted nodes
        # from unaffected parallel branches and upstream ancestors.
        downstream_reachable = compute_reachable_downstream(graph.root_causes, graph.edges)
        candidate_downstream = set(graph.cascades + graph.passthroughs)
        if graph.edges:
            nodes_in_edges: set[str] = set()
            for edge in graph.edges:
                if len(edge) >= 2:
                    nodes_in_edges.add(edge[0])
                    nodes_in_edges.add(edge[1])
            tainted_node_ids: set[str] = {
                nid
                for nid in candidate_downstream
                if nid in downstream_reachable or nid not in nodes_in_edges
            }
        else:
            tainted_node_ids = candidate_downstream

        if include_root_cause:
            tainted_node_ids.update(graph.root_causes)

        tainted_nodes = [node for nid, node in graph.nodes.items() if nid in tainted_node_ids]
        tainted_count = len(tainted_nodes)
        ratio = min(1.0, round(tainted_count / max(total_steps, 1), 4))

        # Aggregate wasted tokens, latency, and heterogeneous per-step model cost (Day 77.1)
        model_lookup = self._build_model_lookup(run_trace)
        wasted_prompt = 0
        wasted_completion = 0
        wasted_total = 0
        wasted_latency = 0.0
        wasted_cost = 0.0
        model_breakdown: dict[str, float] = {}
        resolved_models: set[str] = set()

        for node in tainted_nodes:
            p_tok, c_tok, t_tok = self._node_token_counts(node)
            wasted_prompt += p_tok
            wasted_completion += c_tok
            wasted_total += t_tok
            wasted_latency += node.latency_ms

            if pricing is not None:
                # Explicit uniform pricing override requested by caller
                node_pricing = pricing
            else:
                raw_model = node.model or model_lookup.get(node.node_id, "")
                if raw_model:
                    node_pricing = TokenPricing.resolve_model(raw_model, fallback=self.pricing)
                else:
                    node_pricing = self.pricing

            node_cost = node_pricing.calculate_cost(
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                total_tokens=t_tok,
            )
            wasted_cost += node_cost
            resolved_models.add(node_pricing.model_name)
            model_breakdown[node_pricing.model_name] = round(
                model_breakdown.get(node_pricing.model_name, 0.0) + node_cost,
                6,
            )

        wasted_cost = round(wasted_cost, 6)

        if pricing is not None:
            report_pricing_model = pricing.model_name
        elif len(resolved_models) > 1:
            report_pricing_model = "heterogeneous"
        elif len(resolved_models) == 1:
            report_pricing_model = next(iter(resolved_models))
        else:
            report_pricing_model = active_pricing.model_name

        impacted_agents: list[str] = []
        for n in tainted_nodes:
            if n.name not in impacted_agents:
                impacted_agents.append(n.name)

        root_cause_agent = None
        primary_root = graph.get_root_cause()
        if primary_root:
            root_cause_agent = primary_root.name

        summary = (
            f"Blast radius: {tainted_count} of {total_steps} steps tainted ({ratio:.1%}). "
            f"Wasted {wasted_total:,} tokens (${wasted_cost:.6f} USD) and {wasted_latency:,.1f}ms "
            f"across impacted agents: {', '.join(impacted_agents) if impacted_agents else 'None'}."
        )

        return BlastRadiusReport(
            run_id=run_trace.run_id,
            root_cause_agent=root_cause_agent,
            root_cause_node_id=graph.primary_root_cause_node,
            tainted_steps_ratio=ratio,
            total_steps=total_steps,
            tainted_steps_count=tainted_count,
            wasted_tokens=TokenUsage(
                prompt=wasted_prompt,
                completion=wasted_completion,
                total=wasted_total,
            ),
            wasted_cost_usd=wasted_cost,
            wasted_latency_ms=round(wasted_latency, 2),
            impacted_agents=impacted_agents,
            pricing_model=report_pricing_model,
            model_cost_breakdown=model_breakdown,
            summary=summary,
        )
