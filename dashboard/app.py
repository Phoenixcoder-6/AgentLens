"""
dashboard/app.py — AgentLens Dashboard v2
==========================================
6 views, matching the Run Explorer screenshot design.

Run: python -m dashboard.app
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Ensure project root is in sys.path
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from nicegui import app, run, ui  # noqa: E402

import dashboard.state as state  # noqa: E402
from dashboard.auth import (  # noqa: E402
    check_page_access,
    get_current_user,
    is_dashboard_auth_enabled,
    render_login_page,
    render_user_badge,
)
from dashboard.dag_renderer import DAGRenderer  # noqa: E402
from dashboard.theme import (  # noqa: E402
    AMBER,
    BG,
    BG_SIDEBAR,
    BORDER,
    CARD,
    CAUSE_COLOR,
    CYAN,
    GLOBAL_CSS,
    GRAY,
    GREEN,
    PRIORITY_COLOR,
    PURPLE,
    RED,
    STEP_COLOR,
    TEXT,
    TEXT_DIM,
    TEXT_MUTED,
    VERDICT_COLOR,
    badge,
    bar_html,
    cause_badge,
    diff_key_badge,
    fmt_ms,
    fmt_state_val,
    priority_badge,
    priority_row_bg,
    rule_badge,
    stale_badge,
    verdict_badge,
)

# ─────────────────────────────────────────────────────────────────────────────
# Shared layout helpers
# ─────────────────────────────────────────────────────────────────────────────


def inject_css():
    ui.add_head_html(GLOBAL_CSS)
    ui.query("body").style(f"background:{BG};color:{TEXT};")


def _logo_html() -> str:
    return """
    <img src="/assets/logo.png"
         style="width:30px;height:30px;border-radius:7px;object-fit:cover;flex-shrink:0;"
         alt="AgentLens logo"
         onerror="this.style.display='none';this.nextElementSibling.style.display='flex'" />
    <div style="display:none;width:30px;height:30px;
                background:linear-gradient(135deg,#8b5cf6,#06b6d4);
                border-radius:7px;align-items:center;justify-content:center;
                font-weight:700;font-size:12px;color:#fff;flex-shrink:0;">AL</div>
    <span style="font-size:15px;font-weight:700;color:#e2e8f0;">AgentLens</span>
    """


def _cost_ticker() -> str:
    try:
        status = state.get_budget_status()
        cost = float(status["cost_usd"])
        budget = float(status["budget_usd"])
        if status["exceeded"]:
            return (
                f'<span class="al-cost-alert" style="background:{RED}22;color:{RED};'
                f"border:1px solid {RED}55;border-radius:6px;padding:3px 10px;"
                f'font-size:11px;font-weight:700;margin-right:8px;">'
                f"BUDGET ALERT: ~${cost:.4f} &gt; ${budget:.2f} limit</span>"
                f'<span class="al-cost">~${cost:.4f} est.</span>'
            )
        return f'<span class="al-cost">~${cost:.4f} est.</span>'
    except Exception:
        return ""


def header(pipeline_name: str = "research_report_pipeline"):
    banner_html = ""
    try:
        status = state.get_budget_status()
        if status["exceeded"]:
            cost = float(status["cost_usd"])
            budget = float(status["budget_usd"])
            banner_html = f"""
            <div class="al-budget-banner" style="background:{AMBER}18;border-bottom:1px solid {AMBER}55;
                        color:{AMBER};padding:6px 24px;font-size:12px;font-weight:600;
                        display:flex;align-items:center;gap:8px;">
              <span>&#9888; Cost Budget Alert: Total estimated session cost (~${cost:.4f}) exceeds configured budget_alert_usd (${budget:.2f}).</span>
            </div>
            """
    except Exception:
        pass

    ui.html(f"""
    <div class="al-header">
      {_logo_html()}
      <span style="color:{TEXT_DIM};font-size:18px;padding:0 4px;">|</span>
      <span style="font-size:12px;color:{TEXT_MUTED};font-family:'JetBrains Mono',monospace;">
        {pipeline_name}
      </span>
      <div style="flex:1;"></div>
      {_cost_ticker()}
    </div>
    {banner_html}
    """)
    try:
        render_user_badge()
    except Exception:
        pass


def nav_bar(active: str, run_id: str = ""):
    """Top navigation tabs. active = one of: runs, metrics, diff, timeline, evidence, explain"""
    global_tabs = [
        ("🔍", "Runs", "runs", "/"),
        ("📈", "Metrics", "metrics", "/metrics"),
        ("⚖️", "Diff", "diff", "/diff"),
        ("📖", "Rules", "rules", "/rules"),
    ]
    run_tabs = (
        [
            ("⏱", "Timeline", "timeline", f"/run/{run_id}"),
            ("🔬", "Evidence", "evidence", f"/run/{run_id}/evidence"),
            ("✦", "Explain", "explain", f"/run/{run_id}/explain"),
        ]
        if run_id
        else []
    )

    tabs_html = ""
    for icon, label, key, href in global_tabs:
        cls = "al-nav-tab active" if active == key else "al-nav-tab"
        tabs_html += f'<a href="{href}" class="{cls}">{icon} {label}</a>'

    if run_tabs:
        tabs_html += '<div class="al-nav-divider"></div>'
        tabs_html += f'<span style="font-size:10px;color:{TEXT_DIM};padding:0 6px;font-family:monospace;">{run_id[:14]}…</span>'
        for icon, label, key, href in run_tabs:
            cls = "al-nav-tab active" if active == key else "al-nav-tab"
            tabs_html += f'<a href="{href}" class="{cls}">{icon} {label}</a>'

    ui.html(f'<div class="al-nav">{tabs_html}</div>')


# ── Login Page ───────────────────────────────────────────────────────────────
@ui.page("/login")
def login_page():
    render_login_page()


# ─────────────────────────────────────────────────────────────────────────────
# Page 1 — Run Explorer  /
# ─────────────────────────────────────────────────────────────────────────────


@ui.page("/")
def runs_page():
    user = check_page_access()
    if user is None and is_dashboard_auth_enabled():
        return
    inject_css()
    header()
    nav_bar("runs")

    effective_tenant = (
        None if (user and user.can_view_all_tenants) else (user.tenant_id if user else None)
    )

    with ui.element("div").classes("al-content"):
        # ── Filter state ──────────────────────────────────────────────────────
        agents = ["All agents"] + state.get_unique_agents()

        SORT_OPTIONS = {
            "Newest first": "date",
            "Highest priority": "priority",
            "Slowest runs": "latency",
        }

        # ── Section header ─────────────────────────────────────────────────────
        with ui.element("div").style(
            "display:flex;align-items:center;justify-content:space-between;margin-bottom:16px;"
        ):
            ui.html('<div class="al-section">Run Explorer</div>')

        # ── Functional Filter bar ─────────────────────────────────────────────
        with ui.element("div").style(
            f"display:flex;align-items:flex-end;gap:10px;flex-wrap:wrap;"
            f"margin-bottom:20px;padding:14px 16px;"
            f"background:{CARD};border:1px solid {BORDER};border-radius:10px;"
        ):
            with ui.element("div").style("display:flex;flex-direction:column;gap:4px;"):
                ui.html(
                    f'<span style="font-size:10px;color:{TEXT_MUTED};font-weight:600;letter-spacing:1px;text-transform:uppercase;">Agent</span>'
                )
                agent_select = (
                    ui.select(
                        agents,
                        value="All agents",
                    )
                    .style(
                        f"background:{CARD};border:1px solid {BORDER};border-radius:7px;"
                        f"padding:5px 10px;font-size:12px;color:{TEXT};min-width:140px;"
                    )
                    .props("dense outlined")
                )

            with ui.element("div").style("display:flex;flex-direction:column;gap:4px;"):
                ui.html(
                    f'<span style="font-size:10px;color:{TEXT_MUTED};font-weight:600;letter-spacing:1px;text-transform:uppercase;">Verdict</span>'
                )
                verdict_select = (
                    ui.select(
                        ["All", "P1", "P2", "P3", "P4", "P5", "UNANALYZED"],
                        value="All",
                    )
                    .style(
                        f"background:{CARD};border:1px solid {BORDER};border-radius:7px;"
                        f"padding:5px 10px;font-size:12px;color:{TEXT};min-width:120px;"
                    )
                    .props("dense outlined")
                )

            with ui.element("div").style("display:flex;flex-direction:column;gap:4px;"):
                ui.html(
                    f'<span style="font-size:10px;color:{TEXT_MUTED};font-weight:600;letter-spacing:1px;text-transform:uppercase;">From</span>'
                )
                date_from = (
                    ui.input(placeholder="YYYY-MM-DD")
                    .style(
                        f"background:{CARD};border:1px solid {BORDER};border-radius:7px;"
                        f"padding:5px 10px;font-size:12px;color:{TEXT};width:130px;"
                    )
                    .props("dense outlined")
                )

            with ui.element("div").style("display:flex;flex-direction:column;gap:4px;"):
                ui.html(
                    f'<span style="font-size:10px;color:{TEXT_MUTED};font-weight:600;letter-spacing:1px;text-transform:uppercase;">To</span>'
                )
                date_to = (
                    ui.input(placeholder="YYYY-MM-DD")
                    .style(
                        f"background:{CARD};border:1px solid {BORDER};border-radius:7px;"
                        f"padding:5px 10px;font-size:12px;color:{TEXT};width:130px;"
                    )
                    .props("dense outlined")
                )

            with ui.element("div").style("display:flex;flex-direction:column;gap:4px;"):
                ui.html(
                    f'<span style="font-size:10px;color:{TEXT_MUTED};font-weight:600;letter-spacing:1px;text-transform:uppercase;">Sort</span>'
                )
                sort_select = (
                    ui.select(
                        list(SORT_OPTIONS.keys()),
                        value="Newest first",
                    )
                    .style(
                        f"background:{CARD};border:1px solid {BORDER};border-radius:7px;"
                        f"padding:5px 10px;font-size:12px;color:{TEXT};min-width:140px;"
                    )
                    .props("dense outlined")
                )

            ui.element("div").style("flex:1;")  # spacer

            apply_btn = ui.button("Apply").style(
                f"background:{PURPLE}22;color:{PURPLE};border:1px solid {PURPLE}44;"
                f"border-radius:7px;padding:6px 16px;font-size:12px;font-weight:600;"
            )
            reset_btn = ui.button("Reset").style(
                f"background:transparent;color:{TEXT_MUTED};border:1px solid {BORDER};"
                f"border-radius:7px;padding:6px 14px;font-size:12px;"
            )

        # ── Stat cards container (live-updatable) ─────────────────────────────
        stats_container = ui.element("div").style(
            "display:flex;gap:12px;margin-bottom:20px;flex-wrap:wrap;"
        )

        def _render_stat_cards(runs: list[state.RunRow]):
            stats_container.clear()
            agg = state.get_aggregate_stats(runs)
            avg_lat = agg["avg_latency"]
            total_tok = agg["total_tokens"]
            top_agent = agg["top_failing_agent"] or "—"

            with stats_container:
                for label, val, color, sub in [
                    ("Total Runs", str(agg["total"]), PURPLE, f"{agg['analyzed']} analyzed"),
                    ("Avg Latency", fmt_ms(avg_lat), CYAN, "per pipeline run"),
                    (
                        "Total Tokens",
                        f"{total_tok:,}",
                        AMBER,
                        f"~${total_tok * state.get_cost_per_token():.3f} est.",
                    ),
                    (
                        "P1/P2 Issues",
                        str(agg["p1_p2_count"]),
                        RED if agg["p1_p2_count"] else GREEN,
                        f"Top blamed: {top_agent}",
                    ),
                ]:
                    ui.html(f"""
                    <div class="al-stat">
                      <div class="al-stat-label">{label}</div>
                      <div class="al-stat-value" style="color:{color};">{val}</div>
                      <div class="al-stat-sub">{sub}</div>
                    </div>
                    """)

        # ── Runs table container (re-renderable) ──────────────────────────────
        COLS = "2fr 1.5fr 90px 100px 80px 60px"
        table_container = ui.element("div")

        def _render_table(runs: list[state.RunRow]):
            table_container.clear()
            with table_container:
                with ui.element("div").classes("al-table"):
                    ui.html(f"""
                    <div class="al-thead" style="grid-template-columns:{COLS};">
                      <span>Run / Topic</span>
                      <span>Primary Cause</span>
                      <span>Priority</span>
                      <span>Verdict</span>
                      <span>Latency</span>
                      <span title="Stale verdict">⚠</span>
                    </div>
                    """)

                    if not runs:
                        ui.html(f"""
                        <div style="padding:48px;text-align:center;color:{TEXT_MUTED};">
                          <div style="font-size:36px;margin-bottom:12px;">🔬</div>
                          <div>No runs match current filters.</div>
                          <div style="font-size:12px;margin-top:8px;">
                            Run: <code style="color:{PURPLE};">python app/main.py --topic "..."</code>
                          </div>
                        </div>
                        """)

                    for r in runs:
                        _run_row(r, COLS, stats_container, _render_stat_cards)

        # Initial render
        initial_runs = state.list_runs(limit=50, tenant_id=effective_tenant)
        _render_stat_cards(initial_runs)
        _render_table(initial_runs)

        # ── Filter / Reset handlers ───────────────────────────────────────────
        def apply_filters():
            sort_key = SORT_OPTIONS.get(sort_select.value, "date")
            runs = state.list_runs(
                limit=200,
                agent_filter=agent_select.value if agent_select.value != "All agents" else None,
                verdict_filter=verdict_select.value if verdict_select.value != "All" else None,
                date_from=date_from.value or None,
                date_to=date_to.value or None,
                sort_by=sort_key,
                tenant_id=effective_tenant,
            )
            _render_stat_cards(runs)
            _render_table(runs)

        def reset_filters():
            agent_select.set_value("All agents")
            verdict_select.set_value("All")
            date_from.set_value("")
            date_to.set_value("")
            sort_select.set_value("Newest first")
            runs = state.list_runs(limit=50, tenant_id=effective_tenant)
            _render_stat_cards(runs)
            _render_table(runs)

        apply_btn.on("click", lambda _: apply_filters())
        reset_btn.on("click", lambda _: reset_filters())


def _run_row(
    r: state.RunRow,
    cols: str,
    stats_container=None,
    render_stat_cards_fn=None,
):

    cached = state.get_cached(r.run_id)
    bundle = cached.bundle if cached else None
    loss = cached.loss_result if cached else None

    # Day 29: Use priority-level row tint (P1=crimson … P5=faint green)
    bg = priority_row_bg(r.verdict_level)

    # Primary cause display
    if bundle:
        cause_str = bundle.primary_cause.value
        agent_str = bundle.primary_agent or ""
        cause_disp = (
            f"{cause_str.capitalize()} {'in handoff' if 'workflow' in cause_str else ''}"
            f'<br><span style="font-size:11px;color:{TEXT_MUTED};font-family:monospace;">({agent_str})</span>'
        )
    else:
        cause_disp = f'<span style="color:{TEXT_DIM};">—</span>'

    # Priority badge column
    if bundle:
        priority_disp = priority_badge(bundle.priority_level.value)
    else:
        priority_disp = f'<span style="color:{TEXT_DIM};font-size:12px;">—</span>'

    verdict_disp = (
        verdict_badge(loss.verdict if loss else "UNKNOWN", bundle.grounded if bundle else False)
        if bundle
        else f'<span style="color:{TEXT_DIM};font-size:12px;">Unanalyzed</span>'
    )

    # Stale badge column
    stale_disp = stale_badge() if r.stale_verdict else ""

    # Row container
    row_el = (
        ui.element("div").style(f"background:{bg};grid-template-columns:{cols};").classes("al-trow")
    )

    with row_el:
        with ui.element("div").classes("al-tcell"):
            ui.html(f"""
            <div>
              <div style="font-size:13px;font-weight:500;">{r.topic or r.workflow}</div>
              <div class="al-mono" style="font-size:10px;color:{TEXT_MUTED};margin-top:3px;">{r.run_id}</div>
              <div style="font-size:10px;color:{TEXT_DIM};margin-top:2px;">{r.timestamp}</div>
            </div>
            """)
        with ui.element("div").classes("al-tcell"):
            cause_el = ui.html(f'<div style="font-size:13px;line-height:1.5;">{cause_disp}</div>')
        with ui.element("div").classes("al-tcell"):
            priority_el = ui.html(priority_disp)
        with ui.element("div").classes("al-tcell"):
            verdict_el = ui.html(verdict_disp)
        with ui.element("div").classes("al-tcell"):
            ui.html(f'<span style="font-size:13px;">{fmt_ms(r.latency_ms)}</span>')
        with ui.element("div").classes("al-tcell"):
            ui.html(stale_disp)

    # Inline expansion panel (hidden by default)
    expansion = ui.element("div").classes("al-expansion")
    expansion.set_visibility(False)

    with expansion:
        if bundle:
            _inline_verdict_panel(bundle, loss, r.run_id)
        else:
            _inline_analyze_panel(
                r.run_id,
                expansion,
                row_el,
                cols,
                cause_el,
                verdict_el,
                priority_el=priority_el,
                stats_container=stats_container,
                render_stat_cards_fn=render_stat_cards_fn,
            )

    # Click row → toggle expansion
    row_el.on("click", lambda e, exp=expansion: exp.set_visibility(not exp.visible))


def _toggle(el):
    """Toggle display:none on a NiceGUI element."""
    # Use client-side JS for instant response
    ui.run_javascript(
        f"var el = document.getElementById('{el.id}'); el.style.display = el.style.display === 'none' ? 'block' : 'none';"
    )


def _inline_verdict_panel(bundle, loss, run_id: str):
    conf = f"{loss.confidence:.0%}" if loss else "—"
    verdict_str = loss.verdict if loss else "UNKNOWN"

    # Build markdown in Python so it can be passed safely via json.dumps
    import json as _j

    md = (
        f"## AgentLens Verdict\n"
        f"**Run:** `{run_id}`\n"
        f"**Verdict:** {verdict_str} ({bundle.priority_level.value})\n"
        f"**Cause:** {bundle.primary_cause.value}\n"
        f"**Agent:** {bundle.primary_agent or 'N/A'}\n"
        f"**Confidence:** {conf}\n"
        f"**Grounded:** {'Yes' if bundle.grounded else 'No'}"
    )

    with ui.element("div").style("display:flex;gap:24px;flex-wrap:wrap;align-items:flex-start;"):
        for label, html_val in [
            ("Priority", priority_badge(bundle.priority_level.value)),
            ("Cause", cause_badge(bundle.primary_cause.value)),
        ]:
            with ui.element("div"):
                ui.html(f'<div class="al-section" style="margin-bottom:6px;">{label}</div>')
                ui.html(html_val)

        ag_color = STEP_COLOR.get(bundle.primary_agent or "", GRAY)
        grnd_color = "#22c55e" if bundle.grounded else TEXT_MUTED
        grnd_txt = "\u2713 Yes" if bundle.grounded else "\u2717 No (heuristic)"

        with ui.element("div"):
            ui.html('<div class="al-section" style="margin-bottom:6px;">Agent</div>')
            ui.html(
                f'<span style="font-size:13px;font-weight:500;color:{ag_color};">{bundle.primary_agent or "N/A"}</span>'
            )

        with ui.element("div"):
            ui.html('<div class="al-section" style="margin-bottom:6px;">Confidence</div>')
            ui.html(f'<span style="font-size:13px;font-weight:600;">{conf}</span>')

        with ui.element("div"):
            ui.html('<div class="al-section" style="margin-bottom:6px;">Grounded</div>')
            ui.html(f'<span style="color:{grnd_color};">{grnd_txt}</span>')

        # Action buttons
        with ui.element("div").style("margin-left:auto;display:flex;gap:8px;align-items:center;"):

            async def _copy(text=md):
                await ui.run_javascript(f"navigator.clipboard.writeText({_j.dumps(text)})")
                ui.notify("\u2713 Copied!", type="positive", position="top", timeout=1500)

            ui.button("\U0001f4cb Copy verdict", on_click=_copy).props("flat dense").style(
                f"color:{TEXT_MUTED};font-size:11px;border:1px solid {BORDER};"
                "border-radius:6px;padding:4px 10px;"
            )
            ui.html(
                f'<a href="/run/{run_id}" style="font-size:12px;color:{PURPLE};text-decoration:none;'
                f'padding:4px 10px;border:1px solid {PURPLE}44;border-radius:6px;">Open trace \u2192</a>'
            )
            ui.html(
                f'<a href="/run/{run_id}/explain" style="font-size:12px;color:{CYAN};text-decoration:none;'
                f'padding:4px 10px;border:1px solid {CYAN}44;border-radius:6px;">\u2726 Explain</a>'
            )

        # Day 65: Interactive Visual DAG in Run Explorer inline expansion
        try:
            causal_graph = state.get_causal_graph(run_id)
            if causal_graph and causal_graph.nodes:
                with ui.element("div").style(
                    f"width:100%;margin-top:16px;border-top:1px solid {BORDER};padding-top:14px;"
                ):
                    ui.html(
                        '<div class="al-section" style="margin-bottom:8px;">Causal Fault Propagation DAG</div>'
                    )
                    ui.html(DAGRenderer().get_legend_html())
                    ui.mermaid(DAGRenderer().render_mermaid(causal_graph, orientation="LR")).style(
                        "width:100%;max-width:100%;overflow-x:auto;"
                    )
        except Exception:
            pass


def _inline_analyze_panel(
    run_id: str,
    expansion,
    row_el,
    cols: str,
    cause_el=None,
    verdict_el=None,
    priority_el=None,
    stats_container=None,
    render_stat_cards_fn=None,
):
    content_area = ui.element("div")

    async def analyze():
        content_area.clear()
        with content_area:
            with ui.element("div").style(
                f"display:flex;align-items:center;gap:10px;color:{TEXT_MUTED};"
            ):
                ui.spinner(size="xs").style(f"color:{PURPLE};")
                ui.label("Analyzing… (LLM calls, ~8-10s)")

        result = await run.io_bound(state.run_full_analysis, run_id)
        content_area.clear()

        with content_area:
            if result.error or not result.bundle:
                ui.html(f'<span style="color:{RED};">{result.error or "Analysis failed"}</span>')
            else:
                _inline_verdict_panel(result.bundle, result.loss_result, run_id)

                # ── Update the row cells so the table reflects the verdict ──
                bundle = result.bundle
                loss = result.loss_result
                p_level = bundle.priority_level.value
                verdict = loss.verdict if loss else ("PASS" if p_level == "P5" else "UNKNOWN")

                # Update cause cell
                if cause_el is not None:
                    cause_str = bundle.primary_cause.value
                    agent_str = bundle.primary_agent or ""
                    new_cause = (
                        f"{cause_str.capitalize()} {'in handoff' if 'workflow' in cause_str else ''}"
                        f'<br><span style="font-size:11px;color:{TEXT_MUTED};font-family:monospace;">({agent_str})</span>'
                    )
                    cause_el.set_content(
                        f'<div style="font-size:13px;line-height:1.5;">{new_cause}</div>'
                    )

                # Update priority badge cell (Day 29)
                if priority_el is not None:
                    priority_el.set_content(priority_badge(p_level))

                # Update verdict cell
                if verdict_el is not None:
                    verdict_el.set_content(verdict_badge(verdict, bundle.grounded))

                # Update row background tint using priority level (Day 29)
                new_bg = priority_row_bg(p_level)
                row_el.style(f"background:{new_bg};grid-template-columns:{cols};")

                # Refresh stat cards if callback provided (Day 29)
                if render_stat_cards_fn is not None:
                    refreshed_runs = state.list_runs(limit=50)
                    render_stat_cards_fn(refreshed_runs)

    with content_area:
        user = get_current_user()
        if user and not user.can_analyze:
            ui.html(
                f'<span style="font-size:12px;color:{TEXT_MUTED};font-style:italic;">'
                f"Analysis not run (Viewer role: read-only access)</span>"
            )
        else:
            ui.button("▶  Analyze this run", on_click=analyze).style(
                f"background:{PURPLE}22;color:{PURPLE};border:1px solid {PURPLE}44;"
                f"border-radius:7px;padding:7px 16px;font-size:13px;font-weight:600;"
            )


# ─────────────────────────────────────────────────────────────────────────────
# Page 2 — Trace Timeline  /run/{run_id}
# ─────────────────────────────────────────────────────────────────────────────


@ui.page("/run/{run_id}")
def trace_page(run_id: str):
    user = check_page_access()
    if user is None and is_dashboard_auth_enabled():
        return
    inject_css()
    header()
    nav_bar("timeline", run_id)

    with ui.element("div").classes("al-content"):
        # ── Breadcrumb ─────────────────────────────────────────────────────────
        ui.html(f"""
        <div style="display:flex;align-items:center;gap:8px;margin-bottom:20px;">
          <a href="/" style="color:{TEXT_MUTED};text-decoration:none;font-size:12px;">Runs</a>
          <span style="color:{TEXT_DIM};">›</span>
          <span class="al-mono" style="font-size:12px;">{run_id}</span>
          <span style="color:{TEXT_DIM};">›</span>
          <span style="font-size:12px;color:{TEXT};">Trace Timeline</span>
        </div>
        """)

        # Load DB steps (for latency/token bars) and timeline detail (for state)
        steps_db = state.get_steps(run_id)
        timeline = state.get_timeline_data(run_id)

        # Build a lookup from agent → DB step row
        db_step_by_agent = {s.agent: s for s in steps_db}

        if not steps_db:
            ui.html(f'<div style="color:{TEXT_MUTED};">No steps found for this run.</div>')
            return

        max_lat = max((s.latency_ms for s in steps_db), default=1) or 1

        # Blamed agent from analysis cache
        cached = state.get_cached(run_id)
        blamed_agent = cached.bundle.primary_agent if (cached and cached.bundle) else None

        blamed_suffix = (
            f'  <span style="font-size:11px;color:{AMBER};">&#9888; Blamed: {blamed_agent}</span>'
            if blamed_agent
            else ""
        )
        # Day 65: Interactive Visual DAG
        try:
            causal_graph = state.get_causal_graph(run_id)
            if causal_graph and causal_graph.nodes:
                with ui.element("div").style(
                    f"background:{CARD};border:1px solid {BORDER};border-radius:10px;padding:16px 20px;margin-bottom:20px;"
                ):
                    with ui.element("div").style(
                        "display:flex;align-items:center;justify-content:space-between;margin-bottom:12px;"
                    ):
                        ui.html('<div class="al-section">Interactive Causal Fault DAG</div>')
                        ui.html(
                            f'<span style="font-size:11px;color:{TEXT_MUTED};">{len(causal_graph.nodes)} execution nodes</span>'
                        )
                    ui.html(DAGRenderer().get_legend_html())
                    ui.mermaid(DAGRenderer().render_mermaid(causal_graph, orientation="LR")).style(
                        "width:100%;max-width:100%;overflow-x:auto;"
                    )
        except Exception:
            pass

        ui.html(
            f'<div class="al-section" style="margin-bottom:16px;">'
            f"Step-by-step pipeline execution{blamed_suffix}"
            f"</div>"
        )

        # ── Helper: render one state card (input or output) ────────────────────
        def _render_state_card(
            label: str,
            state_dict: dict,
            diff: dict,
            side: str,  # "input" or "output"
        ) -> None:
            """Render a before or after state card with diff-coloured key/values."""
            added = set(diff.get("added", []))
            modified = set(diff.get("modified", []))
            dropped = set(diff.get("dropped", []))

            ui.html(f'<div class="al-state-card-label">{label}</div>')
            if not state_dict:
                ui.html(
                    f'<div style="color:{TEXT_DIM};font-size:11px;font-family:monospace;">—  (no state captured)</div>'
                )
                return

            for key, val in state_dict.items():
                disp = fmt_state_val(val)
                # Determine CSS modifier class
                if side == "output":
                    if key in dropped:
                        css_cls = "dropped"
                    elif key in added:
                        css_cls = "added"
                    elif key in modified:
                        css_cls = "changed"
                    else:
                        css_cls = ""
                else:
                    css_cls = ""

                ui.html(f"""
                <div class="al-state-kv">
                  <span class="al-state-key">{key}</span>
                  <span class="al-state-val {css_cls}">{disp}</span>
                </div>
                """)

        # ── Helper: render diff badge row ─────────────────────────────────────
        def _render_diff_row(diff: dict) -> None:
            parts = []
            for category in ("added", "modified", "dropped"):
                for key in diff.get(category, []):
                    parts.append(diff_key_badge(key, category))
            if not parts:
                parts.append(
                    f'<span style="font-size:11px;color:{TEXT_DIM};">no state changes detected</span>'
                )
            ui.html(f'<div class="al-diff-row">{"".join(parts)}</div>')

        # ── Helper: render one step card ──────────────────────────────────────
        def _render_step_card(
            detail: dict,
            step_idx: int,
            is_last: bool,
        ) -> None:
            agent = detail["agent"]
            lat = detail["latency_ms"]
            tok = detail["tokens_total"]
            status = detail.get("status", "unknown")
            blamed = detail.get("blamed", False)
            diff = detail.get("diff", {})
            input_state = detail.get("input_state", {})
            output_state = detail.get("output_state", {})

            color = STEP_COLOR.get(agent, GRAY)
            blamed_cls = " blamed" if blamed else ""

            # Status badge
            status_upper = status.upper()
            if status_upper in ("SUCCESS", "PASS"):
                status_color = GREEN
                status_icon = "✓"
            elif status_upper in ("ERROR", "FAILURE", "FAIL"):
                status_color = RED
                status_icon = "✗"
            else:
                status_color = TEXT_MUTED
                status_icon = "·"

            # Token bar (relative to max)
            db_s = db_step_by_agent.get(agent)

            # Blamed badge HTML
            blamed_badge_html = (
                (f'<span style="font-size:10px;font-weight:700;color:{AMBER};">⚠ BLAMED</span>')
                if blamed
                else ""
            )

            body = ui.element("div")
            with body:
                with ui.element("div").classes(f"al-timeline-step{blamed_cls}"):
                    # ── Step header (clickable) ───────────────────────────────
                    hdr = ui.element("div").classes("al-step-header")
                    body_panel = ui.element("div").classes("al-step-body")
                    body_panel.set_visibility(False)

                    with hdr:
                        # Colored left stripe
                        ui.html(
                            f'<div style="width:4px;height:36px;background:{color};'
                            f'border-radius:2px;flex-shrink:0;"></div>'
                        )
                        # Agent name + step number
                        ui.html(f"""
                        <div style="flex:1;">
                          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
                            <span style="font-size:13px;font-weight:600;color:{color};">
                              {agent}
                            </span>
                            <span class="al-mono" style="font-size:10px;color:{TEXT_DIM};">
                              #{step_idx + 1}
                            </span>
                            {blamed_badge_html}
                          </div>
                          <div style="font-size:11px;color:{TEXT_MUTED};margin-top:2px;">
                            {fmt_ms(lat)} &nbsp;·&nbsp; {tok:,} tokens
                          </div>
                        </div>
                        """)
                        # Status badge
                        ui.html(
                            f'<span style="font-size:12px;color:{status_color};">'
                            f"{status_icon} {status_upper}</span>"
                        )
                        # Diff summary (compact, just counts)
                        n_added = len(diff.get("added", []))
                        n_mod = len(diff.get("modified", []))
                        n_drop = len(diff.get("dropped", []))
                        if n_added + n_mod + n_drop > 0:
                            diff_summary = " ".join(
                                [
                                    f'<span style="color:{GREEN};font-size:10px;">+{n_added}</span>'
                                    if n_added
                                    else "",
                                    f'<span style="color:{AMBER};font-size:10px;">~{n_mod}</span>'
                                    if n_mod
                                    else "",
                                    f'<span style="color:{RED};font-size:10px;">-{n_drop}</span>'
                                    if n_drop
                                    else "",
                                ]
                            )
                            ui.html(
                                f'<div style="display:flex;gap:6px;align-items:center;">{diff_summary}</div>'
                            )
                        # Expand indicator
                        ui.html(f'<span style="color:{TEXT_DIM};font-size:14px;">▾</span>')

                    # ── Expand body ───────────────────────────────────────────
                    with body_panel:
                        # Latency bar
                        ui.html(
                            f'<div style="font-size:10px;color:{TEXT_MUTED};margin-bottom:6px;">'
                            f"Latency relative to slowest step</div>"
                        )
                        ui.html(bar_html(lat, max_lat, color, h=6))

                        if db_s:
                            ui.html(f"""
                            <div style="font-size:11px;color:{TEXT_MUTED};margin:6px 0 14px;
                                        display:flex;gap:16px;font-family:monospace;">
                              <span>↑ prompt: {db_s.tokens_prompt:,}</span>
                              <span>↓ completion: {db_s.tokens_completion:,}</span>
                            </div>
                            """)

                        # ── Before/After state viewer ─────────────────────────
                        if input_state or output_state:
                            ui.html(
                                f'<div style="font-size:11px;font-weight:600;color:{TEXT_MUTED};'
                                f'text-transform:uppercase;letter-spacing:1px;margin-bottom:8px;">'
                                f"Workflow State</div>"
                            )
                            with ui.element("div").classes("al-state-grid"):
                                with ui.element("div").classes("al-state-card"):
                                    _render_state_card("Input (before)", input_state, diff, "input")
                                with ui.element("div").classes("al-state-card"):
                                    _render_state_card(
                                        "Output (after)", output_state, diff, "output"
                                    )

                            # Diff badges row
                            ui.html(
                                f'<div style="font-size:11px;font-weight:600;color:{TEXT_MUTED};'
                                f'text-transform:uppercase;letter-spacing:1px;margin:12px 0 4px;">'
                                f"State changes</div>"
                            )
                            _render_diff_row(diff)
                        else:
                            ui.html(
                                f'<div style="color:{TEXT_DIM};font-size:12px;margin-top:8px;">'
                                f"No handoff state captured for this step.</div>"
                            )

                        # ── Raw JSON toggle ───────────────────────────────────
                        raw_panel = ui.element("div").style("display:none;margin-top:14px;")
                        raw_btn = ui.button("Show raw JSON").style(
                            f"font-size:11px;color:{TEXT_MUTED};"
                            f"border:1px solid {BORDER};border-radius:5px;"
                            f"padding:3px 10px;background:transparent;margin-top:14px;"
                        )

                        with raw_panel:
                            raw_data = {
                                "input_state": input_state,
                                "output_state": output_state,
                                "diff": diff,
                            }
                            content = json.dumps(raw_data, indent=2, default=str)[:2000]
                            ui.html(f'<div class="al-json" style="margin-top:8px;">{content}</div>')

                        def _toggle_raw(btn=raw_btn, panel=raw_panel):
                            ui.run_javascript(
                                f"var p=document.getElementById('{panel.id}');"
                                f"p.style.display=p.style.display==='none'?'block':'none';"
                            )

                        raw_btn.on("click", lambda _: _toggle_raw())

                    # Toggle on header click
                    hdr.on(
                        "click",
                        lambda _, bp=body_panel: bp.set_visibility(not bp.visible),
                    )

            # Connector arrow between steps
            if not is_last:
                ui.html(
                    f'<div style="text-align:center;padding:8px 0;color:{TEXT_DIM};font-size:22px;">↓</div>'
                )

        # ── Render all step cards ─────────────────────────────────────────────
        # Prefer timeline detail; fall back to DB steps with empty state
        if timeline:
            for i, detail in enumerate(timeline):
                _render_step_card(detail, i, i == len(timeline) - 1)
        else:
            # Graceful degradation: no trace_json, show DB-only cards
            for i, s in enumerate(steps_db):
                fallback = {
                    "agent": s.agent,
                    "step": s.step,
                    "latency_ms": s.latency_ms,
                    "tokens_total": s.tokens_total,
                    "status": s.status,
                    "input_state": {},
                    "filtered_state": {},
                    "output_state": {},
                    "diff": {"added": [], "modified": [], "dropped": [], "unchanged": []},
                    "blamed": (s.agent == blamed_agent),
                }
                _render_step_card(fallback, i, i == len(steps_db) - 1)

        # ── Run summary card ──────────────────────────────────────────────────
        ui.html('<div class="al-section" style="margin:28px 0 12px;">Run Summary</div>')
        total_lat = sum(s.latency_ms for s in steps_db)
        total_tok = sum(s.tokens_total for s in steps_db)

        info_cards = [
            ("Total Latency", fmt_ms(total_lat), CYAN),
            ("Total Tokens", f"{total_tok:,}", AMBER),
            ("Step Count", str(len(steps_db)), PURPLE),
            ("Est. Cost", f"${total_tok * 0.000005:.4f}", GREEN),
        ]
        if blamed_agent:
            info_cards.append(("Blamed Agent", blamed_agent, RED))

        with ui.element("div").style(
            f"background:{CARD};border:1px solid {BORDER};border-radius:10px;"
            f"padding:16px 20px;display:flex;gap:32px;flex-wrap:wrap;"
        ):
            for label, val, color in info_cards:
                ui.html(f"""
                <div>
                  <div class="al-section" style="margin-bottom:5px;">{label}</div>
                  <div style="font-size:18px;font-weight:700;color:{color};">{val}</div>
                </div>
                """)


# ─────────────────────────────────────────────────────────────────────────────
# Page 3 — Evidence View  /run/{run_id}/evidence
# ─────────────────────────────────────────────────────────────────────────────


@ui.page("/run/{run_id}/evidence")
def evidence_page(run_id: str):
    user = check_page_access()
    if user is None and is_dashboard_auth_enabled():
        return
    inject_css()
    header()
    nav_bar("evidence", run_id)

    with ui.element("div").classes("al-content"):
        ui.html(f"""
        <div style="display:flex;align-items:center;gap:8px;margin-bottom:20px;">
          <a href="/" style="color:{TEXT_MUTED};text-decoration:none;font-size:12px;">Runs</a>
          <span style="color:{TEXT_DIM};">›</span>
          <a href="/run/{run_id}" style="color:{TEXT_MUTED};text-decoration:none;font-size:12px;">{run_id[:16]}…</a>
          <span style="color:{TEXT_DIM};">›</span>
          <span style="font-size:12px;color:{TEXT};">Evidence</span>
        </div>
        """)

        content_area = ui.element("div")
        spinner_area = ui.element("div")

        async def load():
            with spinner_area:
                with ui.element("div").style(
                    f"display:flex;align-items:center;gap:10px;color:{TEXT_MUTED};padding:16px 0;"
                ):
                    ui.spinner(size="sm").style(f"color:{PURPLE};")
                    ui.label("Loading evidence (Days 9–12 pipeline)…")

            result = await run.io_bound(state.run_full_analysis, run_id)
            spinner_area.clear()

            with content_area:
                if result.error or not result.bundle:
                    ui.html(f'<div style="color:{RED};">{result.error or "Analysis failed"}</div>')
                    return

                bundle = result.bundle
                loss = result.loss_result

                # ── Section: Rule Matches ─────────────────────────────────────
                ui.html(
                    f'<div class="al-section" style="margin-bottom:12px;">Rule Matches ({len(bundle.rule_matches)})</div>'
                )
                if bundle.rule_matches:
                    with ui.element("div").style(
                        f"background:{CARD};border:1px solid {BORDER};border-radius:10px;overflow:hidden;margin-bottom:20px;"
                    ):
                        for rm in bundle.rule_matches:
                            sev_col = {"HIGH": RED, "MEDIUM": AMBER, "LOW": CYAN}.get(
                                rm.severity.value.upper(), GRAY
                            )
                            p_badge = priority_badge("P2")
                            r_badge = rule_badge(rm.rule_id)
                            ag_color = STEP_COLOR.get(rm.agent or "", GRAY)
                            ui.html(f"""
                            <div style="padding:14px 20px;border-bottom:1px solid {BORDER};">
                              <div style="display:flex;align-items:center;gap:10px;margin-bottom:8px;flex-wrap:wrap;">
                                {r_badge}
                                {p_badge}
                                {badge(rm.severity.value, sev_col)}
                                <span style="font-size:12px;color:{ag_color};margin-left:4px;">
                                  agent: {rm.agent or "unknown"}
                                </span>
                                <span style="margin-left:auto;font-size:11px;color:{TEXT_DIM};">
                                  {rm.category.value}
                                </span>
                              </div>
                              <div style="font-size:13px;color:{TEXT_MUTED};line-height:1.5;">
                                {rm.description[:220]}
                              </div>
                            </div>
                            """)
                else:
                    ui.html(
                        f'<div style="color:{TEXT_MUTED};padding:12px 0;">No rule matches.</div>'
                    )

                # ── Section: Extracted Evidence ────────────────────────────────
                ui.html(
                    f'<div class="al-section" style="margin-bottom:12px;margin-top:4px;">Extracted Facts ({len(result.extracted)} agents)</div>'
                )
                with ui.element("div").style(
                    f"background:{CARD};border:1px solid {BORDER};border-radius:10px;overflow:hidden;margin-bottom:20px;"
                ):
                    for _ag, _ev in result.extracted.items():
                        _ag_col = STEP_COLOR.get(_ag, GRAY)
                        with ui.element("div").style(
                            f"padding:14px 20px;border-bottom:1px solid {BORDER};"
                            "display:flex;align-items:center;gap:16px;flex-wrap:wrap;"
                        ):
                            ui.html(f"""
                            <div style="min-width:100px;">
                              <span style="font-size:12px;font-weight:600;color:{_ag_col};text-transform:capitalize;">{_ag}</span>
                            </div>
                            <div style="display:flex;gap:24px;flex:1;">
                              <div>
                                <div class="al-section" style="margin-bottom:4px;">Sources</div>
                                <span style="font-size:18px;font-weight:700;color:{TEXT};">{_ev.source_count}</span>
                              </div>
                              <div>
                                <div class="al-section" style="margin-bottom:4px;">Entities</div>
                                <span style="font-size:18px;font-weight:700;color:{TEXT};">{_ev.entity_count}</span>
                              </div>
                              <div>
                                <div class="al-section" style="margin-bottom:4px;">Tool Calls</div>
                                <span style="font-size:18px;font-weight:700;color:{TEXT};">{len(_ev.tool_calls)}</span>
                              </div>
                            </div>
                            """)

                            def _mk_btn(ag=_ag, ev=_ev, bndl=result.bundle):
                                async def _click():
                                    ag_col = STEP_COLOR.get(ag, GRAY)
                                    dlg = ui.dialog()
                                    with (
                                        dlg,
                                        ui.card().style(
                                            f"background:{CARD};border:1px solid {BORDER};"
                                            "min-width:520px;max-width:680px;padding:24px;"
                                        ),
                                    ):
                                        ui.html(f"""
                                        <div style="display:flex;align-items:center;gap:8px;margin-bottom:16px;">
                                          <span style="color:{ag_col};font-size:14px;">●</span>
                                          <span style="font-size:13px;font-weight:600;color:{TEXT};text-transform:capitalize;">{ag}</span>
                                          <span class="al-section" style="margin-left:8px;">Evidence Explanation</span>
                                        </div>
                                        <div style="display:flex;gap:16px;margin-bottom:16px;">
                                          <div class="al-stat" style="flex:1;">
                                            <div class="al-stat-label">Sources</div>
                                            <div class="al-stat-value" style="color:{CYAN};">{ev.source_count}</div>
                                          </div>
                                          <div class="al-stat" style="flex:1;">
                                            <div class="al-stat-label">Entities</div>
                                            <div class="al-stat-value" style="color:{PURPLE};">{ev.entity_count}</div>
                                          </div>
                                          <div class="al-stat" style="flex:1;">
                                            <div class="al-stat-label">Tool Calls</div>
                                            <div class="al-stat-value">{len(ev.tool_calls)}</div>
                                          </div>
                                        </div>
                                        """)
                                        status_lbl = ui.html(
                                            f'<div style="color:{TEXT_MUTED};padding:8px 0;">'
                                            f'<span style="color:{PURPLE};">⟳</span>  Generating explanation…</div>'
                                        )
                                        with ui.row().style(
                                            "justify-content:flex-end;margin-top:12px;"
                                        ):
                                            ui.button("Close", on_click=dlg.close).props(
                                                "flat"
                                            ).style(f"color:{TEXT_MUTED};")
                                    dlg.open()
                                    text = await run.io_bound(
                                        state.explain_agent_evidence, ag, ev, bndl
                                    )
                                    status_lbl.set_content(f"""
                                    <div style="background:{BG_SIDEBAR};border-left:3px solid {STEP_COLOR.get(ag, GRAY)};
                                                border-radius:6px;padding:14px 16px;">
                                      <div class="al-section" style="color:{STEP_COLOR.get(ag, GRAY)};margin-bottom:8px;">LLM Explanation</div>
                                      <div style="font-size:14px;line-height:1.75;color:{TEXT};">{text}</div>
                                    </div>
                                    """)

                                ui.button("Explain this →", on_click=_click).props(
                                    "flat dense"
                                ).style(
                                    f"color:{TEXT_MUTED};font-size:11px;border:1px solid {BORDER};"
                                    "border-radius:6px;padding:4px 12px;white-space:nowrap;"
                                )

                            _mk_btn()
                # ── Section: Information Loss Detail ──────────────────────────
                if loss:
                    ui.html(
                        '<div class="al-section" style="margin-bottom:12px;">Information Loss Delta (Researcher → Writer)</div>'
                    )
                    v_col = VERDICT_COLOR.get(loss.verdict, GRAY)
                    with ui.element("div").style(
                        f"background:{CARD};border:1px solid {BORDER};border-radius:10px;padding:16px 20px;margin-bottom:20px;"
                    ):
                        ui.html(f"""
                        <div style="display:flex;align-items:center;gap:12px;margin-bottom:16px;">
                          {verdict_badge(loss.verdict, False)}
                          <span style="font-size:13px;color:{TEXT_MUTED};">
                            confidence <strong style="color:{v_col};">{loss.confidence:.0%}</strong>
                          </span>
                          {rule_badge("information_loss_v1")}
                        </div>
                        """)
                        for diff in [loss.source_diff, loss.entity_diff]:
                            arrow_col = (
                                RED
                                if diff.signal == "DROPPED"
                                else AMBER
                                if diff.signal == "ADDED"
                                else GREEN
                            )
                            arrow = (
                                "↓"
                                if diff.signal == "DROPPED"
                                else "↑"
                                if diff.signal == "ADDED"
                                else "→"
                            )
                            ui.html(f"""
                            <div style="display:flex;justify-content:space-between;align-items:center;
                                        padding:10px 0;border-bottom:1px solid {BORDER};font-size:13px;">
                              <span style="color:{TEXT_MUTED};min-width:120px;">{diff.field_name}</span>
                              <span style="font-family:monospace;">
                                {diff.researcher_value}
                                <span style="color:{arrow_col};font-weight:700;padding:0 8px;">{arrow}</span>
                                {diff.writer_value}
                              </span>
                              <span style="font-size:11px;color:{arrow_col};">
                                {diff.signal} · severity={diff.severity}
                              </span>
                            </div>
                            """)

        ui.timer(0.1, load, once=True)


# ─────────────────────────────────────────────────────────────────────────────
# Page 4 — Diff Viewer  /diff
# ─────────────────────────────────────────────────────────────────────────────


@ui.page("/diff")
def diff_page():
    user = check_page_access()
    if user is None and is_dashboard_auth_enabled():
        return
    inject_css()
    header()
    nav_bar("diff")

    with ui.element("div").classes("al-content"):
        ui.html(
            f'<div class="al-section" style="margin-bottom:16px;">Diff Viewer'
            f'<span style="font-size:11px;color:{TEXT_MUTED};font-weight:400;margin-left:10px;">'
            f"Graph-aligned · Semantic similarity (all-MiniLM-L6-v2)</span></div>"
        )

        effective_tenant = (
            None if (user and user.can_view_all_tenants) else (user.tenant_id if user else None)
        )
        runs = state.list_runs(limit=50, tenant_id=effective_tenant)
        run_ids = [r.run_id for r in runs]
        if len(run_ids) < 2:
            ui.html(
                f'<div style="color:{TEXT_MUTED};">Need at least 2 runs. Run the pipeline a few more times.</div>'
            )
            return

        # ── Run selectors ──────────────────────────────────────────────────
        with ui.element("div").style("display:flex;gap:16px;flex-wrap:wrap;align-items:flex-end;"):
            sel_a = ui.select(run_ids, label="Run A (baseline)", value=run_ids[0]).style(
                f"background:{CARD};color:{TEXT};min-width:240px;"
            )
            sel_b = ui.select(
                run_ids,
                label="Run B (comparison)",
                value=run_ids[1] if len(run_ids) > 1 else run_ids[0],
            ).style(f"background:{CARD};color:{TEXT};min-width:240px;")
            ui.button("Compute Diff", on_click=lambda: compute()).style(
                f"background:{PURPLE};color:#fff;border-radius:7px;"
                f"padding:9px 22px;font-weight:600;align-self:flex-end;"
            )

        result_area = ui.element("div").style("margin-top:24px;")

        async def compute():
            result_area.clear()
            with result_area:
                with ui.element("div").style(
                    f"display:flex;gap:10px;align-items:center;color:{TEXT_MUTED};"
                ):
                    ui.spinner(size="sm").style(f"color:{PURPLE};")
                    ui.label("Aligning runs and computing similarity…")

            if sel_a.value == sel_b.value:
                result_area.clear()
                with result_area:
                    ui.html(
                        f'<div style="color:{AMBER};font-size:13px;">'
                        f"Run A and Run B are the same run — pick two different runs to compare.</div>"
                    )
                return

            diff = await run.io_bound(state.compute_diff, sel_a.value, sel_b.value)
            result_area.clear()

            if diff.first_divergence == "(trace not found)":
                with result_area:
                    ui.html(
                        f'<div style="color:{RED};font-size:13px;">'
                        f"Could not load the trace for one of the runs "
                        f"(<span class='al-mono'>{sel_a.value[:14]}…</span> / "
                        f"<span class='al-mono'>{sel_b.value[:14]}…</span>). "
                        f"Its trace_json may be missing.</div>"
                    )
                return

            with result_area:
                # ── Summary stat cards ─────────────────────────────────────
                sim_pct = diff.overall_similarity * 100
                sim_col = GREEN if sim_pct > 80 else AMBER if sim_pct > 50 else RED

                first_div = diff.first_divergence
                first_div_col = RED if first_div not in ("(none)", "(trace not found)") else GREEN

                ui.html(f"""
                <div style="display:flex;gap:14px;margin-bottom:22px;flex-wrap:wrap;">
                  <div class="al-stat">
                    <div class="al-stat-label">Overall Similarity</div>
                    <div class="al-stat-value" style="color:{sim_col};">{sim_pct:.1f}%</div>
                  </div>
                  <div class="al-stat">
                    <div class="al-stat-label">First Divergence</div>
                    <div class="al-stat-value" style="color:{first_div_col};font-size:18px;">{first_div}</div>
                  </div>
                  <div class="al-stat">
                    <div class="al-stat-label">Matched Steps</div>
                    <div class="al-stat-value" style="color:{GREEN};">{diff.matched_count}</div>
                  </div>
                  <div class="al-stat">
                    <div class="al-stat-label">Missing in A</div>
                    <div class="al-stat-value" style="color:{AMBER if diff.missing_in_a_count else TEXT_MUTED};">
                      {diff.missing_in_a_count}
                    </div>
                  </div>
                  <div class="al-stat">
                    <div class="al-stat-label">Missing in B</div>
                    <div class="al-stat-value" style="color:{AMBER if diff.missing_in_b_count else TEXT_MUTED};">
                      {diff.missing_in_b_count}
                    </div>
                  </div>
                </div>
                """)

                if (
                    diff.steps
                    and not diff.missing_in_a_count
                    and not diff.missing_in_b_count
                    and not any(s.get("diverged") for s in diff.steps)
                ):
                    ui.html(
                        f'<div style="color:{GREEN};font-size:13px;margin-bottom:14px;">'
                        f"✓ Runs are semantically identical — no divergence detected.</div>"
                    )

                if not diff.steps:
                    ui.html(f'<div style="color:{TEXT_MUTED};">No steps to compare.</div>')
                    return

                # ── Per-agent comparison table ─────────────────────────────
                DCOLS = "130px 1fr 1fr 90px 80px 80px 100px"
                with ui.element("div").style(
                    f"background:{CARD};border:1px solid {BORDER};border-radius:10px;overflow:hidden;"
                ):
                    ui.html(f"""
                    <div style="display:grid;grid-template-columns:{DCOLS};
                                padding:9px 20px;border-bottom:1px solid {BORDER};
                                font-size:10px;font-weight:600;letter-spacing:1px;
                                text-transform:uppercase;color:{TEXT_MUTED};">
                      <span>Agent</span>
                      <span>Run A (lat / tok)</span>
                      <span>Run B (lat / tok)</span>
                      <span>Lat Δ</span>
                      <span>Tok Δ</span>
                      <span>Method</span>
                      <span>Similarity</span>
                    </div>
                    """)
                    for row in diff.steps:
                        ag = row["agent"]
                        col = STEP_COLOR.get(ag, GRAY)
                        sc = row["sim"] * 100
                        status = row.get("match_status", "MATCHED")

                        # Row background: divergence highlight, missing step hint
                        is_div = ag == diff.first_divergence
                        if status == "MISSING_IN_B":
                            row_style = f"background:{AMBER}18;"
                            status_badge = f'<span style="font-size:10px;background:{AMBER}33;color:{AMBER};padding:1px 5px;border-radius:4px;margin-left:4px;">−B</span>'
                        elif status == "MISSING_IN_A":
                            row_style = f"background:{CYAN}15;"
                            status_badge = f'<span style="font-size:10px;background:{CYAN}33;color:{CYAN};padding:1px 5px;border-radius:4px;margin-left:4px;">−A</span>'
                        elif is_div:
                            row_style = f"background:{RED}18;"
                            status_badge = f'<span style="font-size:10px;background:{RED}33;color:{RED};padding:1px 5px;border-radius:4px;margin-left:4px;">↑ div</span>'
                        else:
                            row_style = ""
                            status_badge = ""

                        # Similarity color + bar
                        if status != "MATCHED":
                            s_col = TEXT_MUTED
                            sim_bar = f'<span style="color:{TEXT_MUTED};font-size:12px;">—</span>'
                        else:
                            s_col = GREEN if sc > 80 else AMBER if sc > 50 else RED
                            bar_w = max(4, int(sc))
                            sim_bar = (
                                f'<div style="display:flex;align-items:center;gap:6px;">'
                                f'<div style="width:{bar_w}px;height:6px;border-radius:3px;background:{s_col};"></div>'
                                f'<span style="font-size:13px;font-weight:600;color:{s_col};">{sc:.0f}%</span>'
                                f"</div>"
                            )

                        # Delta display helpers
                        lat_delta = row.get("lat_delta", 0)
                        tok_delta = row.get("tok_delta", 0)
                        lat_d_col = (
                            RED
                            if lat_delta > 500
                            else AMBER
                            if lat_delta > 0
                            else GREEN
                            if lat_delta < 0
                            else TEXT_MUTED
                        )
                        tok_d_col = (
                            RED
                            if tok_delta > 200
                            else AMBER
                            if tok_delta > 0
                            else GREEN
                            if tok_delta < 0
                            else TEXT_MUTED
                        )
                        lat_d_str = (
                            f"+{fmt_ms(lat_delta)}"
                            if lat_delta > 0
                            else (f"{fmt_ms(lat_delta)}" if lat_delta < 0 else "—")
                        )
                        tok_d_str = (
                            f"+{int(tok_delta):,}"
                            if tok_delta > 0
                            else (f"{int(tok_delta):,}" if tok_delta < 0 else "—")
                        )

                        method = row.get("method", "—")

                        # Missing side → dash; deltas against nothing are meaningless
                        cell_a = (
                            "—"
                            if status == "MISSING_IN_A"
                            else f"{fmt_ms(row['lat_a'])} / {int(row['tok_a']):,}"
                        )
                        cell_b = (
                            "—"
                            if status == "MISSING_IN_B"
                            else f"{fmt_ms(row['lat_b'])} / {int(row['tok_b']):,}"
                        )
                        if status != "MATCHED":
                            lat_d_str = tok_d_str = "—"
                            lat_d_col = tok_d_col = TEXT_MUTED

                        ui.html(f"""
                        <div style="display:grid;grid-template-columns:{DCOLS};
                                    padding:12px 20px;border-bottom:1px solid {BORDER};{row_style}">
                          <span style="font-size:12px;font-weight:600;color:{col};">
                            {ag}{status_badge}
                          </span>
                          <span style="font-size:12px;color:{TEXT_MUTED};">
                            {cell_a}
                          </span>
                          <span style="font-size:12px;color:{TEXT_MUTED};">
                            {cell_b}
                          </span>
                          <span style="font-size:12px;color:{lat_d_col};">{lat_d_str}</span>
                          <span style="font-size:12px;color:{tok_d_col};">{tok_d_str}</span>
                          <span style="font-size:11px;color:{TEXT_MUTED};">{method}</span>
                          {sim_bar}
                        </div>
                        """)

                # ── Legend ─────────────────────────────────────────────────
                ui.html(f"""
                <div style="margin-top:12px;display:flex;gap:18px;flex-wrap:wrap;font-size:11px;color:{TEXT_MUTED};">
                  <span><span style="color:{GREEN};">■</span> &gt;80% similar</span>
                  <span><span style="color:{AMBER};">■</span> 50–80% (drift)</span>
                  <span><span style="color:{RED};">■</span> &lt;50% (diverged)</span>
                  <span><span style="background:{AMBER}18;padding:0 4px;border-radius:3px;">−B</span> missing in Run B</span>
                  <span><span style="background:{CYAN}15;padding:0 4px;border-radius:3px;">−A</span> missing in Run A</span>
                  <span><span style="background:{RED}18;padding:0 4px;border-radius:3px;">↑ div</span> first divergence</span>
                </div>
                """)


# ─────────────────────────────────────────────────────────────────────────────
# Page 4b — Rule Explorer  /rules   (Day 32)
# ─────────────────────────────────────────────────────────────────────────────


def _fmt_ts(iso: str | None) -> str:
    """ISO timestamp -> 'YYYY-MM-DD HH:MM' (or a dash)."""
    if not iso:
        return "—"
    return iso[:16].replace("T", " ")


@ui.page("/rules")
def rules_page():
    user = check_page_access()
    if user is None and is_dashboard_auth_enabled():
        return
    inject_css()
    header()
    nav_bar("rules")

    from analyzers.rule_catalog import CATEGORIES

    with ui.element("div").classes("al-content"):
        ui.html(
            f'<div class="al-section" style="margin-bottom:6px;">Rule Explorer'
            f'<span style="font-size:11px;color:{TEXT_MUTED};font-weight:400;margin-left:10px;">'
            f"Deterministic rules · fire counts from stored analyses · no LLM</span></div>"
        )

        category_sel = ui.select(["all", *CATEGORIES], value="all", label="Category").style(
            f"background:{CARD};color:{TEXT};min-width:200px;margin-bottom:16px;"
        )

        RCOLS = "210px 1fr 110px 80px 90px 150px 150px"

        @ui.refreshable
        def rules_table() -> None:
            rows = state.get_rule_stats(category=category_sel.value)
            total_fired = sum(r["times_fired"] for r in rows)
            active = sum(1 for r in rows if r["times_fired"] > 0)

            ui.html(
                f'<div style="font-size:12px;color:{TEXT_MUTED};margin-bottom:10px;">'
                f"{len(rows)} rules · {active} have fired · {total_fired} total matches</div>"
            )
            if total_fired == 0:
                ui.html(
                    f'<div style="color:{AMBER};font-size:12px;margin-bottom:12px;">'
                    f"No rule matches stored yet — analyze runs from the Runs page to populate counts. "
                    f"(Runs analyzed before Day 32 have no stored matches until re-analyzed.)</div>"
                )

            with ui.element("div").style(
                f"background:{CARD};border:1px solid {BORDER};border-radius:10px;overflow:hidden;"
            ):
                ui.html(f"""
                <div style="display:grid;grid-template-columns:{RCOLS};padding:9px 20px;
                            border-bottom:1px solid {BORDER};font-size:10px;font-weight:600;
                            letter-spacing:1px;text-transform:uppercase;color:{TEXT_MUTED};">
                  <span>Rule ID</span><span>Name</span><span>Category</span><span>Version</span>
                  <span>Fired</span><span>Last Triggered</span><span>Example Run</span>
                </div>
                """)
                for r in rows:
                    fired = r["times_fired"]
                    fired_col = RED if fired >= 5 else AMBER if fired > 0 else TEXT_DIM
                    if r["example_run"]:
                        rid = r["example_run"]
                        example = (
                            f'<a href="/run/{rid}/evidence" class="al-mono" '
                            f'style="color:{CYAN};text-decoration:none;font-size:11px;">'
                            f"{rid[:14]}…</a>"
                        )
                    else:
                        example = f'<span style="color:{TEXT_DIM};">—</span>'
                    ui.html(f"""
                    <div style="display:grid;grid-template-columns:{RCOLS};padding:12px 20px;
                                border-bottom:1px solid {BORDER};align-items:center;"
                         title="{r["description"]}">
                      <span class="al-mono" style="font-size:11px;color:{TEXT};">{r["rule_id"]}</span>
                      <span style="font-size:12px;color:{TEXT};">{r["name"]}</span>
                      <span>{cause_badge(r["category"])}</span>
                      <span class="al-mono" style="font-size:11px;color:{TEXT_MUTED};">{r["version"]}</span>
                      <span style="font-size:13px;font-weight:700;color:{fired_col};">{fired}</span>
                      <span style="font-size:11px;color:{TEXT_MUTED};">{_fmt_ts(r["last_triggered"])}</span>
                      {example}
                    </div>
                    """)

        rules_table()
        category_sel.on_value_change(lambda _: rules_table.refresh())


# ─────────────────────────────────────────────────────────────────────────────
# Page 5 — Metrics  /metrics
# ─────────────────────────────────────────────────────────────────────────────


@ui.page("/metrics")
def metrics_page():
    user = check_page_access()
    if user is None and is_dashboard_auth_enabled():
        return
    inject_css()
    header()
    nav_bar("metrics")

    with ui.element("div").classes("al-content"):
        ui.html(
            '<div class="al-section" style="margin-bottom:16px;">Aggregate Metrics — no LLM, pure DB reads</div>'
        )

        data = state.get_metrics_data()
        failure_timeline = state.get_failure_timeline(days=14)
        cause_breakdown = state.get_cause_breakdown()

        if not data:
            ui.html(
                f'<div style="color:{TEXT_MUTED};">No metrics yet — run some analyses first.</div>'
            )
            return

        agents = list(data.keys())

        # ── Stat cards ────────────────────────────────────────────────────────
        with ui.element("div").style("display:flex;gap:12px;margin-bottom:24px;flex-wrap:wrap;"):
            for ag in agents:
                d = data[ag]
                col = STEP_COLOR.get(ag, GRAY)
                ui.html(f"""
                <div class="al-stat">
                  <div class="al-stat-label" style="color:{col};">{ag}</div>
                  <div class="al-stat-value" style="color:{col};">{fmt_ms(d["avg_latency_ms"])}</div>
                  <div class="al-stat-sub">avg latency · {d["run_count"]} runs</div>
                </div>
                """)

        # ── Latency bar chart ─────────────────────────────────────────────────
        ui.html('<div class="al-section" style="margin-bottom:12px;">Avg Latency per Agent</div>')
        ui.echart(
            {
                "backgroundColor": "transparent",
                "tooltip": {
                    "trigger": "axis",
                    "backgroundColor": CARD,
                    "borderColor": BORDER,
                    "textStyle": {"color": TEXT},
                },
                "xAxis": {
                    "type": "category",
                    "data": agents,
                    "axisLabel": {"color": TEXT_MUTED},
                    "axisLine": {"lineStyle": {"color": BORDER}},
                },
                "yAxis": {
                    "type": "value",
                    "name": "ms",
                    "nameTextStyle": {"color": TEXT_MUTED},
                    "axisLabel": {"color": TEXT_MUTED},
                    "splitLine": {"lineStyle": {"color": BORDER}},
                },
                "series": [
                    {
                        "type": "bar",
                        "data": [
                            {
                                "value": round(data[ag]["avg_latency_ms"]),
                                "itemStyle": {"color": STEP_COLOR.get(ag, GRAY)},
                            }
                            for ag in agents
                        ],
                        "barMaxWidth": 60,
                        "label": {
                            "show": True,
                            "position": "top",
                            "color": TEXT_MUTED,
                            "fontSize": 11,
                            "formatter": "{c}ms",
                        },
                    }
                ],
            }
        ).style(
            f"height:260px;background:{CARD};border:1px solid {BORDER};border-radius:10px;padding:12px;margin-bottom:16px;"
        )

        # ── Token usage chart ─────────────────────────────────────────────────
        ui.html('<div class="al-section" style="margin-bottom:12px;">Total Tokens per Agent</div>')
        ui.echart(
            {
                "backgroundColor": "transparent",
                "tooltip": {
                    "trigger": "axis",
                    "backgroundColor": CARD,
                    "borderColor": BORDER,
                    "textStyle": {"color": TEXT},
                },
                "xAxis": {
                    "type": "category",
                    "data": agents,
                    "axisLabel": {"color": TEXT_MUTED},
                    "axisLine": {"lineStyle": {"color": BORDER}},
                },
                "yAxis": {
                    "type": "value",
                    "name": "tokens",
                    "nameTextStyle": {"color": TEXT_MUTED},
                    "axisLabel": {"color": TEXT_MUTED},
                    "splitLine": {"lineStyle": {"color": BORDER}},
                },
                "series": [
                    {
                        "type": "bar",
                        "data": [
                            {
                                "value": data[ag]["total_tokens"],
                                "itemStyle": {"color": PURPLE + "cc"},
                            }
                            for ag in agents
                        ],
                        "barMaxWidth": 60,
                        "label": {
                            "show": True,
                            "position": "top",
                            "color": TEXT_MUTED,
                            "fontSize": 11,
                            "formatter": "{c}",
                        },
                    }
                ],
            }
        ).style(
            f"height:260px;background:{CARD};border:1px solid {BORDER};border-radius:10px;padding:12px;margin-bottom:24px;"
        )

        # ── Failure rate timeline (Day 31) ────────────────────────────────────
        ui.html(
            '<div class="al-section" style="margin-bottom:12px;">P1/P2 Failures — last 14 days</div>'
        )
        if failure_timeline:
            dates = [d["date"] for d in failure_timeline]
            p1_vals = [d["p1"] for d in failure_timeline]
            p2_vals = [d["p2"] for d in failure_timeline]
            ui.echart(
                {
                    "backgroundColor": "transparent",
                    "tooltip": {
                        "trigger": "axis",
                        "backgroundColor": CARD,
                        "borderColor": BORDER,
                        "textStyle": {"color": TEXT},
                    },
                    "legend": {
                        "data": ["P1", "P2"],
                        "textStyle": {"color": TEXT_MUTED},
                        "right": 10,
                    },
                    "xAxis": {
                        "type": "category",
                        "data": dates,
                        "axisLabel": {"color": TEXT_MUTED, "fontSize": 10},
                        "axisLine": {"lineStyle": {"color": BORDER}},
                    },
                    "yAxis": {
                        "type": "value",
                        "minInterval": 1,
                        "axisLabel": {"color": TEXT_MUTED},
                        "splitLine": {"lineStyle": {"color": BORDER}},
                    },
                    "series": [
                        {
                            "name": "P1",
                            "type": "bar",
                            "stack": "failures",
                            "data": p1_vals,
                            "itemStyle": {"color": RED},
                        },
                        {
                            "name": "P2",
                            "type": "bar",
                            "stack": "failures",
                            "data": p2_vals,
                            "itemStyle": {"color": AMBER},
                        },
                    ],
                }
            ).style(
                f"height:220px;background:{CARD};border:1px solid {BORDER};border-radius:10px;padding:12px;margin-bottom:24px;"
            )
        else:
            ui.html(
                f'<div style="color:{TEXT_MUTED};font-size:13px;margin-bottom:24px;">'
                f"No cached analyses yet — run analyses to populate this chart.</div>"
            )

        # ── Cause breakdown + Alert status (two columns) ──────────────────────
        with ui.element("div").style(
            "display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:24px;"
        ):
            # Left: Top failure causes
            with ui.element("div").style(
                f"background:{CARD};border:1px solid {BORDER};border-radius:10px;padding:16px;"
            ):
                ui.html(
                    '<div class="al-section" style="margin-bottom:12px;">Top Failure Causes</div>'
                )
                if cause_breakdown:
                    max_count = cause_breakdown[0]["count"] if cause_breakdown else 1
                    for item in cause_breakdown[:6]:
                        col = CAUSE_COLOR.get(item["cause"], GRAY)
                        pct = (item["count"] / max_count * 100) if max_count else 0
                        ui.html(f"""
                        <div style="margin-bottom:10px;">
                          <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
                            <span style="font-size:12px;color:{col};">{item["cause"]}</span>
                            <span style="font-size:11px;color:{TEXT_MUTED};">{item["count"]}</span>
                          </div>
                          <div style="background:{BG};border-radius:3px;height:5px;">
                            <div style="width:{pct:.1f}%;background:{col};height:5px;border-radius:3px;"></div>
                          </div>
                        </div>
                        """)
                else:
                    ui.html(f'<div style="color:{TEXT_MUTED};font-size:12px;">No data yet</div>')

            # Right: Alert status card
            with ui.element("div").style(
                f"background:{CARD};border:1px solid {BORDER};border-radius:10px;padding:16px;"
            ):
                ui.html('<div class="al-section" style="margin-bottom:12px;">Alerting Status</div>')
                try:
                    from config.config_loader import get

                    enabled = bool(get("alerting.enabled", False))
                    on_verdict = list(get("alerting.on_verdict", ["P1", "P2"]))
                    channel = str(get("alerting.channel", "log"))
                    cooldown = int(get("alerting.cooldown_minutes", 60))

                    status_col = GREEN if enabled else GRAY
                    status_txt = "ENABLED" if enabled else "DISABLED"

                    ui.html(f"""
                    <div style="margin-bottom:10px;">
                      <span style="font-size:12px;font-weight:700;color:{status_col};">{status_txt}</span>
                    </div>
                    <div style="font-size:12px;color:{TEXT_MUTED};line-height:2;">
                      <div>Triggers on: <span style="color:{RED};">{", ".join(on_verdict)}</span></div>
                      <div>Channel: <span style="color:{CYAN};">{channel}</span></div>
                      <div>Cooldown: <span style="color:{TEXT};">{cooldown}min</span></div>
                    </div>
                    """)
                except Exception as e:
                    ui.html(
                        f'<div style="color:{TEXT_MUTED};font-size:12px;">Config unavailable: {e}</div>'
                    )


# ─────────────────────────────────────────────────────────────────────────────
# Page 6 — Explanation  /run/{run_id}/explain
# ─────────────────────────────────────────────────────────────────────────────


@ui.page("/run/{run_id}/explain")
def explain_page(run_id: str):
    user = check_page_access()
    if user is None and is_dashboard_auth_enabled():
        return
    inject_css()
    header()
    nav_bar("explain", run_id)

    with ui.element("div").classes("al-content"):
        ui.html(f"""
        <div style="display:flex;align-items:center;gap:8px;margin-bottom:20px;">
          <a href="/" style="color:{TEXT_MUTED};text-decoration:none;font-size:12px;">Runs</a>
          <span style="color:{TEXT_DIM};">›</span>
          <a href="/run/{run_id}" style="color:{TEXT_MUTED};text-decoration:none;font-size:12px;">{run_id[:16]}…</a>
          <span style="color:{TEXT_DIM};">›</span>
          <span style="font-size:12px;color:{TEXT};">Explanation</span>
        </div>
        """)

        # Pipeline analysis flow banner — descriptive steps, no day labels
        steps = [
            ("Evidence", "Extract sources & entities from each agent's output", CYAN),
            ("Info Loss", "Compare researcher → writer handoff for dropped facts", AMBER),
            ("Arbiter", "Score evidence, assign priority (P2/P5), root cause", PURPLE),
            ("Explain", "LLM generates actionable root-cause explanation", GREEN),
        ]
        with ui.element("div").style(
            "display:flex;align-items:center;gap:0;margin-bottom:24px;flex-wrap:wrap;"
        ):
            for i, (lbl, desc, col) in enumerate(steps):
                ui.html(f"""
                <div style="background:{col}18;border:1px solid {col}44;border-radius:8px;
                            padding:10px 16px;text-align:center;min-width:120px;max-width:180px;"
                     title="{desc}">
                  <div style="font-size:12px;font-weight:700;color:{col};">{lbl}</div>
                  <div style="font-size:10px;color:{TEXT_MUTED};margin-top:4px;line-height:1.4;">{desc}</div>
                </div>
                """)
                if i < len(steps) - 1:
                    ui.html(
                        f'<span style="color:{TEXT_DIM};font-size:16px;padding:0 6px;flex-shrink:0;">→</span>'
                    )

        content = ui.element("div")
        spinner = ui.element("div")

        async def load():
            with spinner:
                with ui.element("div").style(
                    f"background:{CARD};border:1px solid {BORDER};border-radius:10px;"
                    f"padding:48px;display:flex;flex-direction:column;align-items:center;gap:12px;"
                ):
                    ui.spinner(size="lg").style(f"color:{PURPLE};")
                    ui.html(
                        f'<div style="color:{TEXT_MUTED};font-size:14px;">Running full analysis pipeline…</div>'
                    )
                    ui.html(
                        f'<div style="color:{TEXT_DIM};font-size:12px;">Days 9 → 12 (LLM evidence extraction)</div>'
                    )

            analysis = await run.io_bound(state.run_full_analysis, run_id)
            spinner.clear()

            if analysis.error or not analysis.bundle:
                with content:
                    ui.html(f'<div style="color:{RED};">Error: {analysis.error}</div>')
                return

            bundle = await run.io_bound(state.run_explanation, analysis.bundle)

            with content:
                _render_explanation(bundle, analysis)

        ui.timer(0.1, load, once=True)


def _render_explanation(bundle, analysis):
    # p_col / c_col reserved for future per-cause color coding
    _ = (
        PRIORITY_COLOR.get(bundle.priority_level.value, GRAY),
        CAUSE_COLOR.get(bundle.primary_cause.value, GRAY),
    )
    verdict = analysis.loss_result.verdict if analysis.loss_result else "UNKNOWN"
    conf = f"{analysis.loss_result.confidence:.0%}" if analysis.loss_result else "—"

    is_grounded = bundle.grounded
    hedge_note = (
        "heuristic — hedged language" if not is_grounded else "grounded — confident language"
    )

    # Copy verdict markdown
    # Build markdown string as a proper Python variable (not embedded in onclick HTML)
    md_verdict = (
        f"## AgentLens Verdict\n"
        f"**Run:** `{bundle.run_id}`\n"
        f"**Verdict:** {verdict} ({bundle.priority_level.value})\n"
        f"**Cause:** {bundle.primary_cause.value}\n"
        f"**Agent:** {bundle.primary_agent or 'N/A'}\n"
        f"**Confidence:** {conf}\n"
        f"**Grounded:** {'Yes' if is_grounded else 'No'}\n\n"
        f"### Root Cause\n{bundle.summary or ''}\n\n"
        f"### Suggested Fix\n{bundle.suggested_fix or ''}"
    )

    # ── Verdict row ───────────────────────────────────────────────────────────
    with ui.element("div").style(
        f"background:{CARD};border:1px solid {BORDER};border-radius:10px;"
        f"padding:16px 20px;margin-bottom:16px;display:flex;gap:20px;flex-wrap:wrap;align-items:flex-start;"
    ):
        for label, content_html in [
            ("Priority", priority_badge(bundle.priority_level.value)),
            ("Cause", cause_badge(bundle.primary_cause.value)),
            (
                "Agent",
                f'<span style="color:{STEP_COLOR.get(bundle.primary_agent or "", GRAY)};font-weight:600;">{bundle.primary_agent or "N/A"}</span>',
            ),
            ("Confidence", f'<span style="font-size:15px;font-weight:700;">{conf}</span>'),
            (
                "Grounded",
                f'<span style="color:{"#22c55e" if is_grounded else TEXT_MUTED};">{"✓ Yes" if is_grounded else "✗ No"}</span>',
            ),
        ]:
            with ui.element("div").style("flex:1;min-width:100px;"):
                ui.html(f'<div class="al-section" style="margin-bottom:6px;">{label}</div>')
                ui.html(content_html)

    # ── LLM Explanation card ──────────────────────────────────────────────────
    with ui.element("div").style(
        f"background:linear-gradient(135deg,{PURPLE}18,{CYAN}0a);"
        f"border:1px solid {PURPLE}44;border-radius:10px;padding:20px 22px;margin-bottom:16px;"
    ):
        with ui.element("div").style(
            "display:flex;align-items:center;justify-content:space-between;margin-bottom:16px;"
        ):
            ui.html(f"""
            <div style="display:flex;align-items:center;gap:8px;">
              <span style="font-size:14px;">✦</span>
              <span class="al-section" style="color:{PURPLE};">LLM Explanation</span>
              <span style="font-size:10px;color:{TEXT_DIM};padding:2px 6px;border:1px solid {BORDER};border-radius:4px;">
                {hedge_note}
              </span>
            </div>
            """)

            # Use NiceGUI button + async JS for clipboard — HTML onclick breaks with special chars
            async def copy_to_clipboard(md=md_verdict):
                import json as _json

                await ui.run_javascript(f"navigator.clipboard.writeText({_json.dumps(md)})")
                ui.notify("✓ Copied to clipboard", type="positive", position="top", timeout=2000)

            ui.button("📋 Copy verdict", on_click=copy_to_clipboard).props("flat dense").style(
                f"color:{TEXT_MUTED};font-size:11px;border:1px solid {BORDER};"
                f"border-radius:6px;padding:4px 10px;"
            )

        if bundle.summary:
            ui.html(f"""
            <div style="margin-bottom:16px;">
              <div class="al-section" style="margin-bottom:8px;">Root Cause</div>
              <div style="font-size:15px;line-height:1.75;color:{TEXT};">{bundle.summary}</div>
            </div>
            """)

        if bundle.suggested_fix:
            ui.html(f"""
            <div style="background:{BG_SIDEBAR};border-left:3px solid {GREEN};border-radius:6px;
                        padding:12px 16px;">
              <div class="al-section" style="color:{GREEN};margin-bottom:6px;">Suggested Fix</div>
              <div style="font-size:14px;line-height:1.65;color:{TEXT};">{bundle.suggested_fix}</div>
            </div>
            """)

    # Day 65: Interactive Causal Fault DAG
    try:
        causal_graph = state.get_causal_graph(bundle.run_id)
        if causal_graph and causal_graph.nodes:
            with ui.element("div").style(
                f"background:{CARD};border:1px solid {BORDER};border-radius:10px;padding:16px 20px;margin-bottom:16px;"
            ):
                ui.html(
                    '<div class="al-section" style="margin-bottom:12px;">Causal Fault Propagation DAG</div>'
                )
                ui.html(DAGRenderer().get_legend_html())
                ui.mermaid(DAGRenderer().render_mermaid(causal_graph, orientation="LR")).style(
                    "width:100%;max-width:100%;overflow-x:auto;"
                )
    except Exception:
        pass

    # Day 65: Error Blast Radius & Financial Impact Widget
    if bundle.blast_radius:
        ui.html(DAGRenderer().get_blast_radius_html(bundle.blast_radius))

    # Day 65: Automated Prompt Remediation Auto-Diff Panel with One-Click Copy
    if bundle.remediation_patch:
        patch = bundle.remediation_patch
        with ui.element("div"):
            ui.html(DAGRenderer().get_remediation_panel_html(patch))
            with ui.element("div").style(
                "display:flex;justify-content:flex-end;margin-top:-8px;margin-bottom:16px;"
            ):

                async def copy_patch_fix(fix_text=patch.recommended_constraint):
                    import json as _j

                    await ui.run_javascript(f"navigator.clipboard.writeText({_j.dumps(fix_text)})")
                    ui.notify(
                        "✓ Copied Prompt Fix to clipboard",
                        type="positive",
                        position="top",
                        timeout=2000,
                    )

                user = get_current_user()
                if user and not user.can_export_patches:
                    ui.html(
                        f'<span style="font-size:11px;color:{TEXT_MUTED};font-style:italic;">'
                        f"Prompt fix export restricted (requires Analyst role)</span>"
                    )
                else:
                    ui.button("📋 Copy Prompt Fix", on_click=copy_patch_fix).props(
                        "flat dense"
                    ).style(
                        f"background:{PURPLE}22;color:{PURPLE};border:1px solid {PURPLE}66;"
                        "border-radius:6px;padding:4px 12px;font-size:12px;font-weight:600;"
                    )

    # ── Fired rules ───────────────────────────────────────────────────────────
    if bundle.rule_matches:
        with ui.element("div").style(
            f"background:{CARD};border:1px solid {BORDER};border-radius:10px;padding:16px 20px;margin-bottom:16px;"
        ):
            ui.html(
                f'<div class="al-section" style="margin-bottom:12px;">Fired Rules ({len(bundle.rule_matches)})</div>'
            )
            for rm in bundle.rule_matches:
                sev_col = {"HIGH": RED, "MEDIUM": AMBER, "LOW": CYAN}.get(
                    rm.severity.value.upper(), GRAY
                )
                ui.html(f"""
                <div style="padding:10px 0;border-bottom:1px solid {BORDER};">
                  <div style="display:flex;align-items:center;gap:8px;margin-bottom:6px;flex-wrap:wrap;">
                    {rule_badge(rm.rule_id)}
                    {badge(rm.severity.value, sev_col)}
                    <span style="font-size:11px;color:{TEXT_MUTED};margin-left:auto;">agent: {rm.agent or "unknown"}</span>
                  </div>
                  <div style="font-size:12px;color:{TEXT_MUTED};">{rm.description[:200]}</div>
                </div>
                """)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point & Route Mounting (Day 29 & Day 44)
# ─────────────────────────────────────────────────────────────────────────────

_ROUTES_MOUNTED = False


def mount_routes() -> None:
    """Mount static assets, /api REST endpoints, and /health endpoint onto NiceGUI's FastAPI app."""
    global _ROUTES_MOUNTED
    if _ROUTES_MOUNTED:
        return
    import os

    assets_dir = os.path.join(os.path.dirname(__file__), "assets")
    if os.path.isdir(assets_dir):
        app.add_static_files("/assets", assets_dir)

    try:
        from fastapi import FastAPI as _FastAPI

        from api.router import health_router, otlp_router
        from api.router import router as api_router
        from dashboard.auth import auth_router

        _api_app = _FastAPI(
            title="AgentLens API",
            docs_url="/docs",
            redoc_url="/redoc",
            openapi_url="/openapi.json",
        )
        _api_app.include_router(api_router)
        app.mount("/api", _api_app)

        # Include health_router, otlp_router (/v1/traces), and auth_router on NiceGUI's FastAPI app
        app.include_router(health_router)
        app.include_router(otlp_router)
        app.include_router(auth_router)
        _ROUTES_MOUNTED = True
    except Exception as _mount_err:
        print(f"[Warning] REST API mount failed: {_mount_err}")


def is_auto_seed_enabled() -> bool:
    """
    Day 70 SRE deployment guard:
    Returns False in production by default to prevent mock data injection into clean databases.
    Auto-seeding is suppressed if AGENTLENS_AUTO_SEED=0, or if environment is production.
    """
    import os

    from config.config_loader import get as cfg_get

    # 1. Explicit env var override takes highest priority
    env_val = os.getenv("AGENTLENS_AUTO_SEED")
    if env_val is not None:
        return env_val.strip() not in ("0", "false", "False", "no", "NO")

    # 2. Check deployment environment
    app_env = (
        os.getenv("AGENTLENS_ENV")
        or os.getenv("ENVIRONMENT")
        or os.getenv("NODE_ENV")
        or cfg_get("deployment", "environment")
        or "development"
    ).lower()

    if app_env in ("production", "prod"):
        return False

    # 3. Check config.yaml deployment.auto_seed
    cfg_auto_seed = cfg_get("deployment", "auto_seed")
    if cfg_auto_seed is not None:
        return bool(cfg_auto_seed)

    # 4. Default for local development
    return True


def main() -> None:
    """Launch the AgentLens NiceGUI dashboard (used by `python -m dashboard.app` & `agentlens-dashboard`)."""
    import os

    mount_routes()

    # Zero-setup demo seeding if DB is empty and auto-seed is enabled (Day 70 guard)
    if is_auto_seed_enabled():
        try:
            db = state.get_db()
            if not db.list_runs(limit=1):
                from sample_data.generate_demo_traces import generate_demo_traces

                generate_demo_traces(seed_db=True)
        except Exception as _seed_err:
            print(f"[Warning] Demo seed skipped: {_seed_err}")
    else:
        print("[Info] Auto-seeding disabled by production safety guard.")

    assets_dir = os.path.join(os.path.dirname(__file__), "assets")
    host = os.getenv("AGENTLENS_HOST", "0.0.0.0")
    port = int(os.getenv("AGENTLENS_PORT", os.getenv("PORT", "8080")))

    from dashboard.auth import _get_dashboard_secret

    ui.run(
        title="AgentLens",
        host=host,
        port=port,
        reload=False,
        dark=True,
        storage_secret=_get_dashboard_secret(),
        favicon=os.path.join(assets_dir, "logo.png")
        if os.path.exists(os.path.join(assets_dir, "logo.png"))
        else "🔬",
    )


if __name__ in {"__main__", "__mp_main__"}:
    main()
