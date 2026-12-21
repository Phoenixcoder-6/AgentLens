"""
agentlens/cli.py — Unified Enterprise CLI (Tier 3)
===================================================
Provides operational, CI/CD gate, and diagnostic subcommands:
  - `agentlens evaluate <trace.json | run_id>` [--causal] [--json] [--fail-on P1,P2]
  - `agentlens keys create|list|revoke|rotate`
  - `agentlens doctor` [--strict] [--json]
  - `agentlens db init|rls|cleanup`
  - `agentlens server` [--mode api|dashboard] [--host 0.0.0.0] [--port 8080] [--strict-security]
  - `agentlens version`

All heavy server/storage/analyzer imports are performed lazily so the CLI stays
compatible with both thin-client SDK and full enterprise server installs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

CLI_SUBCOMMANDS = frozenset({"evaluate", "keys", "doctor", "db", "server", "version"})


def _cmd_version(_args: argparse.Namespace) -> int:
    import agentlens

    print(f"AgentLens v{agentlens.__version__}")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    import agentlens
    from schema.models import RunTrace

    target = str(args.target)
    target_path = Path(target)
    trace_or_id: RunTrace | str
    if target_path.exists() and target_path.is_file():
        raw = json.loads(target_path.read_text(encoding="utf-8"))
        raw.pop("demo_metadata", None)
        trace_or_id = RunTrace.model_validate(raw)
    else:
        trace_or_id = target

    bundle = agentlens.evaluate_run(
        trace_or_id,
        db_path=args.db_path,
        include_causal=bool(args.causal),
    )

    priority = (
        bundle.priority_level.value
        if hasattr(bundle.priority_level, "value")
        else str(bundle.priority_level)
    )
    cause = (
        bundle.primary_cause.value
        if hasattr(bundle.primary_cause, "value")
        else str(bundle.primary_cause)
    )
    payload: dict[str, Any] = {
        "run_id": bundle.run_id,
        "priority_level": priority,
        "primary_cause": cause,
        "primary_agent": bundle.primary_agent,
        "grounded": bundle.grounded,
        "rules_fired": len(bundle.rule_matches),
        "summary": bundle.summary,
    }
    if bundle.blast_radius is not None:
        payload["wasted_cost_usd"] = bundle.blast_radius.wasted_cost_usd
        payload["tainted_steps_ratio"] = bundle.blast_radius.tainted_steps_ratio

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"Run ID        : {payload['run_id']}")
        print(f"Verdict       : {payload['priority_level']} ({payload['primary_cause']})")
        print(f"Primary Agent : {payload['primary_agent'] or 'none'}")
        print(f"Grounded      : {payload['grounded']}")
        print(f"Rules Fired   : {payload['rules_fired']}")
        if "wasted_cost_usd" in payload:
            print(f"Wasted Cost   : ${payload['wasted_cost_usd']:.4f}")
        if payload["summary"]:
            print(f"Summary       : {payload['summary']}")

    if args.fail_on:
        fail_levels = {lvl.strip().upper() for lvl in args.fail_on.split(",") if lvl.strip()}
        if priority.upper() in fail_levels:
            return 2
    return 0


def _resolve_cli_db(db_path: str | None = None) -> Any:
    from storage.base_adapter import get_storage_adapter

    adapter = get_storage_adapter(db_path)
    adapter.initialize()
    return adapter


def _cmd_keys(args: argparse.Namespace) -> int:
    from api.auth import create_persisted_api_key, rotate_persisted_api_key

    db = _resolve_cli_db(getattr(args, "db_path", None))
    action = args.keys_action

    if action == "create":
        scopes = [s.strip() for s in (args.scopes or "runs:read").split(",") if s.strip()]
        created = create_persisted_api_key(
            name=args.name,
            user_id=args.user_id,
            tenant_id=args.tenant,
            org_id=args.org,
            scopes=scopes,
            expires_in_days=args.expires_days,
            db=db,
        )
        if args.json:
            print(json.dumps(created, indent=2))
        else:
            print(f"Created API key '{created['name']}' (key_id={created['key_id']})")
            print(f"  Tenant : {created['tenant_id']}")
            print(f"  Scopes : {', '.join(created['scopes'])}")
            print(f"  Secret : {created['api_key']}  (save now — shown once)")
        return 0

    if action == "list":
        rows = db.list_api_keys(
            tenant_id=args.tenant or None,
            include_revoked=bool(args.include_revoked),
        )
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            if not rows:
                print("No API keys found.")
            for row in rows:
                status = "REVOKED" if row.get("revoked_at") else "ACTIVE"
                print(
                    f"{row['key_id']}  {row['key_prefix']}...  "
                    f"tenant={row['tenant_id']}  status={status}  name={row['name']}"
                )
        return 0

    if action == "revoke":
        revoked = db.revoke_api_key(args.key_id, tenant_id=args.tenant or None)
        if not revoked:
            print(f"API key '{args.key_id}' not found or already revoked.", file=sys.stderr)
            return 1
        print(f"Revoked API key '{args.key_id}'.")
        return 0

    if action == "rotate":
        rotated = rotate_persisted_api_key(
            args.key_id,
            tenant_id=args.tenant or None,
            expires_in_days=args.expires_days,
            db=db,
        )
        if not rotated:
            print(f"Active API key '{args.key_id}' not found.", file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps(rotated, indent=2))
        else:
            print(f"Rotated '{args.key_id}' -> new key_id={rotated['key_id']}")
            print(f"  Secret : {rotated['api_key']}  (save now — shown once)")
        return 0

    return 1


def _cmd_doctor(args: argparse.Namespace) -> int:
    import agentlens
    from api.auth import is_auth_enabled, validate_production_security_config
    from config.llm_provider import check_llm_provider_health

    report: dict[str, Any] = {
        "version": agentlens.__version__,
        "python": sys.version.split()[0],
        "environment": os.getenv("AGENTLENS_ENV", "development"),
        "auth_enabled": is_auth_enabled(),
    }

    # 1. LLM Provider health
    llm_health = check_llm_provider_health()
    report["llm"] = llm_health

    # 2. Storage health
    db_ok = True
    try:
        adapter = _resolve_cli_db(args.db_path)
        report["storage"] = {
            "status": "connected",
            "adapter": type(adapter).__name__,
            "counts": adapter.table_counts(),
        }
    except Exception as exc:
        db_ok = False
        report["storage"] = {"status": "error", "error": str(exc)}

    # 3. Enterprise SSO & Distributed backends
    try:
        from dashboard.auth import get_oidc_config

        oidc = get_oidc_config()
        report["oidc"] = {"enabled": oidc.enabled, "provider_name": oidc.provider_name}
    except Exception:
        report["oidc"] = {"enabled": False}

    report["rate_limiter"] = {
        "enabled": os.getenv("AGENTLENS_RATE_LIMIT_ENABLED", "0") in ("1", "true", "yes"),
        "backend": os.getenv("AGENTLENS_RATE_LIMIT_BACKEND")
        or ("redis" if os.getenv("AGENTLENS_REDIS_URL") else "memory"),
    }
    report["otlp_buffer_backend"] = os.getenv("AGENTLENS_OTLP_BUFFER_BACKEND") or (
        "redis" if os.getenv("AGENTLENS_REDIS_URL") else "memory"
    )

    # 4. Security audit
    security_issues = validate_production_security_config(strict=False)
    report["security_issues"] = security_issues
    report["healthy"] = db_ok and llm_health.get("status") == "reachable" and not security_issues

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"AgentLens Doctor (v{report['version']}, Python {report['python']})")
        print(f"  Environment  : {report['environment']}")
        print(
            f"  Storage      : {report['storage']['status']} ({report['storage'].get('adapter', 'n/a')})"
        )
        print(
            f"  LLM Provider : {llm_health.get('status')} ({llm_health.get('provider')}/{llm_health.get('model')})"
        )
        print(f"  API Auth     : {'enabled' if report['auth_enabled'] else 'disabled'}")
        print(f"  OIDC SSO     : {'enabled' if report['oidc']['enabled'] else 'disabled'}")
        print(f"  OTLP Buffer  : {report['otlp_buffer_backend']}")
        if security_issues:
            print("  Security Findings:")
            for issue in security_issues:
                print(f"    - {issue}")
        else:
            print("  Security     : OK")

    if args.strict and not report["healthy"]:
        return 1
    return 0


def _cmd_db(args: argparse.Namespace) -> int:
    action = args.db_action

    if action == "init":
        adapter = _resolve_cli_db(args.db_path)
        print(f"Initialized AgentLens schema via {type(adapter).__name__}.")
        return 0

    if action == "rls":
        from storage.postgres_adapter import PG_RLS_STATEMENTS

        print("\n".join(PG_RLS_STATEMENTS))
        return 0

    if action == "cleanup":
        adapter = _resolve_cli_db(args.db_path)
        cutoff = (datetime.now(UTC) - timedelta(days=max(1, int(args.retention_days)))).isoformat()
        affected = adapter.delete_runs_older_than(cutoff, dry_run=bool(args.dry_run))
        mode = "Would delete" if args.dry_run else "Deleted"
        print(
            f"{mode} {len(affected)} runs older than {args.retention_days} days (cutoff={cutoff})."
        )
        return 0

    return 1


def _cmd_server(args: argparse.Namespace) -> int:
    if args.strict_security:
        from api.auth import validate_production_security_config

        validate_production_security_config(strict=True)

    if args.mode == "api":
        import uvicorn

        uvicorn.run("api.main:app", host=args.host, port=int(args.port), reload=bool(args.reload))
        return 0

    os.environ["AGENTLENS_HOST"] = str(args.host)
    os.environ["AGENTLENS_PORT"] = str(args.port)
    from dashboard.app import main as dashboard_main

    dashboard_main()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentlens",
        description="AgentLens Enterprise Multi-Agent Observability & Failure Attribution CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # version
    p_ver = sub.add_parser("version", help="Print AgentLens version")
    p_ver.set_defaults(func=_cmd_version)

    # evaluate
    p_eval = sub.add_parser(
        "evaluate",
        help="Run the full 6-analyzer Arbiter pipeline on a trace JSON file or DB run_id",
    )
    p_eval.add_argument("target", help="Path to a RunTrace JSON file or a stored run_id")
    p_eval.add_argument("--db-path", default=None, help="Optional SQLite DB path")
    p_eval.add_argument(
        "--causal", action="store_true", help="Include causal blast radius & remediation patch"
    )
    p_eval.add_argument("--json", action="store_true", help="Output result as JSON")
    p_eval.add_argument(
        "--fail-on",
        default=None,
        help="Comma-separated priority levels that exit with code 2 (e.g. P1,P2)",
    )
    p_eval.set_defaults(func=_cmd_evaluate)

    # keys
    p_keys = sub.add_parser("keys", help="Manage persistent DB-backed API keys")
    p_keys.add_argument("--db-path", default=None, help="Optional DB URL or SQLite path")
    ksub = p_keys.add_subparsers(dest="keys_action", required=True)

    pk_create = ksub.add_parser("create", help="Create a new API key (raw secret printed once)")
    pk_create.add_argument("--name", required=True, help="Human-readable key name")
    pk_create.add_argument("--user-id", default="service_account")
    pk_create.add_argument("--tenant", default="default")
    pk_create.add_argument("--org", default="default")
    pk_create.add_argument("--scopes", default="runs:read,traces:write")
    pk_create.add_argument("--expires-days", type=int, default=None)
    pk_create.add_argument("--json", action="store_true")
    pk_create.set_defaults(func=_cmd_keys)

    pk_list = ksub.add_parser("list", help="List persisted API key metadata")
    pk_list.add_argument("--tenant", default=None)
    pk_list.add_argument("--include-revoked", action="store_true")
    pk_list.add_argument("--json", action="store_true")
    pk_list.set_defaults(func=_cmd_keys)

    pk_revoke = ksub.add_parser("revoke", help="Revoke an API key immediately")
    pk_revoke.add_argument("key_id")
    pk_revoke.add_argument("--tenant", default=None)
    pk_revoke.set_defaults(func=_cmd_keys)

    pk_rot = ksub.add_parser("rotate", help="Revoke an API key and issue a replacement")
    pk_rot.add_argument("key_id")
    pk_rot.add_argument("--tenant", default=None)
    pk_rot.add_argument("--expires-days", type=int, default=None)
    pk_rot.add_argument("--json", action="store_true")
    pk_rot.set_defaults(func=_cmd_keys)

    # doctor
    p_doc = sub.add_parser("doctor", help="Run health, storage, LLM, and security diagnostics")
    p_doc.add_argument("--db-path", default=None)
    p_doc.add_argument("--strict", action="store_true", help="Exit 1 if any check/audit fails")
    p_doc.add_argument("--json", action="store_true")
    p_doc.set_defaults(func=_cmd_doctor)

    # db
    p_db = sub.add_parser("db", help="Database schema, Postgres RLS, and retention operations")
    p_db.add_argument("--db-path", default=None)
    dsub = p_db.add_subparsers(dest="db_action", required=True)

    pd_init = dsub.add_parser("init", help="Initialize AgentLens database schema")
    pd_init.set_defaults(func=_cmd_db)

    pd_rls = dsub.add_parser("rls", help="Print PostgreSQL Row-Level Security (RLS) policy SQL")
    pd_rls.set_defaults(func=_cmd_db)

    pd_clean = dsub.add_parser("cleanup", help="Prune traces older than N days")
    pd_clean.add_argument("--retention-days", type=int, default=90)
    pd_clean.add_argument("--dry-run", action="store_true")
    pd_clean.set_defaults(func=_cmd_db)

    # server
    p_srv = sub.add_parser("server", help="Start AgentLens API or Dashboard server")
    p_srv.add_argument("--mode", choices=("api", "dashboard"), default="dashboard")
    p_srv.add_argument("--host", default="0.0.0.0")
    p_srv.add_argument("--port", type=int, default=8080)
    p_srv.add_argument("--reload", action="store_true")
    p_srv.add_argument(
        "--strict-security",
        action="store_true",
        help="Abort startup if production security audit finds default secrets or disabled auth",
    )
    p_srv.set_defaults(func=_cmd_server)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
