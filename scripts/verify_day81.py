"""
scripts/verify_day81.py — Day 81 Release Verification Gate
==========================================================
Phase H: Client SDK Packaging Decoupling (Thin-Client vs Server)

8 Automated Release Checks:
  1. `pyproject.toml` Thin-Client Core Dependency Purity (zero nicegui/fastapi/sqlalchemy/langchain)
  2. `agentlens[server]` Extra Completeness & Modular Optional Extras
  3. Standalone `packaging/agentlens-core/pyproject.toml` Manifest Integrity
  4. Isolated Subprocess `import agentlens` Without Server/Framework Libraries
  5. Sync `@agentlens.trace_agent` & `trace_run` Execution Without Server Libraries
  6. Async `@agentlens.trace_agent` & `async with trace_run` Execution Without Server Libraries
  7. PEP 562 Lazy Export Resolution & Helpful `agentlens[server]` Install Hint
  8. CLI Entry Points, `setup.py` & `Dockerfile` Packaging Consistency
"""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BLOCKED_MODULES: tuple[str, ...] = (
    "nicegui",
    "fastapi",
    "starlette",
    "uvicorn",
    "sqlalchemy",
    "alembic",
    "langchain",
    "langchain_core",
    "langchain_groq",
    "langgraph",
    "crewai",
    "autogen",
    "numpy",
    "sentence_transformers",
    "transformers",
    "dashboard",
    "api",
    "analyzers",
    "storage",
    "normalizer",
)


def _dep_names(dep_list: list[str]) -> set[str]:
    names: set[str] = set()
    for raw in dep_list:
        token = raw.split(";")[0].strip()
        for sep in (">=", "<=", "==", "~=", "!=", ">", "<", "["):
            token = token.split(sep)[0]
        names.add(token.strip().lower())
    return names


def _run_isolated(code: str) -> subprocess.CompletedProcess[str]:
    prelude = f"""
import sys
from importlib.abc import MetaPathFinder

BLOCKED = {BLOCKED_MODULES!r}

class _Blocker(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        top = fullname.split(".")[0]
        if top in BLOCKED or fullname in BLOCKED:
            raise ModuleNotFoundError(f"Blocked server/framework package: {{fullname}}", name=fullname)
        return None

sys.meta_path.insert(0, _Blocker())
sys.path.insert(0, {str(ROOT)!r})
"""
    return subprocess.run(
        [sys.executable, "-c", prelude + "\n" + code],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def check_1_core_dependency_purity() -> bool:
    print("\n[Check 1/8] pyproject.toml Thin-Client Core Dependency Purity...")
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    core_deps = _dep_names(data["project"]["dependencies"])
    forbidden = {"nicegui", "fastapi", "sqlalchemy", "alembic", "langchain", "langgraph", "numpy"}
    leaked = core_deps & forbidden
    if leaked:
        print(f"FAIL: Heavy dependencies leaked into core: {sorted(leaked)}")
        return False
    if not {"pydantic", "pyyaml", "httpx", "python-dotenv"}.issubset(core_deps):
        print(f"FAIL: Expected minimal core deps missing: {sorted(core_deps)}")
        return False
    print(f"PASS: Core dependencies are ultra-lightweight: {sorted(core_deps)}")
    return True


def check_2_server_extra_completeness() -> bool:
    print("\n[Check 2/8] agentlens[server] Extra Completeness & Optional Profiles...")
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extras = data["project"]["optional-dependencies"]
    server_deps = _dep_names(extras.get("server", []))
    required = {"nicegui", "fastapi", "alembic", "sqlalchemy", "numpy"}
    missing = required - server_deps
    if missing:
        print(f"FAIL: Missing from agentlens[server]: {sorted(missing)}")
        return False
    for profile in ("core", "server", "langchain", "crewai", "autogen", "otlp", "all"):
        if profile not in extras:
            print(f"FAIL: Optional extra '{profile}' missing from pyproject.toml")
            return False
    print(f"PASS: agentlens[server] and modular extras verified ({sorted(extras.keys())}).")
    return True


def check_3_agentlens_core_manifest() -> bool:
    print("\n[Check 3/8] Standalone packaging/agentlens-core/pyproject.toml Manifest...")
    manifest = ROOT / "packaging" / "agentlens-core" / "pyproject.toml"
    if not manifest.exists():
        print("FAIL: packaging/agentlens-core/pyproject.toml does not exist")
        return False
    data = tomllib.loads(manifest.read_text(encoding="utf-8"))
    if data["project"]["name"] != "agentlens-core":
        print("FAIL: Core manifest package name is not 'agentlens-core'")
        return False
    pkgs = set(data["tool"]["setuptools"]["packages"]["find"]["include"])
    if pkgs != {"agentlens*", "capture*", "schema*", "config*"}:
        print(f"FAIL: Unexpected core package include set: {pkgs}")
        return False
    print("PASS: Standalone `agentlens-core` manifest verified with 4 thin-client packages.")
    return True


def check_4_isolated_import() -> bool:
    print("\n[Check 4/8] Isolated Subprocess `import agentlens` Without Server Libs...")
    proc = _run_isolated(
        """
import json, sys, agentlens
loaded = [m for m in sys.modules if m.split(".")[0] in ("nicegui", "fastapi", "sqlalchemy", "alembic", "langchain", "langgraph", "numpy", "dashboard", "api", "analyzers", "storage")]
print(json.dumps({"loaded": loaded, "caps": agentlens.get_capabilities()}))
"""
    )
    if proc.returncode != 0:
        print(f"FAIL: Isolated import failed:\n{proc.stderr}")
        return False
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    if res["loaded"]:
        print(f"FAIL: Forbidden modules loaded on import agentlens: {res['loaded']}")
        return False
    if not res["caps"]["core"] or res["caps"]["server"]:
        print(f"FAIL: Unexpected capabilities in thin-client mode: {res['caps']}")
        return False
    print("PASS: `import agentlens` succeeded cleanly with 0 server/framework modules loaded.")
    return True


def check_5_sync_decorator_isolated() -> bool:
    print("\n[Check 5/8] Sync @agentlens.trace_agent Without Server Libraries...")
    proc = _run_isolated(
        """
import json, os, agentlens
os.environ["AGENTLENS_ASYNC_LOGGING"] = "false"

@agentlens.trace_agent(role="researcher")
def step_a(q: str) -> dict:
    return {"notes": f"Notes on {q}"}

@agentlens.trace_agent(role="writer")
def step_b(data: dict) -> dict:
    return {"report": f"Final: {data['notes']}"}

with agentlens.trace_run("v81_sync", sync=True) as run:
    out = step_b(step_a("thin-client"))

print(json.dumps({"steps": [s.agent for s in run.steps], "spans": len(run.spans), "out": out["report"]}))
"""
    )
    if proc.returncode != 0:
        print(f"FAIL: Sync isolated trace_agent failed:\n{proc.stderr}")
        return False
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    if res["steps"] != ["step_a", "step_b"] or res["spans"] != 2:
        print(f"FAIL: Unexpected trace output: {res}")
        return False
    print(
        "PASS: Sync @agentlens.trace_agent & trace_run captured 2 steps/spans with 0 server libs."
    )
    return True


def check_6_async_decorator_isolated() -> bool:
    print("\n[Check 6/8] Async @agentlens.trace_agent Without Server Libraries...")
    proc = _run_isolated(
        """
import asyncio, json, os, agentlens
os.environ["AGENTLENS_ASYNC_LOGGING"] = "false"

@agentlens.trace_agent(role="async_worker")
async def run_job(x: int) -> dict:
    await asyncio.sleep(0.005)
    return {"val": x * 2}

async def main():
    async with agentlens.trace_run("v81_async", sync=True) as run:
        r = await run_job(21)
    return run, r

run, r = asyncio.run(main())
print(json.dumps({"steps": len(run.steps), "spans": len(run.spans), "val": r["val"]}))
"""
    )
    if proc.returncode != 0:
        print(f"FAIL: Async isolated trace_agent failed:\n{proc.stderr}")
        return False
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    if res["steps"] != 1 or res["spans"] != 1 or res["val"] != 42:
        print(f"FAIL: Unexpected async trace output: {res}")
        return False
    print("PASS: Async @agentlens.trace_agent & async with trace_run succeeded cleanly.")
    return True


def check_7_lazy_exports_and_hints() -> bool:
    print("\n[Check 7/8] PEP 562 Lazy Exports & Helpful Install Hints...")
    proc = _run_isolated(
        """
import json, agentlens
msg = ""
try:
    _ = agentlens.DAGRenderer
except ImportError as exc:
    msg = str(exc)
print(json.dumps({"msg": msg}))
"""
    )
    if proc.returncode != 0:
        print(f"FAIL: Lazy error check failed:\n{proc.stderr}")
        return False
    msg = json.loads(proc.stdout.strip().splitlines()[-1])["msg"]
    if "agentlens[server]" not in msg:
        print(f"FAIL: Missing helpful install hint in ImportError: {msg!r}")
        return False

    import agentlens

    if agentlens.PromptFixer.__name__ != "PromptFixer":
        print("FAIL: Lazy PromptFixer export failed in full environment")
        return False
    print("PASS: PEP 562 lazy exports resolve on demand and guide users to `agentlens[server]`.")
    return True


def check_8_entrypoints_and_packaging() -> bool:
    print("\n[Check 8/8] CLI Entry Points, setup.py & Dockerfile Consistency...")
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    scripts = data["project"]["scripts"]
    expected_scripts = {
        "agentlens": "app.main:main",
        "agentlens-dashboard": "dashboard.app:main",
        "agentlens-seed": "sample_data.generate_demo_traces:main",
    }
    for k, v in expected_scripts.items():
        if scripts.get(k) != v:
            print(f"FAIL: Entry point mismatch for {k}: {scripts.get(k)}")
            return False

    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    if "RUN pip install -e .[server]" not in dockerfile:
        print("FAIL: Dockerfile does not install server extra via `pip install -e .[server]`")
        return False

    setup_text = (ROOT / "setup.py").read_text(encoding="utf-8")
    if "streamlit" in setup_text or '"server":' not in setup_text:
        print("FAIL: setup.py out of sync with thin-client packaging")
        return False

    print("PASS: CLI entry points, setup.py, and Dockerfile are fully synchronized.")
    return True


def run_all_checks() -> bool:
    print("=" * 80)
    print(" AgentLens Day 81 Verification Gate: Thin-Client vs Server SDK Packaging")
    print("=" * 80)

    checks = (
        check_1_core_dependency_purity,
        check_2_server_extra_completeness,
        check_3_agentlens_core_manifest,
        check_4_isolated_import,
        check_5_sync_decorator_isolated,
        check_6_async_decorator_isolated,
        check_7_lazy_exports_and_hints,
        check_8_entrypoints_and_packaging,
    )
    try:
        for check in checks:
            if not check():
                return False
    except Exception as exc:
        print(f"EXCEPTION during Day 81 gate: {exc}")
        import traceback

        traceback.print_exc()
        return False

    print("\n" + "=" * 80)
    print(" [GATE PASS] All 8 Day 81 Thin-Client Packaging Decoupling Checks PASSED!")
    print("=" * 80)
    return True


if __name__ == "__main__":
    sys.exit(0 if run_all_checks() else 1)
