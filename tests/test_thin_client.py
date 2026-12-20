"""
tests/test_thin_client.py — Day 81: Client SDK Packaging Decoupling (Thin-Client vs Server)
===========================================================================================
Phase H: Scalability, Blob Storage & Thin-Client SDK

Tests:
  1. `pyproject.toml` dependency separation: core dependencies contain only lightweight
     client libs (`pydantic`, `pyyaml`, `httpx`, `python-dotenv`), while heavy server libs
     (`nicegui`, `fastapi`, `alembic`, `sqlalchemy`, `numpy`) live in `agentlens[server]`.
  2. Standalone `packaging/agentlens-core/pyproject.toml` manifest defines `agentlens-core`
     with thin-client packages (`agentlens*`, `capture*`, `schema*`, `config*`) only.
  3. Isolated subprocess `import agentlens`: succeeds cleanly when `nicegui`, `fastapi`,
     `sqlalchemy`, `alembic`, `langchain`, `langgraph`, `numpy`, `dashboard`, `api`,
     `analyzers`, and `storage` are completely blocked via `sys.meta_path`.
  4. Sync `@agentlens.trace_agent` + `with agentlens.trace_run(...)` works end-to-end in an
     isolated environment without any server or framework packages (including pure `agentlens-core`
     mode without `storage`/`normalizer`).
  5. Async `@agentlens.trace_agent` + `async with agentlens.trace_run(...)` works cleanly
     without server dependencies.
  6. Thin-client `agentlens.init(endpoint=..., api_key=...)` and `agentlens.get_capabilities()`
     work cleanly without importing server packages.
  7. Lazy PEP 562 `__getattr__`: server/integration exports load on demand when present,
     raise helpful `ImportError` with `agentlens[server]` hint when absent, and raise
     `AttributeError` on unknown names.
  8. CLI entry points and `setup.py` stay synchronized with thin-client packaging.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_CORE_DEPS: tuple[str, ...] = (
    "nicegui",
    "fastapi",
    "uvicorn",
    "sqlalchemy",
    "alembic",
    "langchain",
    "langgraph",
    "langchain-groq",
    "numpy",
    "crewai",
    "pyautogen",
    "sentence-transformers",
    "transformers",
)

BLOCKED_SERVER_MODULES: tuple[str, ...] = (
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
)


def _dep_names(dep_list: list[str]) -> set[str]:
    """Extract normalized package names (lowercase, before version specifiers)."""
    names: set[str] = set()
    for raw in dep_list:
        token = raw.split(";")[0].strip()
        for sep in (">=", "<=", "==", "~=", "!=", ">", "<", "["):
            token = token.split(sep)[0]
        names.add(token.strip().lower())
    return names


def _run_isolated_python(
    code: str,
    *,
    blocked_modules: tuple[str, ...] = BLOCKED_SERVER_MODULES,
) -> subprocess.CompletedProcess[str]:
    """
    Execute `code` in a fresh Python subprocess with a `sys.meta_path` import blocker
    that makes every module in `blocked_modules` behave as completely uninstalled
    (both `import` and `importlib.util.find_spec` fail).
    """
    prelude = f"""
import sys
from importlib.abc import MetaPathFinder

BLOCKED = {blocked_modules!r}

class _UninstallSimulator(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        top = fullname.split(".")[0]
        if top in BLOCKED or fullname in BLOCKED:
            raise ModuleNotFoundError(f"Simulated uninstalled server/framework package: {{fullname}}", name=fullname)
        return None

sys.meta_path.insert(0, _UninstallSimulator())
sys.path.insert(0, {str(ROOT)!r})
"""
    return subprocess.run(
        [sys.executable, "-c", prelude + "\n" + code],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def test_pyproject_decouples_thin_client_from_server() -> None:
    """Core dependencies contain only thin-client libs; server libs live under [server]."""
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = data["project"]

    core_deps = _dep_names(project["dependencies"])
    assert {"pydantic", "pyyaml", "httpx", "python-dotenv"}.issubset(core_deps)
    for forbidden in FORBIDDEN_CORE_DEPS:
        assert forbidden not in core_deps, f"Heavy dependency '{forbidden}' leaked into core deps!"

    extras = project["optional-dependencies"]
    assert "server" in extras
    server_deps = _dep_names(extras["server"])
    for expected in ("nicegui", "fastapi", "alembic", "sqlalchemy", "numpy"):
        assert expected in server_deps, (
            f"Server dependency '{expected}' missing from [server] extra"
        )

    # Framework extras remain cleanly modular
    assert "langchain" in extras
    assert "crewai" in extras
    assert "autogen" in extras
    assert "otlp" in extras
    assert "all" in extras

    # CLI entry points preserved
    scripts = project["scripts"]
    assert scripts["agentlens"] == "app.main:main"
    assert scripts["agentlens-dashboard"] == "dashboard.app:main"
    assert scripts["agentlens-seed"] == "sample_data.generate_demo_traces:main"


def test_agentlens_core_standalone_manifest() -> None:
    """Verify standalone `packaging/agentlens-core/pyproject.toml` defines minimal thin-client pkg."""
    core_manifest = ROOT / "packaging" / "agentlens-core" / "pyproject.toml"
    assert core_manifest.exists()
    data = tomllib.loads(core_manifest.read_text(encoding="utf-8"))

    project = data["project"]
    assert project["name"] == "agentlens-core"
    core_deps = _dep_names(project["dependencies"])
    assert core_deps == {"pydantic", "pyyaml", "httpx", "python-dotenv"}

    included = data["tool"]["setuptools"]["packages"]["find"]["include"]
    assert set(included) == {"agentlens*", "capture*", "schema*", "config*"}
    for server_pkg in ("dashboard*", "api*", "analyzers*", "storage*"):
        assert server_pkg not in included


def test_isolated_import_agentlens_zero_server_libs() -> None:
    """`import agentlens` succeeds with all server & framework libs blocked and loads none."""
    script = """
import json
import sys
import agentlens

loaded_forbidden = [
    m for m in sys.modules
    if m.split(".")[0] in (
        "nicegui", "fastapi", "sqlalchemy", "alembic",
        "langchain", "langchain_core", "langgraph", "numpy",
        "dashboard", "api", "analyzers", "storage",
    )
]
print(json.dumps({
    "version": agentlens.__version__,
    "has_trace_agent": callable(agentlens.trace_agent),
    "has_trace_run": callable(agentlens.trace_run),
    "loaded_forbidden": loaded_forbidden,
    "capabilities": agentlens.get_capabilities(),
}))
"""
    proc = _run_isolated_python(script, blocked_modules=BLOCKED_SERVER_MODULES + ("storage",))
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    payload = json.loads(proc.stdout.strip().splitlines()[-1])

    assert payload["version"] == "2.0.0"
    assert payload["has_trace_agent"] is True
    assert payload["has_trace_run"] is True
    assert payload["loaded_forbidden"] == []
    assert payload["capabilities"]["core"] is True
    assert payload["capabilities"]["server"] is False
    assert payload["capabilities"]["dashboard"] is False
    assert payload["capabilities"]["langchain"] is False
    assert payload["capabilities"]["migrations"] is False


def test_isolated_sync_trace_agent_without_server_or_storage() -> None:
    """Sync @agentlens.trace_agent & trace_run execute cleanly without server, langchain, or storage."""
    script = '''
import json
import os
import sys
import agentlens

os.environ["AGENTLENS_ASYNC_LOGGING"] = "false"
agentlens.init(endpoint="https://agentlens.internal/api/v1/traces", api_key="al_test_key")

@agentlens.trace_agent(role="researcher")
def research(topic: str) -> dict:
    """Collect key facts for a topic."""
    return {"findings": f"Facts about {topic}", "source_count": 2}

@agentlens.trace_agent(role="writer", name="synthesizer")
def write_summary(state: dict) -> dict:
    return {"report": f"Summary: {state['findings']}", "source_count": state["source_count"]}

with agentlens.trace_run("thin_client_sync", expected_output="Summary: Facts about AI", sync=True) as run:
    r1 = research("AI")
    r2 = write_summary(r1)

print(json.dumps({
    "run_id": run.run_id,
    "workflow": run.workflow,
    "steps": [s.agent for s in run.steps],
    "spans": len(run.spans),
    "output": r2["report"],
    "expected_output": run.expected_output,
    "nicegui_loaded": "nicegui" in sys.modules,
    "sqlalchemy_loaded": "sqlalchemy" in sys.modules,
    "langchain_loaded": "langchain" in sys.modules,
}))
'''
    proc = _run_isolated_python(
        script,
        blocked_modules=BLOCKED_SERVER_MODULES + ("storage", "normalizer"),
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    payload = json.loads(proc.stdout.strip().splitlines()[-1])

    assert payload["workflow"] == "thin_client_sync"
    assert payload["steps"] == ["research", "synthesizer"]
    assert payload["spans"] == 2
    assert payload["output"] == "Summary: Facts about AI"
    assert payload["expected_output"] == "Summary: Facts about AI"
    assert payload["nicegui_loaded"] is False
    assert payload["sqlalchemy_loaded"] is False
    assert payload["langchain_loaded"] is False


def test_isolated_async_trace_agent_without_server_libs() -> None:
    """Async @agentlens.trace_agent & async with trace_run execute cleanly without server libs."""
    script = """
import asyncio
import json
import os
import agentlens

os.environ["AGENTLENS_ASYNC_LOGGING"] = "false"

@agentlens.trace_agent(role="fetcher")
async def fetch_doc(doc_id: str) -> dict:
    await asyncio.sleep(0.005)
    return {"doc_id": doc_id, "text": "Quarterly revenue grew 18%."}

@agentlens.trace_agent(role="summarizer")
async def summarize_doc(doc: dict) -> dict:
    await asyncio.sleep(0.005)
    return {"summary": f"[{doc['doc_id']}] {doc['text']}"}

async def main():
    async with agentlens.trace_run("thin_client_async", sync=True) as run:
        d = await fetch_doc("Q4-2026")
        res = await summarize_doc(d)
    return run, res

run, res = asyncio.run(main())
print(json.dumps({
    "steps": [s.agent for s in run.steps],
    "spans": len(run.spans),
    "summary": res["summary"],
}))
"""
    proc = _run_isolated_python(
        script,
        blocked_modules=BLOCKED_SERVER_MODULES + ("storage", "normalizer"),
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    payload = json.loads(proc.stdout.strip().splitlines()[-1])

    assert payload["steps"] == ["fetch_doc", "summarize_doc"]
    assert payload["spans"] == 2
    assert payload["summary"] == "[Q4-2026] Quarterly revenue grew 18%."


def test_lazy_exports_helpful_error_when_server_missing() -> None:
    """Accessing server-only export without server packages raises helpful ImportError."""
    script = """
import json
import agentlens

err_msg = ""
try:
    _ = agentlens.DAGRenderer
except ImportError as exc:
    err_msg = str(exc)

attr_err = False
try:
    _ = agentlens.non_existent_symbol_xyz
except AttributeError:
    attr_err = True

print(json.dumps({"err_msg": err_msg, "attr_err": attr_err}))
"""
    proc = _run_isolated_python(script)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    payload = json.loads(proc.stdout.strip().splitlines()[-1])

    assert "agentlens[server]" in payload["err_msg"]
    assert payload["attr_err"] is True


def test_lazy_exports_resolve_transparently_in_full_env() -> None:
    """In a full environment, lazy PEP 562 exports resolve seamlessly and appear in dir(agentlens)."""
    import agentlens

    names = dir(agentlens)
    for expected in ("PromptFixer", "DAGRenderer", "Arbiter", "AgentLensCallbackHandler"):
        assert expected in names

    # Accessing lazy exports returns real classes
    assert agentlens.PromptFixer.__name__ == "PromptFixer"
    assert agentlens.DAGRenderer.__name__ == "DAGRenderer"
    assert agentlens.AgentLensCallbackHandler.__name__ == "AgentLensCallbackHandler"
    assert agentlens.get_capabilities()["core"] is True


def test_setup_py_mirrors_thin_client_packaging() -> None:
    """Ensure setup.py does not declare legacy heavy server deps in install_requires."""
    setup_text = (ROOT / "setup.py").read_text(encoding="utf-8")
    assert "streamlit" not in setup_text
    assert '"server":' in setup_text
    assert '"pydantic>=2.7.0"' in setup_text
