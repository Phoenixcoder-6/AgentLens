"""
setup.py — Thin-client & modular server packaging shim (Day 81).
Mirrors pyproject.toml so legacy `python setup.py` / `pip install -e .`
workflows install the ultra-lightweight thin client by default and heavy
server dependencies via `agentlens[server]`.
"""

from setuptools import find_packages, setup

setup(
    name="agentlens",
    version="2.0.0",
    description="Multi-Agent Failure Attribution, Trace Diffing & Explainability Platform",
    author="Anks",
    python_requires=">=3.11",
    packages=find_packages(exclude=["tests*", "sample_data*", "docs*", "packaging*"]),
    install_requires=[
        "pydantic>=2.7.0",
        "pyyaml>=6.0.1",
        "httpx>=0.27.0",
        "python-dotenv>=1.0.0",
    ],
    extras_require={
        "server": [
            "nicegui>=1.4.0",
            "fastapi>=0.110.0",
            "uvicorn>=0.27.0",
            "alembic>=1.13.0",
            "sqlalchemy>=2.0.0",
            "numpy>=1.26.0",
        ],
        "langchain": [
            "langchain>=0.3.0",
            "langgraph>=0.2.0",
            "langchain-groq>=0.2.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "agentlens=app.main:main",
            "agentlens-dashboard=dashboard.app:main",
            "agentlens-seed=sample_data.generate_demo_traces:main",
        ],
    },
)
