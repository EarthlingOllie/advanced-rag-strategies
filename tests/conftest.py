"""Shared pytest setup.

`evals/` modules import each other as top-level modules (e.g. `from scorers import ...`),
so `evals/` is put on sys.path via `pythonpath` in pyproject.toml.
Tests must not import `scorers.py` directly: it builds a judge LLM at import time.
"""
