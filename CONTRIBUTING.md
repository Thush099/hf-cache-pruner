# Contributing

1. Clone the repository and install dev dependencies with `uv sync --extra dev` (or `pip install -e ".[dev]"`).
2. Run lint, format, type check, security scan, and tests before opening a PR:
   - `ruff check .`
   - `ruff format --check .`
   - `mypy src/hf_cache_pruner`
   - `bandit -r src/hf_cache_pruner -ll`
   - `pytest --cov`
3. Keep changes focused and paired with unit tests.
