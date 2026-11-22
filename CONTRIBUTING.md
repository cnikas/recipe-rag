# Contributing

Thanks for your interest in contributing! This project follows a standard
Python development workflow.

## Setup

```bash
uv sync --all-groups   # installs the project + dev dependencies
cp .env.example .env   # fill in your keys
docker compose up -d   # start PostgreSQL + pgvector
```

## Common tasks

```bash
uv run ruff check .        # lint
uv run ruff format .       # format
uv run mypy src            # type-check
uv run pytest              # run tests
uv run pre-commit run -a   # run all pre-commit hooks
```

## Guidelines

- Keep the public behavior of `ingest.py`, `search.py`, and `api.py` stable
  unless there is a good reason to change it.
- Pure logic belongs in `src/recipe_rag/` and should have unit tests in
  `tests/`. Tests must not require a database or API keys.
- Follow the existing style (double quotes, `ruff format`-enforced).

Before opening a pull request, please run `uv run pre-commit run -a` and make
sure CI passes locally.
