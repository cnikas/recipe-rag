# Recipe RAG

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)](https://www.python.org/)

A hybrid **Retrieval-Augmented Generation (RAG)** application over the Food.com recipe
dataset. Recipes are cleaned, embedded, and stored in **PostgreSQL + pgvector** so they
can be retrieved with **semantic (vector) search combined with structured filters**
(cooking time, tags, ingredients). The end goal is a full RAG application with a
**web UI** for natural-language recipe search and grounded Q&A.

> **Disclaimer:** This was a weekend project built to practice AI engineering concepts.

> **Status:** the **ingestion pipeline**, the **hybrid search step** (query understanding
> via a small LLM + vector/structured retrieval), and the **answer-generation step**
> (grounded answers with recipe citations) are implemented through a FastAPI.
> A minimal **web UI** (React) is included — see the [Web UI](#web-ui) section.

## Current features

- Streams and cleans `RAW_recipes.csv` (validation, title-casing, lowercased/deduped
  tags, lowercased ingredients, numbered instructions).
- Builds a compact "search document" per recipe (title + tags + ingredients + summary)
  for embedding.
- Generates **1536-dim embeddings** via OpenRouter (`openai/text-embedding-3-small`)
  with batching and retry/backoff on rate limits.
- Loads everything into a **normalized PostgreSQL schema** (no duplicated JSON/text
  columns) with foreign keys.
- Builds an **HNSW cosine index** on the embeddings for fast approximate nearest-neighbor
  search.
- Runs built-in **verification** (row/embedding counts, empty-field checks, and a sample
  hybrid query).

- Splits a messy natural-language query into structured filters (`max_minutes`,
  `required_tags`, `must_contain_ingredients`, `semantic_query`) via a small LLM (OpenRouter).
- Runs hybrid retrieval: hard constraints in SQL (time / tags / ingredients, all-AND) ranked
  by pgvector cosine similarity, with HNSW + exact-search fallback and a filter-relaxation ladder.
- Matches ingredients with alias expansion + word-boundary regex (so `feta` matches `feta cheese`).
- Exposes it all through a **FastAPI** query API (`POST /search`, `GET /health`).
- Generates **grounded answers with recipe citations** from the retrieved recipes via an LLM
  (OpenRouter), exposed through `POST /answer` (see below).

## Tech stack

| Component            | Choice                                             |
| -------------------- | -------------------------------------------------- |
| Language             | Python 3.11+ (developed on 3.13)                   |
| Database             | PostgreSQL 17 + pgvector (`pgvector/pgvector:pg17`)|
| Embeddings           | OpenRouter → `openai/text-embedding-3-small`       |
| DB driver            | psycopg 3 + `pgvector`                             |
| Package / tooling    | `uv` + `pyproject.toml`, ruff, mypy, pytest        |
| Local orchestration  | Docker Compose                                     |

## Data

Uses the **Food.com Recipes and Interactions** dataset. The data files are **not**
committed (they are large). Download them and place at least the following file into
`dataset/`:

```
dataset/RAW_recipes.csv
```

The other CSVs in `dataset/` (`PP_recipes.csv`, `interactions_*.csv`, `ingr_map.pkl`, …)
are part of the same dataset but are not required by the ingestion pipeline.

> Shuyang Li. (2019). *Food.com Recipes and Interactions* [Dataset]. Kaggle.
> https://doi.org/10.34740/KAGGLE/DSV/783630

## Project structure

```
.
├── .github/workflows/ci.yml   # GitHub Actions: lint, type-check, test
├── src/recipe_rag/
│   ├── __init__.py            # package metadata
│   ├── config.py              # constants + PostgreSQL URL helper
│   ├── clients.py             # OpenRouter client + embedding helpers
│   ├── ingest.py              # offline ingestion: CSV → embeddings → Postgres
│   ├── search.py              # search step: LLM query parsing + hybrid retrieval
│   ├── generate.py            # generation step: grounded answers + citations
│   └── api.py                 # FastAPI query API (POST /search, POST /answer, GET /health)
├── tests/                     # unit tests (no DB or API keys required)
├── frontend/                  # React (Vite + TypeScript) web UI — see "Web UI"
├── docker-compose.yml         # PostgreSQL + pgvector service
├── pyproject.toml             # project metadata, dependencies, tooling config
├── .env.example               # template for required environment variables
├── .env                       # local secrets/config (gitignored)
└── dataset/                   # source data (gitignored)
```

## Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) (package & environment manager)
- Docker + Docker Compose
- An [OpenRouter](https://openrouter.ai/) API key

## Setup

1. **Clone, install dependencies, and create a virtual environment**

   ```bash
   uv sync --all-groups
   ```

   This creates `.venv` and installs the project plus its development dependencies.

2. **Configure environment**

   ```bash
   cp .env.example .env
   # edit .env: set POSTGRES_* and OPENROUTER_API_KEY
   ```

3. **Start PostgreSQL + pgvector**

   ```bash
   docker compose up -d
   ```

   This starts PostgreSQL on `localhost:5432` with a persistent `postgres_data` volume.

## Environment variables

| Variable             | Required | Default                             | Description                                |
| -------------------- | -------- | ----------------------------------- | ------------------------------------------ |
| `POSTGRES_USER`      | yes      | `raguser`                           | Database user                              |
| `POSTGRES_PASSWORD`  | yes      | `local_dev_password`                | Database password                          |
| `POSTGRES_DB`        | yes      | `ragdb`                             | Database name                              |
| `POSTGRES_HOST`      | no       | `localhost`                         | Database host                              |
| `POSTGRES_PORT`      | no       | `5432`                              | Database port                              |
| `DATABASE_URL`       | no       | —                                   | Full connection URL (overrides the above)  |
| `OPENROUTER_API_KEY` | yes      | —                                   | API key for generating embeddings          |
| `QUERY_LLM_MODEL`    | no       | `deepseek/deepseek-v4.1-flash-1017` | Small LLM used for query understanding and answer generation |

## Running the ingestion

```bash
uv run recipe-rag-ingest
```

By default this ingests up to **10,000** valid recipes from `dataset/RAW_recipes.csv`.

### Options

| Flag           | Default                   | Description                            |
| -------------- | ------------------------- | -------------------------------------- |
| `--input`      | `dataset/RAW_recipes.csv` | Path to the source CSV                 |
| `--db-url`     | built from env            | PostgreSQL connection URL              |
| `--limit`      | `10000`                   | Max number of valid recipes to ingest  |
| `--batch-size` | `100`                     | Documents per embeddings API call      |

Example — a smaller run while iterating:

```bash
uv run recipe-rag-ingest --limit 2000 --batch-size 100
```

> **Note:** each run **drops and recreates** the database schema before loading, so it is
> safe (and intended) to re-run during development.

## Database schema

The ingestion writes a normalized schema (tags and ingredients are real rows, not JSON
strings), plus a convenience view that reconstructs the flat per-recipe shape:

- **`recipes`** — `id`, `title`, `minutes`, `instructions`, `search_document`,
  `embedding vector(1536)`.
- **`recipe_tags`** — `(recipe_id, tag)`, with an index on `tag`.
- **`recipe_ingredients`** — `(recipe_id, position, ingredient)`, with an index on
  `ingredient` (`position` preserves display order).
- **`recipe_full`** (view) — recipes with `tags` / `ingredients` re-aggregated as arrays.

Indexes: `recipes(minutes)`, `recipes` **HNSW** on `embedding` (cosine),
`recipe_tags(tag)`, `recipe_ingredients(ingredient)`.

## Hybrid retrieval (how it fits together)

Retrieval combines a **vector similarity** ranking with **exact structured filters**. For
example — "quick chickpea dishes, semantically close to 'crispy tangy mediterranean'":

```sql
SELECT r.title, r.minutes, r.embedding <=> $1 AS distance
FROM recipes r
WHERE r.minutes <= 30
  AND r.id IN (SELECT recipe_id FROM recipe_ingredients WHERE ingredient = 'chickpeas')
ORDER BY distance ASC
LIMIT 3;
```

The same pattern supports tag filters (`recipe_tags`), multiple ingredients, etc. This is
the foundation the retrieval API and web UI build on.

## Roadmap

- [x] Offline ingestion pipeline (CSV → cleaning → embeddings → Postgres/pgvector)
- [x] Normalized schema + HNSW vector index + verification
- [x] Retrieval layer (vector search + tag/ingredient/time filters)
- [x] Query API (FastAPI) exposing hybrid search
- [x] Generation step — grounded answers with recipe citations via an LLM (OpenRouter, API only)
- [x] Web UI — natural-language search/chat, filters, and recipe detail cards
- [ ] Evaluation & tuning (retrieval quality, reranking, embedding/model choices)

## Searching (query step)

The search step (`search.py` + `api.py`) turns a messy request into structured filters
with a small LLM, then retrieves with hybrid SQL + vector similarity:

```
"I have chickpeas and feta, want something bright and crispy under 25 mins, vegetarian"
  -> {"max_minutes": 25, "required_tags": ["vegetarian"],
      "must_contain_ingredients": ["chickpeas", "feta"],
      "semantic_query": "bright, zesty, crispy Mediterranean dish"}
  -> SQL: minutes <= 25 AND tag 'vegetarian' AND (chickpeas AND feta)
     ORDER BY embedding <=> query_vec LIMIT k
```


Options: `--db-url`, `--top-k` (default 10), `--model`.

**API**

```bash
uv run recipe-rag-api
# or: uv run uvicorn recipe_rag.api:app --reload

curl -s localhost:8000/search -H 'Content-Type: application/json' \
  -d '{"query": "something bright and crispy under 25 mins, vegetarian", "top_k": 5}'
```

Returns `{filters, results, relaxed}` where each result carries `title`, `minutes`,
`tags`, `ingredients`, `distance`, `similarity`, and an `instructions_snippet`.

**Answering (generation step)**

The answer step (`generate.py` + `POST /answer`) runs the same hybrid search, then feeds the
top recipes (full ingredients and instructions) to an LLM (same `QUERY_LLM_MODEL`) with strict
grounding rules. The model must answer **only from the retrieved recipes** and cite them
inline as `[1]`, `[2]`, … returning strict JSON `{answer, cited_ids}`.

```bash
curl -s localhost:8000/answer -H 'Content-Type: application/json' \
  -d '{"query": "something bright and crispy under 25 mins, vegetarian", "top_k": 5}'
```

Returns `{answer, sources, filters, relaxed}` where `sources` are the recipes actually cited
(`id`, `title`, `minutes`, `tags`, `ingredients`, `similarity`, `rank` — the recipe's citation
number, matching the `[n]` markers in the answer text). On a JSON parse failure the
raw reply is returned with an empty `sources` list instead of erroring.

**How it works**

1. **Query understanding** — a small LLM (default `deepseek/deepseek-v4.1-flash-1017`,
   override via `QUERY_LLM_MODEL`) emits strict JSON. The allowed `required_tags` are
   constrained to a curated list intersected with the tags actually present in
   `recipe_tags`, and a parse failure falls back to a pure vector query.
2. **Retrieval** — hard filters are applied in SQL (all required tags and all required
   ingredients must be present), ranked by `embedding <=> query_embedding`. It first uses
   the HNSW index (`hnsw.ef_search` = 400), retries with an exact scan if filtering
   prunes too many candidates, and if nothing matches relaxes filters in order
   (drop ingredients → drop tags → drop time → pure vector), flagging `relaxed: true`.
3. **Ingredient matching** — each required ingredient is expanded with a synonym map and
   singular/plural variants, then matched with exact equality or a word-boundary regex
   (`\m...\M`), so `feta` matches `feta cheese` without `egg` matching `eggplant`.

## Web UI

A minimal **React** (Vite + TypeScript) frontend lives in `frontend/`. It offers a
search box with two modes — **Answer** (grounded, cited answer via `POST /answer`)
and **Search** (ranked recipe hits via `POST /search`) — and keeps a running list of
your questions with the parsed filter chips, the markdown answer, and source cards
numbered to match the `[n]` citations.

The Vite dev server proxies `/api/*` to the backend, so no CORS setup is needed.

```bash
uv run recipe-rag-api                        # backend on 127.0.0.1:8000
cd frontend && npm install && npm run dev    # UI on http://localhost:5173
```

`npm run build` (in `frontend/`) type-checks and bundles a production build.

## Development

```bash
uv sync --all-groups            # install project + dev dependencies
uv run ruff check .             # lint
uv run ruff format .            # format
uv run mypy src                 # type-check
uv run pytest                   # run tests (no DB or API keys required)
uv run pre-commit run -a        # run all pre-commit hooks
```

CI (`.github/workflows/ci.yml`) runs lint, type-checking, and tests on Python 3.11–3.13.

## Notes

- Secrets live in `.env`, which is gitignored; use `.env.example` as the template.
- `dataset/` is gitignored because of file size.
- The unit tests in `tests/` cover the pure logic only and never touch the database,
  the network, or API keys.

## License

[MIT](LICENSE) © 2026 cnikas
