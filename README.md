# Recipe RAG

A hybrid **Retrieval-Augmented Generation (RAG)** application over the Food.com recipe
dataset. Recipes are cleaned, embedded, and stored in **PostgreSQL + pgvector** so they
can be retrieved with **semantic (vector) search combined with structured filters**
(cooking time, tags, ingredients). The end goal is a full RAG application with a
**web UI** for natural-language recipe search and grounded Q&A.

> **Status:** the offline **data ingestion pipeline** is implemented. The retrieval API,
> answer generation, and web UI are planned — see the [Roadmap](#roadmap).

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

## Tech stack

| Component        | Choice                                             |
| ---------------- | -------------------------------------------------- |
| Language         | Python 3 (developed on 3.13)                       |
| Database         | PostgreSQL 17 + pgvector (`pgvector/pgvector:pg17`)|
| Embeddings       | OpenRouter → `openai/text-embedding-3-small`       |
| DB driver        | psycopg 3 + `pgvector`                             |
| Local orchestration | Docker Compose                                  |

## Data

Uses the **Food.com Recipes and Interactions** dataset. The data files are **not**
committed (they are large). Download them and place at least the following file into
`dataset/`:

```
dataset/RAW_recipes.csv
```

The other CSVs in `dataset/` (`PP_recipes.csv`, `interactions_*.csv`, `ingr_map.pkl`, …)
are part of the same dataset but are not required by the ingestion pipeline.

## Project structure

```
.
├── docker-compose.yml   # PostgreSQL + pgvector service
├── ingest.py            # Offline ingestion: CSV -> embeddings -> Postgres
├── requirements.txt     # Python dependencies
├── .env.example         # Template for required environment variables
├── .env                 # Local secrets/config (gitignored)
└── dataset/             # Source data (gitignored)
```

## Prerequisites

- Python 3.11+
- Docker + Docker Compose
- An [OpenRouter](https://openrouter.ai/) API key

## Setup

1. **Clone and create a virtual environment**

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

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

| Variable             | Required | Default             | Description                                   |
| -------------------- | -------- | ------------------- | --------------------------------------------- |
| `POSTGRES_USER`      | yes      | `raguser`           | Database user                                 |
| `POSTGRES_PASSWORD`  | yes      | `local_dev_password`| Database password                             |
| `POSTGRES_DB`        | yes      | `ragdb`             | Database name                                 |
| `POSTGRES_HOST`      | no       | `localhost`         | Database host                                 |
| `POSTGRES_PORT`      | no       | `5432`              | Database port                                 |
| `DATABASE_URL`       | no       | —                   | Full connection URL (overrides the above)     |
| `OPENROUTER_API_KEY` | yes      | —                   | API key for generating embeddings             |

## Running the ingestion

```bash
python ingest.py
```

By default this ingests up to **10,000** valid recipes from `dataset/RAW_recipes.csv`.

### Options

| Flag           | Default                    | Description                              |
| -------------- | -------------------------- | ---------------------------------------- |
| `--input`      | `dataset/RAW_recipes.csv`  | Path to the source CSV                   |
| `--db-url`     | built from env             | PostgreSQL connection URL                |
| `--limit`      | `10000`                    | Max number of valid recipes to ingest    |
| `--batch-size` | `100`                      | Documents per embeddings API call        |

Example — a smaller run while iterating:

```bash
python ingest.py --limit 2000 --batch-size 100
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
the foundation the future retrieval API and web UI will build on.

## Roadmap

- [x] Offline ingestion pipeline (CSV → cleaning → embeddings → Postgres/pgvector)
- [x] Normalized schema + HNSW vector index + verification
- [ ] Retrieval layer (vector search + tag/ingredient/time filters)
- [ ] Query API (e.g. FastAPI) exposing hybrid search
- [ ] Generation step — grounded answers with recipe citations via an LLM (OpenRouter)
- [ ] Web UI — natural-language search/chat, filters, and recipe detail cards
- [ ] Evaluation & tuning (retrieval quality, reranking, embedding/model choices)

## Notes

- Secrets live in `.env`, which is gitignored; use `.env.example` as the template.
- `dataset/` is gitignored because of file size.
