#!/usr/bin/env python3
"""Recipe Hybrid RAG — offline build & ingestion pipeline.

Reads ``dataset/RAW_recipes.csv``, normalizes metadata, generates embeddings via
OpenRouter (``openai/text-embedding-3-small``), and persists everything into
PostgreSQL with pgvector for cosine vector search.
"""

import argparse
import ast
import csv
import logging
import sys

import numpy as np
import psycopg
from dotenv import load_dotenv
from openai import OpenAI
from pgvector.psycopg import register_vector

from .clients import create_client, embed_batch
from .config import EMBEDDING_DIMS, default_db_url

logger = logging.getLogger(__name__)


# ── CLI ──────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Ingest recipes into a hybrid RAG PostgreSQL database (pgvector)."
    )
    p.add_argument(
        "--input",
        default="dataset/RAW_recipes.csv",
        help="Path to source dataset CSV (default: dataset/RAW_recipes.csv)",
    )
    p.add_argument(
        "--db-url",
        default=default_db_url(),
        help=(
            "PostgreSQL connection URL. Defaults to $DATABASE_URL, or is built from "
            "POSTGRES_HOST/PORT/DB/USER/PASSWORD env vars."
        ),
    )
    p.add_argument(
        "--limit",
        type=int,
        default=10000,
        help="Max number of valid recipes to ingest (default: 10000)",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="Documents per embeddings API call (default: 100)",
    )
    return p.parse_args()


# ── Row cleaning ─────────────────────────────────────────────────────────────


def safe_literal_eval(raw: str, default):
    """Parse a Python literal list string, returning *default* on failure."""
    if not raw or not raw.strip():
        return default
    try:
        return ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return default


def is_valid_row(row: dict) -> bool:
    """Quick reject for rows with missing critical fields."""
    if not row.get("name", "").strip():
        return False
    if not row.get("ingredients", "").strip():
        return False
    if not row.get("steps", "").strip():
        return False
    # minutes: must be a parsable positive int <= 1440
    try:
        mins = int(row.get("minutes", 0))
    except (ValueError, TypeError):
        return False
    return not (mins <= 0 or mins > 1440)


def clean_row(row: dict) -> dict:
    """Parse and normalize a single valid row into the ingest-ready shape."""
    rid = int(row["id"])
    title = row["name"].strip()
    # Some titles are ALL CAPS or mixed — title-case for display.
    title = title.title()

    minutes = int(row["minutes"])

    tags_raw = safe_literal_eval(row.get("tags", ""), [])
    tags = sorted({t.strip().lower() for t in tags_raw if t.strip()})

    ingredients_raw = safe_literal_eval(row.get("ingredients", ""), [])
    ingredients = [i.strip().lower() for i in ingredients_raw if i.strip()]

    steps_raw = safe_literal_eval(row.get("steps", ""), [])
    steps = [s.strip() for s in steps_raw if s.strip()]

    description = (row.get("description") or "").strip()

    return {
        "id": rid,
        "title": title,
        "minutes": minutes,
        "tags": tags,
        "ingredients": ingredients,
        "steps": steps,
        "description": description,
    }


# ── Load rows ────────────────────────────────────────────────────────────────


def load_rows(input_path: str, limit: int) -> list[dict]:
    """Stream the CSV, validate, clean, and return up to *limit* rows."""
    rows = []
    scanned = 0
    logger.info("Loading %s ...", input_path)
    with open(input_path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for raw in reader:
            scanned += 1
            if not is_valid_row(raw):
                continue
            rows.append(clean_row(raw))
            if len(rows) >= limit:
                break
            if scanned % 50000 == 0:
                logger.info("  ... scanned %s rows, kept %s", f"{scanned:,}", f"{len(rows):,}")
    logger.info("Loaded %s valid rows (scanned %s total rows).", f"{len(rows):,}", f"{scanned:,}")
    return rows


# ── Build search documents ───────────────────────────────────────────────────


def build_search_doc(rec: dict) -> str:
    """Assemble a ~60-100 token sensory summary for embedding."""
    parts = [f"Title: {rec['title']}"]
    if rec["tags"]:
        parts.append(f"Tags: {', '.join(rec['tags'])}")
    if rec["ingredients"]:
        parts.append(f"Ingredients: {', '.join(rec['ingredients'])}")
    # Summary: prefer description; fall back to first 2 steps.
    if rec["description"]:
        parts.append(f"Summary: {rec['description']}")
    else:
        first_steps = " ".join(rec["steps"][:2])
        parts.append(f"Summary: {first_steps}")
    return "\n".join(parts)


# ── Embeddings via OpenRouter ────────────────────────────────────────────────


def generate_embeddings(
    client: OpenAI,
    documents: list[str],
    batch_size: int,
) -> list[np.ndarray]:
    """Generate all embeddings in batches. Returns list of float32 numpy arrays."""
    embeddings: list[np.ndarray] = []
    total_batches = (len(documents) + batch_size - 1) // batch_size
    for batch_idx in range(total_batches):
        start = batch_idx * batch_size
        end = min(start + batch_size, len(documents))
        batch = documents[start:end]
        logger.info(
            "  Embedding batch %s/%s (%s docs)...", batch_idx + 1, total_batches, len(batch)
        )
        batch_embs = embed_batch(client, batch)
        for emb in batch_embs:
            embeddings.append(np.array(emb, dtype=np.float32))
    return embeddings


# ── Database write ───────────────────────────────────────────────────────────


def create_schema(conn) -> None:
    """Create the pgvector extension and (re)create the normalized schema."""
    # Must happen before any table uses the vector type.
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")

    # Rebuild from scratch on each run. Drop in dependency order: the view
    # depends on all three tables, and the child tables reference recipes.
    conn.execute("DROP VIEW IF EXISTS recipe_full")
    conn.execute("DROP TABLE IF EXISTS recipe_ingredients")
    conn.execute("DROP TABLE IF EXISTS recipe_tags")
    conn.execute("DROP TABLE IF EXISTS recipes")

    conn.execute(
        """
        CREATE TABLE recipes (
            id              INTEGER PRIMARY KEY,
            title           TEXT NOT NULL,
            minutes         INTEGER NOT NULL,
            instructions    TEXT NOT NULL,
            search_document TEXT NOT NULL,
            embedding       vector(1536) NOT NULL
        )
        """
    )
    conn.execute("CREATE INDEX idx_recipes_minutes ON recipes (minutes)")

    conn.execute(
        """
        CREATE TABLE recipe_tags (
            recipe_id INTEGER NOT NULL REFERENCES recipes(id) ON DELETE CASCADE,
            tag       TEXT NOT NULL,
            PRIMARY KEY (recipe_id, tag)
        )
        """
    )
    conn.execute("CREATE INDEX idx_recipe_tags_tag ON recipe_tags (tag)")

    conn.execute(
        """
        CREATE TABLE recipe_ingredients (
            recipe_id  INTEGER NOT NULL REFERENCES recipes(id) ON DELETE CASCADE,
            position   INTEGER NOT NULL,
            ingredient TEXT NOT NULL,
            PRIMARY KEY (recipe_id, position)
        )
        """
    )
    conn.execute(
        "CREATE INDEX idx_recipe_ingredients_ingredient ON recipe_ingredients (ingredient)"
    )

    conn.execute(
        """
        CREATE VIEW recipe_full AS
        SELECT r.*,
               (SELECT array_agg(tag ORDER BY tag)
                  FROM recipe_tags t WHERE t.recipe_id = r.id) AS tags,
               (SELECT array_agg(ingredient ORDER BY position)
                  FROM recipe_ingredients i WHERE i.recipe_id = r.id) AS ingredients
        FROM recipes r
        """
    )


def write_database(
    db_url: str,
    rows: list[dict],
    documents: list[str],
    embeddings: list[np.ndarray],
) -> None:
    """Write all data into PostgreSQL with pgvector."""
    logger.info("Writing %s rows to PostgreSQL ...", f"{len(rows):,}")

    conn = psycopg.connect(db_url)

    try:
        # 1. Create extension + table (extension must exist before the table
        #    can use the vector type).
        create_schema(conn)
        conn.commit()

        # 2. Register the vector <-> numpy adapter now that the extension exists.
        register_vector(conn)

        # 3. Bulk insert into the normalized tables.
        with conn.cursor() as cur:
            recipe_params = []
            tag_params = []
            ingredient_params = []

            for rec, doc, emb in zip(rows, documents, embeddings, strict=False):
                # Numbered instructions.
                instructions = ""
                if rec["steps"]:
                    numbered = [f"{j + 1}. {s}" for j, s in enumerate(rec["steps"])]
                    instructions = "\n".join(numbered)

                recipe_params.append(
                    (
                        rec["id"],
                        rec["title"],
                        rec["minutes"],
                        instructions,
                        doc,
                        emb,
                    )
                )

                for tag in rec["tags"]:
                    tag_params.append((rec["id"], tag))

                for position, ingredient in enumerate(rec["ingredients"]):
                    ingredient_params.append((rec["id"], position, ingredient))

            cur.executemany(
                """INSERT INTO recipes (id, title, minutes, instructions,
                   search_document, embedding)
                   VALUES (%s, %s, %s, %s, %s, %s)""",
                recipe_params,
            )
            cur.executemany(
                "INSERT INTO recipe_tags (recipe_id, tag) VALUES (%s, %s)",
                tag_params,
            )
            cur.executemany(
                """INSERT INTO recipe_ingredients (recipe_id, position, ingredient)
                   VALUES (%s, %s, %s)""",
                ingredient_params,
            )
        conn.commit()
        logger.info("Committed %s rows.", f"{len(rows):,}")

        # 4. Build the vector index after bulk load for best performance.
        conn.execute(
            "CREATE INDEX idx_recipes_embedding ON recipes USING hnsw (embedding vector_cosine_ops)"
        )
        conn.commit()
        logger.info("Built HNSW cosine index on embedding.")
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ── Verification ─────────────────────────────────────────────────────────────


def verify(db_url: str, expected_count: int, client: OpenAI) -> bool:
    """Run smoke checks: row parity, null checks, sample hybrid query."""
    conn = psycopg.connect(db_url)
    register_vector(conn)
    ok = True

    # 1. Row count parity
    recipes_row = conn.execute("SELECT COUNT(*) FROM recipes").fetchone()
    recipe_count = recipes_row[0] if recipes_row is not None else 0
    vec_row = conn.execute("SELECT COUNT(*) FROM recipes WHERE embedding IS NOT NULL").fetchone()
    vec_count = vec_row[0] if vec_row is not None else 0
    logger.info("Row counts — recipes: %s, embeddings: %s", recipe_count, vec_count)
    if recipe_count != vec_count:
        logger.error("FAIL: row count mismatch!")
        ok = False
    elif recipe_count != expected_count:
        logger.warning("WARN: expected %s rows, got %s", expected_count, recipe_count)
    else:
        logger.info("OK: counts match.")

    # 2. Null / empty check
    bad_row = conn.execute(
        """SELECT COUNT(*) FROM recipes r
           WHERE NOT EXISTS (
               SELECT 1 FROM recipe_ingredients ri WHERE ri.recipe_id = r.id
           ) OR r.minutes <= 0"""
    ).fetchone()
    bad = bad_row[0] if bad_row is not None else 0
    if bad > 0:
        logger.error("FAIL: %s rows with empty ingredients or invalid minutes.", bad)
        ok = False
    else:
        logger.info("OK: no rows with empty ingredients or invalid minutes.")

    # 3. Sample hybrid query
    logger.info(
        "Sample hybrid query: minutes <= 30, ingredient 'chickpeas', "
        "vector 'crispy tangy mediterranean'"
    )
    query_emb = embed_batch(client, ["crispy tangy mediterranean"])[0]
    query_vec = np.array(query_emb, dtype=np.float32)

    results = conn.execute(
        """
        SELECT r.title, r.minutes, r.embedding <=> %s AS distance
        FROM recipes r
        WHERE r.minutes <= 30
          AND r.id IN (SELECT recipe_id FROM recipe_ingredients WHERE ingredient = 'chickpeas')
        ORDER BY distance ASC
        LIMIT 3
        """,
        (query_vec,),
    ).fetchall()

    if results:
        logger.info("Top 3 results:")
        for title, mins, dist in results:
            logger.info("    %r  |  %s min  |  cosine distance = %.4f", title, mins, dist)
    else:
        logger.info("No results returned (may be fine if no chickpeas recipes <= 30 min).")

    conn.close()
    return ok


# ── Main ─────────────────────────────────────────────────────────────────────


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    load_dotenv()
    args = parse_args()
    logger.info("Ingesting up to %s recipes from %s", f"{args.limit:,}", args.input)
    logger.info("Database: %s, batch size: %s", args.db_url, args.batch_size)

    # 1. Load & clean
    rows = load_rows(args.input, args.limit)
    if not rows:
        logger.error("No valid rows found. Exiting.")
        sys.exit(1)

    # 2. Build search documents
    logger.info("Building search documents...")
    documents = [build_search_doc(r) for r in rows]
    logger.info(
        "  Built %s documents (sample length: ~%s tokens)",
        f"{len(documents):,}",
        len(documents[0].split()),
    )

    # 3. Generate embeddings
    logger.info("Generating embeddings via OpenRouter...")
    try:
        client = create_client()
    except RuntimeError as exc:
        logger.error("%s", exc)
        sys.exit(1)
    embeddings = generate_embeddings(client, documents, args.batch_size)
    logger.info("  Generated %s embeddings (%s-dim).", f"{len(embeddings):,}", EMBEDDING_DIMS)

    # 4. Write database
    write_database(args.db_url, rows, documents, embeddings)

    # 5. Verify
    verify(args.db_url, len(rows), client)


if __name__ == "__main__":
    main()
