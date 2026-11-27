#!/usr/bin/env python3
"""FastAPI query API for the Recipe Hybrid RAG search step."""

from functools import lru_cache

import psycopg
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from openai import OpenAI
from pgvector.psycopg import register_vector
from pydantic import BaseModel, Field

from . import __version__
from . import generate as gen
from . import search as sr
from .clients import create_client, embed_query
from .config import HNSW_EF_SEARCH, MAX_QUERY_LENGTH, REFUSAL_MESSAGE, default_db_url

load_dotenv()

app = FastAPI(title="Recipe RAG", version=__version__)


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    return create_client()


@lru_cache(maxsize=1)
def get_db_url() -> str:
    return default_db_url()


# ── Models ───────────────────────────────────────────────────────────────────


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=MAX_QUERY_LENGTH)
    top_k: int = Field(10, ge=1, le=20)


class FiltersOut(BaseModel):
    max_minutes: int | None = None
    required_tags: list[str] = []
    must_contain_ingredients: list[str] = []
    semantic_query: str = ""


class Hit(BaseModel):
    id: int
    title: str
    minutes: int
    tags: list[str]
    ingredients: list[str]
    distance: float
    similarity: float
    instructions_snippet: str


class SearchResponse(BaseModel):
    filters: FiltersOut
    results: list[Hit]
    relaxed: bool
    refused: bool = False
    message: str = ""


class AnswerRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=MAX_QUERY_LENGTH)
    top_k: int = Field(5, ge=1, le=20)


class Source(BaseModel):
    id: int
    title: str
    minutes: int
    tags: list[str]
    ingredients: list[str]
    similarity: float
    rank: int | None = None  # 1-based position in the retrieved set; matches [n] citations


class AnswerResponse(BaseModel):
    answer: str
    sources: list[Source]
    filters: FiltersOut
    relaxed: bool
    refused: bool = False
    message: str = ""


class RecipeOut(BaseModel):
    """Full recipe by id — everything stored, including the numbered steps."""

    id: int
    title: str
    minutes: int
    tags: list[str]
    ingredients: list[str]
    instructions: str


# ── Endpoints ────────────────────────────────────────────────────────────────


@app.post("/search", response_model=SearchResponse)
def search_endpoint(req: SearchRequest):
    try:
        client = get_client()
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    conn = psycopg.connect(get_db_url())
    register_vector(conn)
    conn.execute(f"SET hnsw.ef_search = {HNSW_EF_SEARCH}")
    try:
        filterable_tags = sr.load_filterable_tags(conn)
        filters = sr.parse_query(client, req.query, filterable_tags)
        if not filters.relevant:
            return SearchResponse(
                filters=FiltersOut(
                    max_minutes=filters.max_minutes,
                    required_tags=filters.required_tags,
                    must_contain_ingredients=filters.must_contain_ingredients,
                    semantic_query=filters.semantic_query,
                ),
                results=[],
                relaxed=False,
                refused=True,
                message=REFUSAL_MESSAGE,
            )
        query_vec = embed_query(client, filters.semantic_query)
        hits, relaxed = sr.run_hybrid_search(conn, filters, query_vec, req.top_k)

        return SearchResponse(
            filters=FiltersOut(
                max_minutes=filters.max_minutes,
                required_tags=filters.required_tags,
                must_contain_ingredients=filters.must_contain_ingredients,
                semantic_query=filters.semantic_query,
            ),
            results=[
                Hit(
                    id=h.id,
                    title=h.title,
                    minutes=h.minutes,
                    tags=h.tags,
                    ingredients=h.ingredients,
                    distance=h.distance,
                    similarity=h.similarity,
                    instructions_snippet=h.instructions_snippet,
                )
                for h in hits
            ],
            relaxed=relaxed,
        )
    finally:
        conn.close()


@app.post("/answer", response_model=AnswerResponse)
def answer_endpoint(req: AnswerRequest):
    try:
        client = get_client()
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    result = gen.answer(client, get_db_url(), req.query, req.top_k)
    ranks = result.get("ranks", [])
    return AnswerResponse(
        answer=result["answer"],
        refused=result.get("refused", False),
        message=REFUSAL_MESSAGE if result.get("refused") else "",
        sources=[
            Source(
                id=h.id,
                title=h.title,
                minutes=h.minutes,
                tags=h.tags,
                ingredients=h.ingredients,
                similarity=h.similarity,
                rank=ranks[i] if i < len(ranks) else None,
            )
            for i, h in enumerate(result["sources"])
        ],
        filters=FiltersOut(
            max_minutes=result["filters"].max_minutes,
            required_tags=result["filters"].required_tags,
            must_contain_ingredients=result["filters"].must_contain_ingredients,
            semantic_query=result["filters"].semantic_query,
        ),
        relaxed=result["relaxed"],
    )


@app.get("/recipes/{recipe_id}", response_model=RecipeOut)
def recipe_endpoint(recipe_id: int):
    """Full recipe by id — backs the frontend's "view full recipe" click."""
    conn = psycopg.connect(get_db_url())
    try:
        row = conn.execute(
            "SELECT id, title, minutes, tags, ingredients, instructions "
            "FROM recipe_full WHERE id = %s",
            (recipe_id,),
        ).fetchone()
    finally:
        conn.close()

    if row is None:
        raise HTTPException(status_code=404, detail=f"Recipe {recipe_id} not found.")

    return RecipeOut(
        id=row[0],
        title=row[1],
        minutes=row[2],
        tags=list(row[3]) if row[3] else [],
        ingredients=list(row[4]) if row[4] else [],
        instructions=row[5] or "",
    )


@app.get("/health")
def health():
    checks = {}
    try:
        get_client()
        checks["llm"] = "ok"
    except Exception as exc:  # noqa: BLE001
        checks["llm"] = f"error: {exc}"

    try:
        conn = psycopg.connect(get_db_url())
        conn.execute("SELECT 1")
        conn.close()
        checks["db"] = "ok"
    except Exception as exc:  # noqa: BLE001
        checks["db"] = f"error: {exc}"

    status = "ok" if all(v == "ok" for v in checks.values()) else "degraded"
    return {"status": status, "checks": checks}


def main() -> None:
    import uvicorn

    uvicorn.run("recipe_rag.api:app", host="127.0.0.1", port=8000, reload=True)


if __name__ == "__main__":
    main()
