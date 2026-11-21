#!/usr/bin/env python3
"""FastAPI query API for the Recipe Hybrid RAG search step."""

import os

import psycopg
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pgvector.psycopg import register_vector
from pydantic import BaseModel

import search as sr

load_dotenv()

app = FastAPI(title="Recipe RAG Search", version="0.1.0")

_client = None
_db_url = None


# ── Lazy resources ───────────────────────────────────────────────────────────


def get_client():
    global _client
    if _client is None:
        _client = sr.create_client()
    return _client


def get_db_url() -> str:
    global _db_url
    if _db_url is None:
        _db_url = sr.default_db_url()
    return _db_url


# ── Models ───────────────────────────────────────────────────────────────────


class SearchRequest(BaseModel):
    query: str
    top_k: int = 10
    model: str | None = None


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


# ── Endpoints ────────────────────────────────────────────────────────────────


@app.post("/search", response_model=SearchResponse)
def search_endpoint(req: SearchRequest):
    try:
        client = get_client()
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    conn = psycopg.connect(get_db_url())
    register_vector(conn)
    conn.execute(f"SET hnsw.ef_search = {sr.HNSW_EF_SEARCH}")
    try:
        filterable_tags = sr.load_filterable_tags(conn)
        filters = sr.parse_query(client, req.query, filterable_tags, req.model)
        query_vec = sr.embed_query(client, filters.semantic_query)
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


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=True)
