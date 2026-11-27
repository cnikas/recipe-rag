"""Recipe Hybrid RAG — generation step.

Turns the retrieved recipes (from the search step) into a grounded, cited
natural-language answer via an LLM (OpenRouter). The answer cites the specific
recipes it draws from, and the LLM is instructed to answer strictly from the
provided context.

There is no CLI for this step by design — it is exposed through the FastAPI
``POST /answer`` endpoint (see ``api.py``).
"""

import os
from dataclasses import dataclass, field

import psycopg
from openai import OpenAI
from pgvector.psycopg import register_vector

from .clients import embed_query
from .config import DEFAULT_QUERY_MODEL, HNSW_EF_SEARCH, REFUSAL_MESSAGE
from .search import (
    RecipeHit,
    _call_chat,
    _extract_json,
    load_filterable_tags,
    parse_query,
    run_hybrid_search,
)

# Max characters of a recipe's instructions included in the answer prompt.
MAX_INSTRUCTION_CHARS = 2000

# Default number of recipes to retrieve as grounding context for an answer.
DEFAULT_ANSWER_TOP_K = 5

# Returned when the LLM produces no usable answer at all.
DEFAULT_EMPTY_ANSWER = "I couldn't generate an answer from the retrieved recipes."

ANSWER_SYSTEM_PROMPT = """You are a cooking assistant grounded strictly in a set of retrieved recipes.

Rules:
- Answer the user's question using ONLY the provided recipes below.
- Cite every factual claim with the recipe's [n] number, e.g. "[1]".
- If the provided recipes do not contain enough information to answer, say so plainly instead of guessing.
- Never invent ingredients, steps, quantities, or times that are not in the recipes.

Output ONLY a JSON object with exactly these keys:
{
  "answer": "<markdown text, citing recipes inline as [1], [2], ...>",
  "cited_ids": [<recipe IDs you actually cited, in order>]
}
The "answer" may span multiple paragraphs. Do not wrap the JSON in markdown fences."""


# ── Data types ───────────────────────────────────────────────────────────────


@dataclass
class RecipeContext:
    """Full grounding context for one recipe (unlike the truncated search hit)."""

    id: int
    title: str
    minutes: int
    tags: list[str] = field(default_factory=list)
    ingredients: list[str] = field(default_factory=list)
    instructions: str = ""


# ── Context fetching (DB, not LLM) ──────────────────────────────────────────


def fetch_recipe_context(conn, hits: list[RecipeHit]) -> list[RecipeContext]:
    """Pull full recipe content for the given hits, preserving retrieval order."""
    if not hits:
        return []
    ids = [h.id for h in hits]
    rows = conn.execute(
        "SELECT id, title, minutes, tags, ingredients, instructions "
        "FROM recipe_full WHERE id = ANY(%s)",
        (ids,),
    ).fetchall()
    by_id = {r[0]: r for r in rows}

    contexts: list[RecipeContext] = []
    for h in hits:
        m = by_id.get(h.id)
        if m is None:
            continue
        contexts.append(
            RecipeContext(
                id=m[0],
                title=m[1],
                minutes=m[2],
                tags=list(m[3]) if m[3] else [],
                ingredients=list(m[4]) if m[4] else [],
                instructions=m[5] or "",
            )
        )
    return contexts


# ── Prompt building (pure) ───────────────────────────────────────────────────


def _format_context(index: int, rec: RecipeContext) -> str:
    """Render one recipe as a numbered context block for the prompt."""
    lines = [f'[{index}] Recipe ID {rec.id} — "{rec.title}" ({rec.minutes} min)']
    if rec.tags:
        lines.append(f"Tags: {', '.join(rec.tags)}")
    if rec.ingredients:
        lines.append(f"Ingredients: {', '.join(rec.ingredients)}")
    instructions = rec.instructions
    if len(instructions) > MAX_INSTRUCTION_CHARS:
        instructions = instructions[:MAX_INSTRUCTION_CHARS].rstrip() + " …"
    lines.append(f"Instructions: {instructions}")
    return "\n".join(lines)


def build_answer_prompt(query: str, contexts: list[RecipeContext]) -> tuple[str, str]:
    """Build the (system, user) messages for the grounded answer call."""
    blocks = [f"Question: {query}", "", "Retrieved recipes:"]
    for i, rec in enumerate(contexts, start=1):
        blocks.append("")
        blocks.append(_format_context(i, rec))
    return ANSWER_SYSTEM_PROMPT, "\n".join(blocks)


# ── Citation validation ──────────────────────────────────────────────────────


def _clean_cited_ids(value, valid_ids: set[int]) -> list[int]:
    """Validate the LLM's cited_ids: ints (or numeric strings) in *valid_ids*, deduped."""
    if not isinstance(value, list):
        return []
    out: list[int] = []
    seen: set[int] = set()
    for item in value:
        if isinstance(item, bool):
            continue
        if isinstance(item, int):
            rid = item
        elif isinstance(item, str) and item.strip().lstrip("-").isdigit():
            rid = int(item.strip())
        else:
            continue
        if rid in valid_ids and rid not in seen:
            seen.add(rid)
            out.append(rid)
    return out


def _select_cited(hits: list[RecipeHit], cited_ids: list[int]) -> list[RecipeHit]:
    """Return the hits actually cited; fall back to all hits when none could be determined."""
    if cited_ids:
        cited = set(cited_ids)
        return [h for h in hits if h.id in cited]
    return list(hits)


def _cited_ranks(hits: list[RecipeHit], cited: list[RecipeHit]) -> list[int]:
    """1-based rank of each cited hit within the full retrieved list.

    The answer prompt numbers recipes by retrieval order ([1], [2], ...), so this
    maps each returned source back to the citation number used in the answer text.
    """
    rank_by_id = {h.id: rank for rank, h in enumerate(hits, start=1)}
    return [rank_by_id[h.id] for h in cited]


# ── Generation ───────────────────────────────────────────────────────────────


def generate_answer(
    client: OpenAI,
    model: str,
    query: str,
    contexts: list[RecipeContext],
) -> tuple[str, list[int]]:
    """Generate a grounded, cited answer. Returns (answer_text, cited_ids).

    Retries once on a JSON parse failure, then falls back to the raw reply
    (with no citations) rather than erroring.
    """
    system, user = build_answer_prompt(query, contexts)
    valid_ids = {c.id for c in contexts}

    last_raw = ""
    for _ in range(2):
        last_raw = _call_chat(client, model, system, user)
        data = _extract_json(last_raw)
        if data is None:
            continue
        answer = data.get("answer")
        if isinstance(answer, str) and answer.strip():
            return answer.strip(), _clean_cited_ids(data.get("cited_ids"), valid_ids)

    return last_raw or DEFAULT_EMPTY_ANSWER, []


# ── Orchestrator ─────────────────────────────────────────────────────────────


def answer(client: OpenAI, db_url: str, query: str, top_k: int = DEFAULT_ANSWER_TOP_K) -> dict:
    """End-to-end: parse -> embed -> retrieve -> generate a cited answer."""
    model = os.environ.get("QUERY_LLM_MODEL", DEFAULT_QUERY_MODEL)
    conn = psycopg.connect(db_url)
    register_vector(conn)
    conn.execute(f"SET hnsw.ef_search = {HNSW_EF_SEARCH}")
    try:
        filterable_tags = load_filterable_tags(conn)
        filters = parse_query(client, query, filterable_tags)

        if not filters.relevant:
            return {
                "answer": REFUSAL_MESSAGE,
                "sources": [],
                "filters": filters,
                "relaxed": False,
                "refused": True,
            }

        query_vec = embed_query(client, filters.semantic_query)
        hits, relaxed = run_hybrid_search(conn, filters, query_vec, top_k)

        if not hits:
            return {
                "answer": "I couldn't find any recipes matching your request.",
                "sources": [],
                "filters": filters,
                "relaxed": relaxed,
                "refused": False,
            }

        contexts = fetch_recipe_context(conn, hits)
        answer_text, cited_ids = generate_answer(client, model, query, contexts)
        cited = _select_cited(hits, cited_ids)
        return {
            "answer": answer_text,
            "sources": cited,
            "ranks": _cited_ranks(hits, cited),
            "filters": filters,
            "relaxed": relaxed,
            "refused": False,
        }
    finally:
        conn.close()
