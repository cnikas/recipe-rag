#!/usr/bin/env python3
"""
Recipe Hybrid RAG — Search step.

Turns a messy natural-language query into structured filters via a small LLM,
then performs hybrid retrieval: hard constraints (time / tags / ingredients) in
SQL, ranked by pgvector cosine similarity against the recipe embeddings.

Usage:
    python search.py "I have chickpeas and feta, want something bright and crispy under 25 mins, vegetarian"
"""

import argparse
import json
import os
import re
from dataclasses import dataclass, field, replace

import numpy as np
import psycopg
from dotenv import load_dotenv
from openai import OpenAI
from pgvector.psycopg import register_vector

from ingest import default_db_url, embed_batch

# ── Constants ────────────────────────────────────────────────────────────────

EMBEDDING_MODEL = "openai/text-embedding-3-small"  # must match ingestion
DEFAULT_QUERY_MODEL = "openai/gpt-4o-mini"
HNSW_EF_SEARCH = 400

# Curated set of *filterable* tags the query LLM is allowed to emit. At runtime
# we intersect this with the tags actually present in `recipe_tags` so the model
# is never offered a tag that does not exist in the data.
FILTERABLE_TAGS = [
    # dietary
    "vegetarian", "vegan", "gluten-free", "dairy-free", "egg-free", "nut-free",
    "healthy", "high-protein", "high-fiber", "low-fat", "low-carb",
    "low-calorie", "low-sodium", "low-cholesterol", "low-saturated-fat",
    "low-protein",
    # time / effort
    "15-minutes-or-less", "30-minutes-or-less", "60-minutes-or-less",
    "4-hours-or-less", "5-ingredients-or-less", "3-steps-or-less",
    "weeknight", "easy", "beginner-cook", "one-dish-meal",
    # taste / mood / audience
    "spicy", "sweet", "savory", "comfort-food", "kid-friendly",
    "inexpensive", "for-1-or-2",
]

# Curated alias map for common ingredient synonyms (keyed by lowercased term).
INGREDIENT_ALIASES = {
    "chickpea": {"garbanzo", "garbanzo beans"},
    "chickpeas": {"garbanzo", "garbanzo beans", "chickpea"},
    "garbanzo": {"chickpea", "chickpeas"},
    "garbanzo beans": {"chickpea", "chickpeas"},
    "feta": {"feta cheese"},
    "feta cheese": {"feta"},
    "cilantro": {"coriander", "coriander leaves"},
    "coriander": {"cilantro"},
    "zucchini": {"courgette"},
    "courgette": {"zucchini"},
    "eggplant": {"aubergine"},
    "aubergine": {"eggplant"},
    "bell pepper": {"capsicum"},
    "capsicum": {"bell pepper", "bell peppers"},
    "scallion": {"green onion", "green onions", "spring onion"},
    "green onion": {"scallion", "scallions", "spring onion"},
    "spring onion": {"scallion", "scallions", "green onion", "green onions"},
}

SYSTEM_PROMPT = """You convert a natural-language recipe request into strict JSON search filters.

Output ONLY a JSON object with exactly these keys:
{
  "max_minutes": <integer or null>,
  "required_tags": [<string>, ...],
  "must_contain_ingredients": [<string>, ...],
  "semantic_query": <string>
}

Rules:
- "max_minutes": the cooking-time cap in minutes as an integer, or null if no time is mentioned. Round up. "under 25 mins" -> 25.
- "required_tags": pick ONLY from this exact list, lowercase: __FILTERABLE_TAGS__
  Include a tag only when the user clearly implies it (e.g. "vegetarian"). Otherwise [].
- "must_contain_ingredients": ingredients the user says they HAVE or WANT in the dish. Lowercase, base/singular form, no amounts or adjectives ("some feta cheese" -> "feta"). Use [] if none.
- "semantic_query": ONE concise sentence describing the desired flavor, texture, mood, or cuisine — WITHOUT repeating the hard constraints already captured above.
- Be literal. Never invent values. Prefer [] or null when unsure.

Example input: "I have chickpeas and feta, want something bright and crispy under 25 mins, vegetarian"
Example output:
{"max_minutes": 25, "required_tags": ["vegetarian"], "must_contain_ingredients": ["chickpeas", "feta"], "semantic_query": "bright, zesty, crispy Mediterranean dish"}"""


# ── Data types ───────────────────────────────────────────────────────────────


@dataclass
class SearchFilters:
    max_minutes: int | None = None
    required_tags: list[str] = field(default_factory=list)
    must_contain_ingredients: list[str] = field(default_factory=list)
    semantic_query: str = ""


@dataclass
class RecipeHit:
    id: int
    title: str
    minutes: int
    tags: list[str]
    ingredients: list[str]
    distance: float
    instructions_snippet: str

    @property
    def similarity(self) -> float:
        return 1.0 - self.distance


# ── Client ───────────────────────────────────────────────────────────────────


def create_client() -> OpenAI:
    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY environment variable is not set. "
            "export OPENROUTER_API_KEY='sk-or-v1-...'"
        )
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)


# ── Query understanding (small LLM) ──────────────────────────────────────────


def _call_chat(client: OpenAI, model: str, system: str, user: str) -> str:
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0,
    )
    return (resp.choices[0].message.content or "").strip()


def _extract_json(raw: str) -> dict | None:
    """Best-effort extraction of a JSON object from an LLM reply."""
    if not raw:
        return None
    text = raw.strip()
    # strip markdown fences, possibly with a language tag
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None


def _clean_string_list(value) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    out, seen = [], set()
    for item in value:
        if isinstance(item, str):
            s = item.strip().lower()
            if s and s not in seen:
                seen.add(s)
                out.append(s)
    return out


def _validate_filters(data: dict, filterable_tags: list[str]) -> SearchFilters:
    tag_set = set(filterable_tags)

    max_minutes = data.get("max_minutes")
    if isinstance(max_minutes, bool) or not isinstance(max_minutes, (int, float)):
        max_minutes = None
    else:
        max_minutes = int(max_minutes)
        if max_minutes <= 0 or max_minutes > 1440:
            max_minutes = None

    tags = [t for t in _clean_string_list(data.get("required_tags")) if t in tag_set]
    ingredients = _clean_string_list(data.get("must_contain_ingredients"))
    semantic_query = data.get("semantic_query")
    if not isinstance(semantic_query, str):
        semantic_query = ""

    return SearchFilters(
        max_minutes=max_minutes,
        required_tags=tags,
        must_contain_ingredients=ingredients,
        semantic_query=semantic_query.strip(),
    )


def parse_query(
    client: OpenAI,
    text: str,
    filterable_tags: list[str],
    model: str | None = None,
) -> SearchFilters:
    """Split a messy sentence into structured filters via a small LLM.

    Falls back to a pure vector query (semantic_query = raw text) on any failure.
    """
    model = model or os.environ.get("QUERY_LLM_MODEL", DEFAULT_QUERY_MODEL)
    system = SYSTEM_PROMPT.replace("__FILTERABLE_TAGS__", ", ".join(filterable_tags))

    for _ in range(2):
        raw = _call_chat(client, model, system, text)
        data = _extract_json(raw)
        if data is not None:
            filters = _validate_filters(data, filterable_tags)
            if not filters.semantic_query:
                filters.semantic_query = text.strip()
            return filters

    # Fallback: treat the whole utterance as the semantic query.
    return SearchFilters(semantic_query=text.strip())


# ── Ingredient matching ──────────────────────────────────────────────────────

_REGEX_SPECIAL = set(r".+*?()[]{}^$|") | {"\\"}


def _escape_regex(s: str) -> str:
    return "".join(("\\" + c) if c in _REGEX_SPECIAL else c for c in s)


def _variants(term: str) -> set[str]:
    """Naive singular/plural forms so 'chickpea' matches 'chickpeas' etc."""
    v = {term}
    if term.endswith("ies") and len(term) > 3:
        v.add(term[:-3] + "y")
    if term.endswith("s") and not term.endswith("ss") and len(term) > 1:
        v.add(term[:-1])
    if not term.endswith("s"):
        v.add(term + "s")
    if term.endswith("o"):
        v.add(term + "es")
    return v


def ingredient_match_terms(ingredient: str) -> tuple[list[str], list[str]]:
    """Expand one required ingredient into (exact_terms, word_boundary_patterns)."""
    term = ingredient.strip().lower()
    terms = set(_variants(term)) | INGREDIENT_ALIASES.get(term, set())
    for t in list(terms):
        terms |= _variants(t)
    exact = sorted(terms)
    patterns = [r"\m" + _escape_regex(t) + r"\M" for t in exact]
    return exact, patterns


# ── Hybrid SQL retrieval ─────────────────────────────────────────────────────


def _relaxation_sequence(filters: SearchFilters):
    """Progressively weaker filters; the last yielded is always pure vector."""
    f = filters
    if f.must_contain_ingredients:
        f = replace(f, must_contain_ingredients=[])
        yield f
    if f.required_tags:
        f = replace(f, required_tags=[])
        yield f
    if f.max_minutes is not None:
        f = replace(f, max_minutes=None)
        yield f
    pure = SearchFilters(semantic_query=filters.semantic_query)
    if f != pure:  # avoid a duplicate pure-vector yield
        yield pure


def _build_query(filters: SearchFilters, top_k: int) -> tuple[str, dict]:
    clauses, params = [], {}
    counter = 0

    def p() -> str:
        nonlocal counter
        counter += 1
        return f"p{counter}"

    if filters.max_minutes is not None:
        params[(name := p())] = filters.max_minutes
        clauses.append(f"r.minutes <= %({name})s")

    if filters.required_tags:
        params[(name := p())] = filters.required_tags
        params[(n_name := p())] = len(filters.required_tags)
        clauses.append(
            f"r.id IN (SELECT rt.recipe_id FROM recipe_tags rt "
            f"WHERE rt.tag = ANY(%({name})s) "
            f"GROUP BY rt.recipe_id HAVING COUNT(DISTINCT rt.tag) = %({n_name})s)"
        )

    for ingredient in filters.must_contain_ingredients:
        exact, patterns = ingredient_match_terms(ingredient)
        params[(e_name := p())] = exact
        params[(r_name := p())] = patterns
        clauses.append(
            f"EXISTS (SELECT 1 FROM recipe_ingredients i "
            f"WHERE i.recipe_id = r.id AND ("
            f"i.ingredient = ANY(%({e_name})s) "
            f"OR i.ingredient ~* ANY(%({r_name})s)))"
        )

    params[(q_name := p())] = "VECTOR_PLACEHOLDER"  # replaced by caller
    params[(k_name := p())] = top_k

    where = " AND ".join(clauses) if clauses else "TRUE"
    sql = (
        f"SELECT r.id, r.title, r.minutes, r.embedding <=> %({q_name})s AS distance "
        f"FROM recipes r WHERE {where} ORDER BY distance ASC LIMIT %({k_name})s"
    )
    return sql, params


def _run_vector_query(conn, sql: str, params: dict, query_vec) -> list[tuple]:
    # Substitute the vector placeholder with the numpy array.
    params = {k: (query_vec if v == "VECTOR_PLACEHOLDER" else v) for k, v in params.items()}
    return conn.execute(sql, params).fetchall()


def _run_exact_vector_query(conn, sql: str, params: dict, query_vec) -> list[tuple]:
    """Same query but with the HNSW index disabled (exact sequential scan)."""
    params = {k: (query_vec if v == "VECTOR_PLACEHOLDER" else v) for k, v in params.items()}
    conn.execute("SET enable_indexscan = off")
    conn.execute("SET enable_bitmapscan = off")
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.execute("SET enable_indexscan = on")
        conn.execute("SET enable_bitmapscan = on")


def _fetch_metadata(conn, ids: list[int]) -> dict[int, tuple]:
    if not ids:
        return {}
    rows = conn.execute(
        "SELECT id, title, minutes, tags, ingredients, instructions "
        "FROM recipe_full WHERE id = ANY(%s)",
        (ids,),
    ).fetchall()
    return {r[0]: r for r in rows}


def _to_hits(rows: list[tuple], meta: dict[int, tuple]) -> list[RecipeHit]:
    hits = []
    for rid, title, minutes, distance in rows:
        m = meta.get(rid)
        tags = list(m[3]) if m and m[3] else []
        ingredients = list(m[4]) if m and m[4] else []
        instructions = m[5] if m else ""
        snippet = re.sub(r"\s+", " ", instructions)[:160].strip()
        if len(re.sub(r"\s+", " ", instructions).strip()) > 160:
            snippet += "…"
        hits.append(
            RecipeHit(
                id=rid,
                title=title,
                minutes=minutes,
                tags=tags,
                ingredients=ingredients,
                distance=float(distance),
                instructions_snippet=snippet,
            )
        )
    return hits


def run_hybrid_search(
    conn,
    filters: SearchFilters,
    query_vec,
    top_k: int,
) -> tuple[list[RecipeHit], bool]:
    """Run hybrid retrieval, relaxing filters if nothing matches.

    Returns (hits, relaxed).
    """
    sql, params = _build_query(filters, top_k)

    # 1. Primary: HNSW approximate search.
    rows = _run_vector_query(conn, sql, params, query_vec)

    # 2. If the filter pruned too many HNSW candidates, retry exact search.
    if len(rows) < top_k:
        rows = _run_exact_vector_query(conn, sql, params, query_vec)

    if rows:
        ids = [r[0] for r in rows]
        return _to_hits(rows, _fetch_metadata(conn, ids)), False

    # 3. Relaxation ladder.
    for relaxed_filters in _relaxation_sequence(filters):
        sql, params = _build_query(relaxed_filters, top_k)
        rows = _run_exact_vector_query(conn, sql, params, query_vec)
        if rows:
            ids = [r[0] for r in rows]
            return _to_hits(rows, _fetch_metadata(conn, ids)), True

    return [], True


# ── Filterable tags from the database ────────────────────────────────────────


def load_filterable_tags(conn) -> list[str]:
    try:
        present = {r[0] for r in conn.execute("SELECT DISTINCT tag FROM recipe_tags").fetchall()}
    except Exception:
        present = set()
    if present:
        return [t for t in FILTERABLE_TAGS if t in present]
    return list(FILTERABLE_TAGS)


# ── Embedding helper ─────────────────────────────────────────────────────────


def embed_query(client: OpenAI, text: str) -> np.ndarray:
    return np.array(embed_batch(client, [text])[0], dtype=np.float32)


# ── High-level orchestrator ──────────────────────────────────────────────────


def search(
    client: OpenAI,
    db_url: str,
    text: str,
    top_k: int = 10,
    model: str | None = None,
) -> dict:
    """End-to-end: parse -> embed -> hybrid retrieve."""
    conn = psycopg.connect(db_url)
    register_vector(conn)
    conn.execute(f"SET hnsw.ef_search = {HNSW_EF_SEARCH}")
    try:
        filterable_tags = load_filterable_tags(conn)
        filters = parse_query(client, text, filterable_tags, model)
        query_vec = embed_query(client, filters.semantic_query)
        hits, relaxed = run_hybrid_search(conn, filters, query_vec, top_k)
        return {"filters": filters, "results": hits, "relaxed": relaxed}
    finally:
        conn.close()


# ── CLI ──────────────────────────────────────────────────────────────────────


def _print_result(result: dict) -> None:
    f = result["filters"]
    print("Parsed filters:")
    print(f"  max_minutes:             {f.max_minutes}")
    print(f"  required_tags:           {f.required_tags}")
    print(f"  must_contain_ingredients:{f.must_contain_ingredients}")
    print(f"  semantic_query:          {f.semantic_query!r}")
    print()
    if result["relaxed"]:
        print("(filters were relaxed — no exact matches)")
    print(f"Top {len(result['results'])} results:")
    for h in result["results"]:
        print(f"  {h.title!r}  |  {h.minutes} min  |  sim={h.similarity:.3f}")
        print(f"    tags: {', '.join(h.tags[:8])}")
        print(f"    ingredients: {', '.join(h.ingredients[:8])}")


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Hybrid recipe search: LLM query parsing + vector/structured retrieval."
    )
    parser.add_argument("query", help="Natural-language recipe request.")
    parser.add_argument("--db-url", default=default_db_url(), help="PostgreSQL URL.")
    parser.add_argument("--top-k", type=int, default=10, help="Number of results (default 10).")
    parser.add_argument("--model", default=None, help="Query LLM model (default $QUERY_LLM_MODEL).")
    args = parser.parse_args()

    client = create_client()
    result = search(client, args.db_url, args.query, args.top_k, args.model)
    _print_result(result)


if __name__ == "__main__":
    main()
