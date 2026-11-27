"""Tests for ``recipe_rag.generate`` — pure logic only (no DB or network)."""

from recipe_rag.generate import (
    DEFAULT_EMPTY_ANSWER,
    MAX_INSTRUCTION_CHARS,
    RecipeContext,
    _cited_ranks,
    _clean_cited_ids,
    _format_context,
    _select_cited,
    build_answer_prompt,
    generate_answer,
)
from recipe_rag.search import RecipeHit


def _ctx(
    rid: int = 1,
    title: str = "Soup",
    minutes: int = 20,
    tags=None,
    ingredients=None,
    instructions: str = "Chop. Cook. Serve.",
) -> RecipeContext:
    return RecipeContext(
        id=rid,
        title=title,
        minutes=minutes,
        tags=tags or [],
        ingredients=ingredients or [],
        instructions=instructions,
    )


def _hit(rid: int, title: str = "T") -> RecipeHit:
    return RecipeHit(
        id=rid,
        title=title,
        minutes=10,
        tags=[],
        ingredients=[],
        distance=0.1,
        instructions_snippet="s",
    )


class _Msg:
    def __init__(self, content):
        self.content = content


class _Choice:
    def __init__(self, content):
        self.message = _Msg(content)


class _Resp:
    def __init__(self, content):
        self.choices = [_Choice(content)]


class _Completions:
    def __init__(self, content):
        self._content = content

    def create(self, **kwargs):
        return _Resp(self._content)


class _Chat:
    def __init__(self, content):
        self.completions = _Completions(content)


class FakeClient:
    def __init__(self, content):
        self.chat = _Chat(content)


class TestBuildPrompt:
    def test_grounding_rules_and_schema(self):
        system, user = build_answer_prompt("soup?", [_ctx()])
        assert "ONLY" in system
        assert '"answer"' in system
        assert '"cited_ids"' in system
        assert "Question: soup?" in user
        assert "[1]" in user
        assert "Recipe ID 1" in user
        assert "Chop. Cook. Serve." in user

    def test_numbers_multiple_contexts(self):
        _, user = build_answer_prompt("q", [_ctx(rid=1), _ctx(rid=2)])
        assert "[1]" in user
        assert "[2]" in user
        assert "Recipe ID 2" in user


class TestFormatContext:
    def test_truncates_long_instructions(self):
        long_instructions = "a" * MAX_INSTRUCTION_CHARS + "UNIQUETAIL"
        out = _format_context(1, _ctx(instructions=long_instructions))
        assert "…" in out
        assert "Instructions:" in out
        # the untruncated tail must not appear
        assert "UNIQUETAIL" not in out

    def test_short_instructions_not_truncated(self):
        out = _format_context(1, _ctx(instructions="Chop. Cook."))
        assert "Chop. Cook." in out
        assert "…" not in out


class TestCleanCitedIds:
    def test_filters_dedups_and_coerces(self):
        assert _clean_cited_ids([1, "2", 1, True, 99, "abc"], {1, 2}) == [1, 2]

    def test_non_list_returns_empty(self):
        assert _clean_cited_ids(None, {1}) == []
        assert _clean_cited_ids("1", {1}) == []

    def test_negative_and_bool_rejected(self):
        assert _clean_cited_ids([True, -1, 1], {1}) == [1]


class TestSelectCited:
    def test_only_cited(self):
        h1, h2 = _hit(1, "A"), _hit(2, "B")
        assert _select_cited([h1, h2], [2]) == [h2]

    def test_preserves_retrieval_order(self):
        h1, h2 = _hit(1, "A"), _hit(2, "B")
        assert _select_cited([h1, h2], [2, 1]) == [h1, h2]

    def test_empty_cited_falls_back_to_all(self):
        h1, h2 = _hit(1, "A"), _hit(2, "B")
        assert _select_cited([h1, h2], []) == [h1, h2]


class TestCitedRanks:
    def test_ranks_match_citation_numbers(self):
        hits = [_hit(1, "A"), _hit(2, "B"), _hit(3, "C")]
        cited = _select_cited(hits, [3, 1])  # retrieval order: A, C
        assert _cited_ranks(hits, cited) == [1, 3]

    def test_fallback_cites_all_ranks(self):
        hits = [_hit(1, "A"), _hit(2, "B")]
        cited = _select_cited(hits, [])
        assert _cited_ranks(hits, cited) == [1, 2]


class TestGenerateAnswer:
    def test_valid_json(self):
        client = FakeClient('{"answer": "Use [1].", "cited_ids": [1]}')
        answer, cited = generate_answer(client, "m", "q", [_ctx(rid=1)])
        assert answer == "Use [1]."
        assert cited == [1]

    def test_filters_hallucinated_ids(self):
        client = FakeClient('{"answer": "Hi [1].", "cited_ids": [1, 999]}')
        _, cited = generate_answer(client, "m", "q", [_ctx(rid=1)])
        assert cited == [1]

    def test_fallback_on_bad_json(self):
        client = FakeClient("not json")
        answer, cited = generate_answer(client, "m", "q", [_ctx(rid=1)])
        assert cited == []
        assert answer == "not json"

    def test_fallback_on_empty_reply(self):
        client = FakeClient("")
        answer, cited = generate_answer(client, "m", "q", [_ctx(rid=1)])
        assert cited == []
        assert answer == DEFAULT_EMPTY_ANSWER
