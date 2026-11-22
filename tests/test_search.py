"""Tests for ``recipe_rag.search`` — pure logic only (no DB or network)."""

import pytest

from recipe_rag.search import (
    RecipeHit,
    SearchFilters,
    _build_query,
    _clean_string_list,
    _extract_json,
    _relaxation_sequence,
    _validate_filters,
    _variants,
    ingredient_match_terms,
)


class TestExtractJson:
    def test_plain_object(self):
        assert _extract_json('{"a": 1}') == {"a": 1}

    def test_with_markdown_fence(self):
        assert _extract_json('```json\n{"a": 1}\n```') == {"a": 1}

    def test_surrounding_text(self):
        assert _extract_json('Sure! {"max_minutes": 25} here') == {"max_minutes": 25}

    def test_no_json_returns_none(self):
        assert _extract_json("no json here") is None

    def test_malformed_returns_none(self):
        assert _extract_json('{"a": }') is None

    def test_empty_returns_none(self):
        assert _extract_json("") is None


class TestCleanStringList:
    def test_string_wrapped(self):
        assert _clean_string_list("vegan") == ["vegan"]

    def test_list_dedup_lower_and_filter(self):
        assert _clean_string_list(["Vegan", "vegan", "  ", 5, "VEG"]) == ["vegan", "veg"]

    def test_non_list_returns_empty(self):
        assert _clean_string_list(None) == []
        assert _clean_string_list(5) == []


class TestValidateFilters:
    def test_valid(self):
        data = {
            "max_minutes": 25,
            "required_tags": ["vegetarian"],
            "must_contain_ingredients": ["chickpeas", "feta"],
            "semantic_query": "bright zesty",
        }
        f = _validate_filters(data, ["vegetarian", "vegan"])
        assert f.max_minutes == 25
        assert f.required_tags == ["vegetarian"]
        assert f.must_contain_ingredients == ["chickpeas", "feta"]
        assert f.semantic_query == "bright zesty"

    def test_invalid_max_minutes(self):
        for value in ("abc", 0, -1, 1441, True):
            assert _validate_filters({"max_minutes": value}, []).max_minutes is None

    def test_rounds_float_minutes_down(self):
        assert _validate_filters({"max_minutes": 25.9}, []).max_minutes == 25

    def test_filters_tags_to_allowed_set(self):
        data = {"required_tags": ["vegetarian", "madeup"]}
        assert _validate_filters(data, ["vegetarian"]).required_tags == ["vegetarian"]

    def test_semantic_query_non_string(self):
        assert _validate_filters({"semantic_query": 5}, []).semantic_query == ""


class TestVariants:
    def test_plural(self):
        assert "chickpeas" in _variants("chickpea")
        assert "chickpea" in _variants("chickpeas")

    def test_ies_to_y(self):
        assert "berry" in _variants("berries")

    def test_es_for_o(self):
        assert "tomatoes" in _variants("tomato")


class TestIngredientMatchTerms:
    def test_alias_expansion(self):
        exact, _ = ingredient_match_terms("feta")
        assert "feta cheese" in exact
        assert "feta" in exact

    def test_plural_and_alias(self):
        exact, _ = ingredient_match_terms("chickpeas")
        assert "garbanzo" in exact
        assert "chickpea" in exact

    def test_patterns_have_word_boundaries(self):
        _, patterns = ingredient_match_terms("feta")
        assert any("\\m" in p and "\\M" in p for p in patterns)


class TestRelaxationSequence:
    def test_full_filters(self):
        f = SearchFilters(
            max_minutes=25,
            required_tags=["vegan"],
            must_contain_ingredients=["chickpeas"],
            semantic_query="q",
        )
        seq = list(_relaxation_sequence(f))
        assert len(seq) == 3
        assert seq[0].must_contain_ingredients == []
        assert seq[0].required_tags == ["vegan"]
        assert seq[1].required_tags == []
        assert seq[1].max_minutes == 25
        assert seq[2].max_minutes is None

    def test_empty_filters_yields_nothing(self):
        assert list(_relaxation_sequence(SearchFilters(semantic_query="q"))) == []


class TestBuildQuery:
    def test_pure_vector(self):
        sql, params = _build_query(SearchFilters(semantic_query="q"), 5)
        assert "ORDER BY distance ASC" in sql
        assert "VECTOR_PLACEHOLDER" in params.values()
        assert 5 in params.values()

    def test_time_filter(self):
        sql, params = _build_query(SearchFilters(max_minutes=25), 5)
        assert "r.minutes <=" in sql
        assert 25 in params.values()

    def test_tag_filter(self):
        sql, params = _build_query(SearchFilters(required_tags=["vegan", "vegetarian"]), 5)
        assert "recipe_tags" in sql
        assert ["vegan", "vegetarian"] in list(params.values())
        assert 2 in params.values()

    def test_ingredient_filter(self):
        sql, params = _build_query(SearchFilters(must_contain_ingredients=["feta"]), 5)
        assert "recipe_ingredients" in sql
        assert "~*" in sql


class TestRecipeHit:
    def test_similarity(self):
        h = RecipeHit(
            id=1,
            title="T",
            minutes=10,
            tags=[],
            ingredients=[],
            distance=0.2,
            instructions_snippet="s",
        )
        assert h.similarity == pytest.approx(0.8)


class TestRelevanceGate:
    def test_relevant_true_parsed(self):
        data = {
            "max_minutes": None,
            "required_tags": [],
            "must_contain_ingredients": [],
            "semantic_query": "chicken soup",
            "relevant": True,
            "reason": "",
        }
        f = _validate_filters(data, [])
        assert f.relevant is True
        assert f.reason == ""

    def test_off_topic_flagged(self):
        data = {
            "semantic_query": "",
            "relevant": False,
            "reason": "off-topic",
        }
        f = _validate_filters(data, [])
        assert f.relevant is False
        assert f.reason == "off-topic"

    def test_injection_flagged(self):
        data = {"relevant": False, "reason": "injection"}
        f = _validate_filters(data, [])
        assert f.relevant is False
        assert f.reason == "injection"

    def test_missing_relevant_fails_open(self):
        f = _validate_filters({"semantic_query": "pasta"}, [])
        assert f.relevant is True
        assert f.reason == ""

    def test_malformed_relevant_fails_open(self):
        for value in ("yes", 1, None, 0):
            f = _validate_filters({"relevant": value}, [])
            assert f.relevant is True

    def test_reason_stripped_and_non_string_coerced(self):
        assert (
            _validate_filters({"relevant": False, "reason": "  off-topic  "}, []).reason
            == "off-topic"
        )
        assert _validate_filters({"relevant": False, "reason": 5}, []).reason == ""

    def test_default_fields(self):
        f = SearchFilters()
        assert f.relevant is True
        assert f.reason == ""
