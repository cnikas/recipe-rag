"""Tests for ``recipe_rag.ingest`` — pure logic only (no DB or network)."""

from recipe_rag.config import default_db_url
from recipe_rag.ingest import (
    build_search_doc,
    clean_row,
    is_valid_row,
    load_rows,
    safe_literal_eval,
)


class TestSafeLiteralEval:
    def test_valid_list(self):
        assert safe_literal_eval("['a', 'b']", []) == ["a", "b"]

    def test_empty_string_returns_default(self):
        assert safe_literal_eval("", ["fallback"]) == ["fallback"]
        assert safe_literal_eval("   ", ["fallback"]) == ["fallback"]

    def test_none_returns_default(self):
        assert safe_literal_eval(None, ["fallback"]) == ["fallback"]

    def test_invalid_returns_default(self):
        assert safe_literal_eval("not a literal", ["fallback"]) == ["fallback"]


class TestIsValidRow:
    def _row(self, **overrides):
        base = {
            "name": "Pasta",
            "minutes": "30",
            "ingredients": "['a']",
            "steps": "['x']",
        }
        base.update(overrides)
        return base

    def test_valid(self):
        assert is_valid_row(self._row())

    def test_missing_name(self):
        assert not is_valid_row(self._row(name="  "))

    def test_missing_ingredients(self):
        assert not is_valid_row(self._row(ingredients=""))

    def test_missing_steps(self):
        assert not is_valid_row(self._row(steps=""))

    def test_non_numeric_minutes(self):
        assert not is_valid_row(self._row(minutes="abc"))

    def test_zero_minutes(self):
        assert not is_valid_row(self._row(minutes="0"))

    def test_negative_minutes(self):
        assert not is_valid_row(self._row(minutes="-5"))

    def test_minutes_over_1440(self):
        assert not is_valid_row(self._row(minutes="1441"))

    def test_minutes_boundary_ok(self):
        assert is_valid_row(self._row(minutes="1440"))


class TestCleanRow:
    def test_normalizes_fields(self):
        row = {
            "id": "42",
            "name": "  CHICKPEA  Salad ",
            "minutes": "25",
            "tags": "['Vegetarian', 'vegan', 'VEGETARIAN', '']",
            "ingredients": "['Chickpeas', ' Feta ', 'chickpeas']",
            "steps": "['  Step one ', 'Step two ']",
            "description": "  A bright salad. ",
        }
        out = clean_row(row)
        assert out["id"] == 42
        assert out["title"] == "Chickpea  Salad"
        assert out["minutes"] == 25
        assert out["tags"] == ["vegan", "vegetarian"]
        assert out["ingredients"] == ["chickpeas", "feta", "chickpeas"]
        assert out["steps"] == ["Step one", "Step two"]
        assert out["description"] == "A bright salad."

    def test_invalid_literal_falls_back_to_empty(self):
        row = {
            "id": "1",
            "name": "X",
            "minutes": "10",
            "tags": "not-a-list",
            "ingredients": "['a']",
            "steps": "['s']",
            "description": "",
        }
        assert clean_row(row)["tags"] == []


class TestBuildSearchDoc:
    def test_uses_description(self):
        rec = {
            "title": "Salad",
            "tags": ["vegan"],
            "ingredients": ["chickpeas"],
            "description": "Crispy salad",
            "steps": ["step one", "step two"],
        }
        doc = build_search_doc(rec)
        assert "Title: Salad" in doc
        assert "Tags: vegan" in doc
        assert "Ingredients: chickpeas" in doc
        assert "Summary: Crispy salad" in doc

    def test_falls_back_to_steps(self):
        rec = {
            "title": "Salad",
            "tags": [],
            "ingredients": [],
            "description": "",
            "steps": ["chop", "mix"],
        }
        assert "Summary: chop mix" in build_search_doc(rec)


class TestLoadRows:
    def test_loads_skips_invalid_and_limits(self, tmp_path):
        csv_path = tmp_path / "recipes.csv"
        csv_path.write_text(
            "name,id,minutes,tags,ingredients,steps,description\n"
            "A,1,10,['x'],['a'],['s'],\n"
            "B,2,20,['y'],['b'],['s'],\n"
            "BAD,3,0,['z'],['c'],['s'],\n"
        )
        rows = load_rows(str(csv_path), limit=10)
        assert [r["id"] for r in rows] == [1, 2]

    def test_empty_csv(self, tmp_path):
        csv_path = tmp_path / "empty.csv"
        csv_path.write_text("name,id,minutes,tags,ingredients,steps,description\n")
        assert load_rows(str(csv_path), limit=10) == []


class TestDefaultDbUrl:
    def test_defaults(self, monkeypatch):
        for var in (
            "DATABASE_URL",
            "POSTGRES_USER",
            "POSTGRES_PASSWORD",
            "POSTGRES_HOST",
            "POSTGRES_PORT",
            "POSTGRES_DB",
        ):
            monkeypatch.delenv(var, raising=False)
        assert default_db_url() == "postgresql://raguser:local_dev_password@localhost:5432/ragdb"

    def test_url_override(self, monkeypatch):
        monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@h:1234/db")
        assert default_db_url() == "postgresql://u:p@h:1234/db"

    def test_built_from_parts(self, monkeypatch):
        monkeypatch.delenv("DATABASE_URL", raising=False)
        monkeypatch.setenv("POSTGRES_USER", "u")
        monkeypatch.setenv("POSTGRES_PASSWORD", "p")
        monkeypatch.setenv("POSTGRES_HOST", "h")
        monkeypatch.setenv("POSTGRES_PORT", "5433")
        monkeypatch.setenv("POSTGRES_DB", "db")
        assert default_db_url() == "postgresql://u:p@h:5433/db"
