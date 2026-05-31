"""
test_parser.py
--------------
Unit tests for src.parser.med_parser.

Covers:
* parse_med_collection() – the primary public API
* _validate_record()     – contract-checking helper
* _normalise_whitespace() – internal whitespace helper
* _derive_title()        – internal title-derivation helper

All tests use in-memory tmp_path fixtures so no external MED.ALL
file is required.
"""

from __future__ import annotations

import textwrap
import pytest

from src.parser.med_parser import (
    parse_med_collection,
    _validate_record,
    _normalise_whitespace,
    _derive_title,
)


# ---------------------------------------------------------------------------
# Helpers / shared fixture data
# ---------------------------------------------------------------------------

#: Minimal two-document MED.ALL-format content for use across tests.
_TWO_DOC_CONTENT = textwrap.dedent("""\
    .I 1
    .W
    correlation between maternal and fetal plasma levels of glucose .
    correlation coefficients were determined between maternal and fetal
    glucose levels collected at delivery .
    .I 2
    .W
    inhibition of platelet aggregation by aspirin and related compounds .
    patients received 100 mg twice daily for 14 days .
""")


@pytest.fixture
def two_doc_file(tmp_path):
    """Write a small two-document MED.ALL file and return its path."""
    p = tmp_path / "med.all"
    p.write_text(_TWO_DOC_CONTENT, encoding="utf-8")
    return p


@pytest.fixture
def sample_record() -> dict:
    """Return a minimal valid parser output record for use in tests."""
    return {"id": 1, "title": "Sample Title.", "abstract": "Sample Title. More text here."}


@pytest.fixture
def invalid_record_missing_abstract() -> dict:
    """Return a record that violates the contract by omitting 'abstract'."""
    return {"id": 2, "title": "No Abstract"}


@pytest.fixture
def invalid_record_wrong_id_type() -> dict:
    """Return a record where 'id' is a string instead of an int."""
    return {"id": "three", "title": "Bad ID", "abstract": "Text."}


# ---------------------------------------------------------------------------
# parse_med_collection — input validation
# ---------------------------------------------------------------------------

class TestParseMedCollectionInputValidation:
    """Tests for parse_med_collection() argument validation."""

    def test_nonexistent_file_raises_file_not_found(self, tmp_path):
        """parse_med_collection should raise FileNotFoundError for a missing path."""
        with pytest.raises(FileNotFoundError):
            parse_med_collection(tmp_path / "ghost.all")

    def test_directory_raises_is_a_directory_error(self, tmp_path):
        """parse_med_collection should raise IsADirectoryError for a directory."""
        with pytest.raises(IsADirectoryError):
            parse_med_collection(tmp_path)

    def test_non_path_type_raises_type_error(self):
        """parse_med_collection should raise TypeError for a non-path argument."""
        with pytest.raises(TypeError):
            parse_med_collection(42)

    def test_empty_file_raises_value_error(self, tmp_path):
        """parse_med_collection should raise ValueError for an empty file."""
        p = tmp_path / "empty.all"
        p.write_text("", encoding="utf-8")
        with pytest.raises(ValueError):
            parse_med_collection(p)

    def test_whitespace_only_file_raises_value_error(self, tmp_path):
        """parse_med_collection should raise ValueError for whitespace-only file."""
        p = tmp_path / "ws.all"
        p.write_text("   \n\n  \t  \n", encoding="utf-8")
        with pytest.raises(ValueError):
            parse_med_collection(p)

    def test_file_with_no_I_markers_raises_value_error(self, tmp_path):
        """parse_med_collection should raise ValueError when no .I markers exist."""
        p = tmp_path / "no_tags.all"
        p.write_text("just random text without any dot-I markers\n", encoding="utf-8")
        with pytest.raises(ValueError):
            parse_med_collection(p)


# ---------------------------------------------------------------------------
# parse_med_collection — output contract (return type and shape)
# ---------------------------------------------------------------------------

class TestParseMedCollectionOutputContract:
    """Tests that parse_med_collection() output conforms to the contract."""

    def test_returns_list(self, two_doc_file):
        """parse_med_collection should return a list."""
        result = parse_med_collection(two_doc_file)
        assert isinstance(result, list)

    def test_each_element_is_dict(self, two_doc_file):
        """Every element in the returned list must be a dict."""
        result = parse_med_collection(two_doc_file)
        for doc in result:
            assert isinstance(doc, dict)

    def test_each_element_has_id_field(self, two_doc_file):
        """Every returned dict must contain an 'id' key."""
        result = parse_med_collection(two_doc_file)
        for doc in result:
            assert "id" in doc

    def test_each_element_id_is_int(self, two_doc_file):
        """Every 'id' value must be an int."""
        result = parse_med_collection(two_doc_file)
        for doc in result:
            assert isinstance(doc["id"], int)

    def test_each_element_has_title_field(self, two_doc_file):
        """Every returned dict must contain a 'title' key of type str."""
        result = parse_med_collection(two_doc_file)
        for doc in result:
            assert "title" in doc
            assert isinstance(doc["title"], str)

    def test_each_element_has_abstract_field(self, two_doc_file):
        """Every returned dict must contain an 'abstract' key of type str."""
        result = parse_med_collection(two_doc_file)
        for doc in result:
            assert "abstract" in doc
            assert isinstance(doc["abstract"], str)

    def test_title_and_abstract_are_nonempty(self, two_doc_file):
        """Neither title nor abstract may be empty strings."""
        result = parse_med_collection(two_doc_file)
        for doc in result:
            assert doc["title"].strip() != ""
            assert doc["abstract"].strip() != ""

    def test_title_is_prefix_of_abstract(self, two_doc_file):
        """Derived title must start the abstract string."""
        result = parse_med_collection(two_doc_file)
        for doc in result:
            assert doc["abstract"].startswith(doc["title"])

    def test_no_abstract_field_omitted(self, two_doc_file):
        """The key set must be exactly {'id', 'title', 'abstract'}."""
        result = parse_med_collection(two_doc_file)
        for doc in result:
            assert set(doc.keys()) == {"id", "title", "abstract"}


# ---------------------------------------------------------------------------
# parse_med_collection — document count and ordering
# ---------------------------------------------------------------------------

class TestParseMedCollectionOrderingAndCount:
    """Tests for document ordering and empty-record filtering."""

    def test_correct_document_count(self, two_doc_file):
        """Two non-empty records should yield exactly two output dicts."""
        result = parse_med_collection(two_doc_file)
        assert len(result) == 2

    def test_document_order_preserved(self, two_doc_file):
        """Documents must appear in file order (id 1 before id 2)."""
        result = parse_med_collection(two_doc_file)
        ids = [doc["id"] for doc in result]
        assert ids == sorted(ids)

    def test_ids_match_dot_i_values(self, two_doc_file):
        """The 'id' of each record must equal the integer on its .I line."""
        result = parse_med_collection(two_doc_file)
        assert result[0]["id"] == 1
        assert result[1]["id"] == 2

    def test_empty_w_records_are_omitted(self, tmp_path):
        """Records whose .W section is empty or blank must be omitted."""
        content = textwrap.dedent("""\
            .I 1
            .W
            non-empty document with actual content .
            .I 2
            .W
            .I 3
            .W
            another valid document with text content .
        """)
        p = tmp_path / "med.all"
        p.write_text(content, encoding="utf-8")
        result = parse_med_collection(p)
        ids = [doc["id"] for doc in result]
        assert 2 not in ids
        assert 1 in ids
        assert 3 in ids

    def test_single_record_file(self, tmp_path):
        """A file with exactly one valid record should return a list of length 1."""
        content = ".I 42\n.W\nthe only document in this collection .\n"
        p = tmp_path / "one.all"
        p.write_text(content, encoding="utf-8")
        result = parse_med_collection(p)
        assert len(result) == 1
        assert result[0]["id"] == 42

    def test_accepts_pathlib_path(self, two_doc_file):
        """parse_med_collection must accept a pathlib.Path argument."""
        result = parse_med_collection(two_doc_file)  # two_doc_file is a Path
        assert len(result) == 2

    def test_accepts_string_path(self, two_doc_file):
        """parse_med_collection must accept a str argument."""
        result = parse_med_collection(str(two_doc_file))
        assert len(result) == 2


# ---------------------------------------------------------------------------
# parse_med_collection — whitespace and multiline handling
# ---------------------------------------------------------------------------

class TestParseMedCollectionWhitespace:
    """Tests for whitespace normalisation in parsed text."""

    def test_abstract_is_single_line(self, two_doc_file):
        """Abstracts must not contain newline characters after normalisation."""
        result = parse_med_collection(two_doc_file)
        for doc in result:
            assert "\n" not in doc["abstract"]

    def test_no_leading_or_trailing_whitespace(self, two_doc_file):
        """Title and abstract must have no leading or trailing whitespace."""
        result = parse_med_collection(two_doc_file)
        for doc in result:
            assert doc["title"] == doc["title"].strip()
            assert doc["abstract"] == doc["abstract"].strip()

    def test_internal_whitespace_collapsed(self, tmp_path):
        """Multiple consecutive spaces/newlines inside .W are collapsed to one."""
        content = ".I 1\n.W\nfoo   bar    baz .\n   more   text  .\n"
        p = tmp_path / "ws.all"
        p.write_text(content, encoding="utf-8")
        result = parse_med_collection(p)
        assert "  " not in result[0]["abstract"]   # no double spaces


# ---------------------------------------------------------------------------
# _validate_record — internal validation helper
# ---------------------------------------------------------------------------

class TestValidateRecord:
    """Tests for the _validate_record() internal helper."""

    def test_valid_record_returns_true(self, sample_record):
        """A well-formed record should return True."""
        assert _validate_record(sample_record) is True

    def test_missing_abstract_returns_false(self, invalid_record_missing_abstract):
        """A record missing 'abstract' should return False."""
        assert _validate_record(invalid_record_missing_abstract) is False

    def test_wrong_id_type_returns_false(self, invalid_record_wrong_id_type):
        """A record with a non-int 'id' should return False."""
        assert _validate_record(invalid_record_wrong_id_type) is False

    def test_non_dict_returns_false(self):
        """A non-dict argument should return False."""
        assert _validate_record("not a dict") is False

    def test_empty_title_returns_false(self):
        """A record with an empty title string should return False."""
        assert _validate_record({"id": 1, "title": "", "abstract": "text"}) is False

    def test_empty_abstract_returns_false(self):
        """A record with an empty abstract string should return False."""
        assert _validate_record({"id": 1, "title": "T", "abstract": ""}) is False


# ---------------------------------------------------------------------------
# _normalise_whitespace — internal helper
# ---------------------------------------------------------------------------

class TestNormaliseWhitespace:
    """Tests for the _normalise_whitespace() internal helper."""

    def test_collapses_newlines_to_space(self):
        """Newlines within text must be collapsed to a single space."""
        assert _normalise_whitespace("foo\nbar") == "foo bar"

    def test_collapses_multiple_spaces(self):
        """Multiple consecutive spaces must be reduced to one."""
        assert _normalise_whitespace("foo   bar") == "foo bar"

    def test_strips_leading_and_trailing_whitespace(self):
        """Leading and trailing whitespace must be stripped."""
        assert _normalise_whitespace("  hello world  ") == "hello world"

    def test_empty_string_returns_empty(self):
        """An empty input string must return an empty output string."""
        assert _normalise_whitespace("") == ""

    def test_whitespace_only_returns_empty(self):
        """A whitespace-only string must return an empty output string."""
        assert _normalise_whitespace("   \n\t  ") == ""


# ---------------------------------------------------------------------------
# _derive_title — internal helper
# ---------------------------------------------------------------------------

class TestDeriveTitle:
    """Tests for the _derive_title() internal helper."""

    def test_returns_text_up_to_first_dot(self):
        """Title must be the substring up to and including the first '.'."""
        result = _derive_title("foo bar baz . more text here .")
        assert result == "foo bar baz ."

    def test_returns_full_text_when_no_dot(self):
        """If no '.' exists, the full input text must be returned."""
        result = _derive_title("no period in this text")
        assert result == "no period in this text"

    def test_title_includes_the_dot(self):
        """The returned title must end with '.'."""
        result = _derive_title("short sentence . longer continuation.")
        assert result.endswith(".")

    def test_handles_dot_at_start(self):
        """A dot at position 0 should return just '.'."""
        result = _derive_title(". the rest of the text")
        assert result == "."

    def test_strips_trailing_whitespace_from_title(self):
        """The derived title must not have trailing whitespace."""
        result = _derive_title("hello world .  extra stuff")
        assert result == result.strip()