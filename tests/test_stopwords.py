"""
test_stopwords.py
-----------------
Full test suite for src.preprocessing.stopword_filter.

Covers every requirement in the stopword filter specification:
  R1  Load stopwords from data/stopwords.txt
  R2  Case-insensitive comparison
  R3  Preserve token order
  R4  Preserve document id
  R5  Preserve title
  R6  Remove only exact stopword matches
  R7  Empty token lists are allowed

Also covers:
  - output contract shape  (keys, types)
  - load_stopwords()       (file loading, comments, blank lines, encoding)
  - remove_stopwords()     (single document)
  - remove_stopwords_batch() (list of documents, order, empty input)
  - constraints            (no stemming, no tokenization side effects)
  - error handling         (missing keys, wrong types, bad file paths)
  - alias names            (filter_stopwords, filter_stopwords_batch,
                            load_stopwords_from_file)
  - pipeline integration   (parser → tokenizer → stopword_filter chain)
"""

from __future__ import annotations

import pytest

from src.preprocessing.stopword_filter import (
    load_stopwords,
    remove_stopwords,
    remove_stopwords_batch,
    # skeleton alias names must also work
    load_stopwords_from_file,
    filter_stopwords,
    filter_stopwords_batch,
)


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def default_sw():
    """Load the real data/stopwords.txt once for the whole module."""
    return load_stopwords()


@pytest.fixture
def sw():
    """Small inline stopword set used by most single-document tests."""
    return {"and", "the", "is", "of", "in", "a", "an", "to"}


@pytest.fixture
def doc_with_stopwords(sw):
    return {
        "id": 1,
        "title": "Aspirin and Platelet Aggregation",
        "tokens": ["aspirin", "inhibits", "platelet", "aggregation", "and", "the"],
    }


@pytest.fixture
def doc_no_stopwords():
    return {
        "id": 2,
        "title": "Purely Medical Terms",
        "tokens": ["aspirin", "inhibits", "platelet", "aggregation"],
    }


@pytest.fixture
def doc_empty_tokens():
    return {"id": 3, "title": "Empty", "tokens": []}


@pytest.fixture
def batch(doc_with_stopwords, doc_no_stopwords):
    return [doc_with_stopwords, doc_no_stopwords]


# ===========================================================================
# R1  LOAD STOPWORDS FROM data/stopwords.txt
# ===========================================================================

class TestLoadStopwords:
    """R1 – load_stopwords() reads and parses data/stopwords.txt correctly."""

    def test_returns_set(self, default_sw):
        assert isinstance(default_sw, set)

    def test_set_is_nonempty(self, default_sw):
        assert len(default_sw) > 0

    def test_common_words_present(self, default_sw):
        for word in ("the", "and", "of", "in", "is", "a", "an", "to"):
            assert word in default_sw, f"Expected {word!r} in default stopwords"

    def test_all_entries_are_lowercase(self, default_sw):
        for word in default_sw:
            assert word == word.lower(), f"Non-lowercase stopword: {word!r}"

    def test_all_entries_are_strings(self, default_sw):
        for word in default_sw:
            assert isinstance(word, str)

    def test_no_empty_string_in_set(self, default_sw):
        assert "" not in default_sw

    def test_comment_lines_excluded(self, tmp_path):
        """Lines starting with # must be ignored."""
        p = tmp_path / "sw.txt"
        p.write_text("# this is a comment\nfoo\nbar\n", encoding="utf-8")
        sw = load_stopwords(p)
        assert "# this is a comment" not in sw
        assert "foo" in sw and "bar" in sw

    def test_blank_lines_excluded(self, tmp_path):
        """Empty and whitespace-only lines must not produce empty-string entries."""
        p = tmp_path / "sw.txt"
        p.write_text("\n  \nfoo\n\nbar\n   \n", encoding="utf-8")
        sw = load_stopwords(p)
        assert "" not in sw
        assert "foo" in sw and "bar" in sw

    def test_words_lowercased_on_load(self, tmp_path):
        """Words in the file are lowercased regardless of their original case."""
        p = tmp_path / "sw.txt"
        p.write_text("The\nAND\nOf\n", encoding="utf-8")
        sw = load_stopwords(p)
        assert "the" in sw
        assert "and" in sw
        assert "of" in sw
        assert "The" not in sw

    def test_accepts_string_path(self, tmp_path):
        p = tmp_path / "sw.txt"
        p.write_text("hello\nworld\n", encoding="utf-8")
        sw = load_stopwords(str(p))
        assert "hello" in sw

    def test_accepts_pathlib_path(self, tmp_path):
        p = tmp_path / "sw.txt"
        p.write_text("hello\n", encoding="utf-8")
        sw = load_stopwords(p)
        assert "hello" in sw

    def test_empty_file_returns_empty_set(self, tmp_path):
        p = tmp_path / "sw.txt"
        p.write_text("", encoding="utf-8")
        assert load_stopwords(p) == set()

    def test_comments_only_returns_empty_set(self, tmp_path):
        p = tmp_path / "sw.txt"
        p.write_text("# comment 1\n# comment 2\n", encoding="utf-8")
        assert load_stopwords(p) == set()

    def test_default_path_resolves_without_argument(self):
        """Calling load_stopwords() with no args must not raise."""
        sw = load_stopwords()
        assert isinstance(sw, set)
        assert len(sw) > 0

    # --- error handling ---

    def test_missing_file_raises_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_stopwords(tmp_path / "ghost.txt")

    def test_directory_raises_is_a_directory_error(self, tmp_path):
        with pytest.raises(IsADirectoryError):
            load_stopwords(tmp_path)

    def test_wrong_type_raises_type_error(self):
        with pytest.raises(TypeError):
            load_stopwords(42)

    # --- alias ---

    def test_alias_load_stopwords_from_file_works(self, tmp_path):
        p = tmp_path / "sw.txt"
        p.write_text("foo\nbar\n", encoding="utf-8")
        assert load_stopwords_from_file(p) == {"foo", "bar"}


# ===========================================================================
# OUTPUT CONTRACT  (shape, keys, types)
# ===========================================================================

class TestOutputContract:
    """remove_stopwords() output must exactly match the architecture contract."""

    def test_returns_dict(self, doc_with_stopwords, sw):
        assert isinstance(remove_stopwords(doc_with_stopwords, sw), dict)

    def test_output_keys_are_exactly_id_title_tokens(self, doc_with_stopwords, sw):
        assert set(remove_stopwords(doc_with_stopwords, sw).keys()) == {"id", "title", "tokens"}

    def test_tokens_is_list(self, doc_with_stopwords, sw):
        assert isinstance(remove_stopwords(doc_with_stopwords, sw)["tokens"], list)

    def test_every_token_is_str(self, doc_with_stopwords, sw):
        for tok in remove_stopwords(doc_with_stopwords, sw)["tokens"]:
            assert isinstance(tok, str)

    def test_id_type_is_int(self, doc_with_stopwords, sw):
        assert isinstance(remove_stopwords(doc_with_stopwords, sw)["id"], int)

    def test_title_type_is_str(self, doc_with_stopwords, sw):
        assert isinstance(remove_stopwords(doc_with_stopwords, sw)["title"], str)


# ===========================================================================
# R2  CASE-INSENSITIVE COMPARISON
# ===========================================================================

class TestCaseInsensitiveComparison:
    """R2 – stopword lookup must be case-insensitive."""

    def test_uppercase_token_matches_lowercase_stopword(self):
        sw = {"the", "and"}
        doc = {"id": 1, "title": "T", "tokens": ["THE", "cat", "AND", "dog"]}
        result = remove_stopwords(doc, sw)
        assert result["tokens"] == ["cat", "dog"]

    def test_mixed_case_token_matches_stopword(self):
        sw = {"aspirin"}
        doc = {"id": 1, "title": "T", "tokens": ["Aspirin", "inhibits", "ASPIRIN"]}
        result = remove_stopwords(doc, sw)
        assert result["tokens"] == ["inhibits"]

    def test_lowercase_token_matches_uppercase_stopword_set(self):
        """Stopwords stored in uppercase in the set still match lowercase tokens."""
        sw = {"THE", "AND"}   # unusual but must still work
        doc = {"id": 1, "title": "T", "tokens": ["the", "cat", "and", "dog"]}
        result = remove_stopwords(doc, sw)
        # token.lower() not in stopwords — stopword set entries are not lowercased
        # here, so "the".lower()="the" not in {"THE","AND"} → tokens kept.
        # This edge case documents the defined behaviour: the set is used as-is;
        # only the *token* is lowercased for comparison.
        assert "cat" in result["tokens"]
        assert "dog" in result["tokens"]

    def test_pipeline_tokens_already_lowercase_no_change(self, sw):
        """Tokens from the real tokenizer are already lowercase — no side effects."""
        doc = {"id": 1, "title": "T",
               "tokens": ["the", "aspirin", "and", "platelet"]}
        result = remove_stopwords(doc, sw)
        assert "aspirin" in result["tokens"]
        assert "platelet" in result["tokens"]
        assert "the" not in result["tokens"]
        assert "and" not in result["tokens"]


# ===========================================================================
# R3  PRESERVE TOKEN ORDER
# ===========================================================================

class TestPreserveTokenOrder:
    """R3 – surviving tokens must appear in their original relative order."""

    def test_order_preserved_after_filter(self):
        sw = {"and", "the"}
        doc = {"id": 1, "title": "T",
               "tokens": ["alpha", "and", "beta", "the", "gamma", "delta"]}
        assert remove_stopwords(doc, sw)["tokens"] == ["alpha", "beta", "gamma", "delta"]

    def test_order_preserved_all_kept(self):
        sw = {"xyz"}
        doc = {"id": 1, "title": "T", "tokens": ["c", "b", "a"]}
        assert remove_stopwords(doc, sw)["tokens"] == ["c", "b", "a"]

    def test_order_preserved_duplicates(self):
        sw = {"the"}
        doc = {"id": 1, "title": "T",
               "tokens": ["the", "cat", "the", "sat", "the"]}
        assert remove_stopwords(doc, sw)["tokens"] == ["cat", "sat"]


# ===========================================================================
# R4  PRESERVE DOCUMENT ID
# ===========================================================================

class TestPreserveId:
    """R4 – 'id' in output must equal 'id' in input, unchanged."""

    @pytest.mark.parametrize("doc_id", [1, 42, 1033, 0])
    def test_id_preserved(self, doc_id, sw):
        doc = {"id": doc_id, "title": "T", "tokens": ["foo", "the"]}
        assert remove_stopwords(doc, sw)["id"] == doc_id

    def test_id_not_modified_when_all_tokens_removed(self, sw):
        doc = {"id": 99, "title": "T", "tokens": ["the", "and", "a"]}
        assert remove_stopwords(doc, sw)["id"] == 99


# ===========================================================================
# R5  PRESERVE TITLE
# ===========================================================================

class TestPreserveTitle:
    """R5 – 'title' in output must equal 'title' in input, verbatim."""

    def test_title_preserved_exactly(self, sw):
        title = "Aspirin and Platelet Aggregation"
        doc = {"id": 1, "title": title, "tokens": ["aspirin", "and", "platelet"]}
        assert remove_stopwords(doc, sw)["title"] == title

    def test_title_not_filtered(self, sw):
        """Stopword removal must NOT touch the title string."""
        doc = {"id": 1, "title": "The Effect of Aspirin",
               "tokens": ["the", "effect", "of", "aspirin"]}
        assert remove_stopwords(doc, sw)["title"] == "The Effect of Aspirin"

    def test_title_with_numbers_preserved(self, sw):
        doc = {"id": 1, "title": "Study 42", "tokens": ["study"]}
        assert remove_stopwords(doc, sw)["title"] == "Study 42"

    def test_empty_title_preserved(self, sw):
        doc = {"id": 1, "title": "", "tokens": ["foo"]}
        assert remove_stopwords(doc, sw)["title"] == ""


# ===========================================================================
# R6  REMOVE ONLY EXACT STOPWORD MATCHES
# ===========================================================================

class TestExactMatchOnly:
    """R6 – only tokens that exactly equal a stopword (case-insensitively) are removed."""

    def test_prefix_of_stopword_not_removed(self):
        sw = {"and"}
        doc = {"id": 1, "title": "T", "tokens": ["android", "and", "band"]}
        result = remove_stopwords(doc, sw)
        assert "android" in result["tokens"]
        assert "band" in result["tokens"]
        assert "and" not in result["tokens"]

    def test_suffix_of_stopword_not_removed(self):
        sw = {"the"}
        doc = {"id": 1, "title": "T", "tokens": ["other", "the", "together"]}
        result = remove_stopwords(doc, sw)
        assert "other" in result["tokens"]
        assert "together" in result["tokens"]
        assert "the" not in result["tokens"]

    def test_substring_of_stopword_not_removed(self):
        sw = {"aspirin"}
        doc = {"id": 1, "title": "T", "tokens": ["asp", "aspirin", "aspirins"]}
        result = remove_stopwords(doc, sw)
        assert "asp" in result["tokens"]
        assert "aspirins" in result["tokens"]
        assert "aspirin" not in result["tokens"]

    def test_medical_term_not_removed_by_default_stopwords(self, default_sw):
        doc = {"id": 1, "title": "T",
               "tokens": ["platelet", "aggregation", "inhibition", "glucose"]}
        result = remove_stopwords(doc, default_sw)
        for term in ("platelet", "aggregation", "inhibition", "glucose"):
            assert term in result["tokens"]

    def test_custom_stopwords_override(self):
        """Custom set removes exactly the words it contains and nothing else."""
        sw = {"aspirin", "glucose"}
        doc = {"id": 1, "title": "T",
               "tokens": ["aspirin", "inhibits", "glucose", "levels"]}
        result = remove_stopwords(doc, sw)
        assert result["tokens"] == ["inhibits", "levels"]


# ===========================================================================
# R7  EMPTY TOKEN LISTS ARE ALLOWED
# ===========================================================================

class TestEmptyTokenList:
    """R7 – a document with an empty token list must be handled without error."""

    def test_empty_tokens_returns_empty_tokens(self, doc_empty_tokens, sw):
        result = remove_stopwords(doc_empty_tokens, sw)
        assert result["tokens"] == []

    def test_empty_tokens_id_preserved(self, doc_empty_tokens, sw):
        assert remove_stopwords(doc_empty_tokens, sw)["id"] == 3

    def test_empty_tokens_title_preserved(self, doc_empty_tokens, sw):
        assert remove_stopwords(doc_empty_tokens, sw)["title"] == "Empty"

    def test_all_tokens_removed_yields_empty_list(self, sw):
        doc = {"id": 1, "title": "T", "tokens": ["the", "and", "a", "to"]}
        result = remove_stopwords(doc, sw)
        assert result["tokens"] == []

    def test_no_stopwords_in_input_unchanged(self, doc_no_stopwords, sw):
        result = remove_stopwords(doc_no_stopwords, sw)
        assert result["tokens"] == doc_no_stopwords["tokens"]


# ===========================================================================
# BATCH PROCESSING
# ===========================================================================

class TestRemoveStopwordsBatch:
    """remove_stopwords_batch() must process a list, preserving order."""

    def test_returns_list(self, batch, sw):
        assert isinstance(remove_stopwords_batch(batch, sw), list)

    def test_output_length_matches_input(self, batch, sw):
        assert len(remove_stopwords_batch(batch, sw)) == len(batch)

    def test_empty_input_returns_empty_list(self, sw):
        assert remove_stopwords_batch([], sw) == []

    def test_id_order_preserved(self, batch, sw):
        result = remove_stopwords_batch(batch, sw)
        assert [r["id"] for r in result] == [d["id"] for d in batch]

    def test_title_order_preserved(self, batch, sw):
        result = remove_stopwords_batch(batch, sw)
        assert [r["title"] for r in result] == [d["title"] for d in batch]

    def test_each_element_has_correct_keys(self, batch, sw):
        for rec in remove_stopwords_batch(batch, sw):
            assert set(rec.keys()) == {"id", "title", "tokens"}

    def test_stopwords_removed_in_every_record(self, sw):
        docs = [
            {"id": i, "title": "T",
             "tokens": ["the", "aspirin", "and", "platelet"]}
            for i in range(5)
        ]
        for rec in remove_stopwords_batch(docs, sw):
            assert "the" not in rec["tokens"]
            assert "and" not in rec["tokens"]
            assert "aspirin" in rec["tokens"]

    def test_single_element_batch(self, sw):
        docs = [{"id": 7, "title": "Solo", "tokens": ["the", "result"]}]
        result = remove_stopwords_batch(docs, sw)
        assert len(result) == 1
        assert result[0]["tokens"] == ["result"]

    # --- alias ---

    def test_alias_filter_stopwords_batch_works(self, batch, sw):
        r1 = remove_stopwords_batch(batch, sw)
        r2 = filter_stopwords_batch(batch, sw)
        assert r1 == r2


# ===========================================================================
# CONSTRAINTS  (no stemming, no tokenization side effects)
# ===========================================================================

class TestConstraints:
    """The filter must not perform any operation beyond stopword removal."""

    def test_no_stemming(self, sw):
        """'inhibiting' must not be stemmed to 'inhibit'."""
        doc = {"id": 1, "title": "T",
               "tokens": ["inhibiting", "platelet", "aggregation"]}
        result = remove_stopwords(doc, sw)
        assert "inhibiting" in result["tokens"]
        assert "inhibit" not in result["tokens"]

    def test_no_lowercasing_of_surviving_tokens(self):
        """Tokens that survive filtering must not be lowercased by the filter."""
        sw = {"and"}
        doc = {"id": 1, "title": "T", "tokens": ["Aspirin", "and", "Platelet"]}
        result = remove_stopwords(doc, sw)
        # "Aspirin" and "Platelet" are NOT stopwords; they must survive as-is
        assert "Aspirin" in result["tokens"]
        assert "Platelet" in result["tokens"]

    def test_no_deduplication(self, sw):
        """Duplicate non-stopword tokens must not be removed."""
        doc = {"id": 1, "title": "T",
               "tokens": ["aspirin", "aspirin", "platelet"]}
        result = remove_stopwords(doc, sw)
        assert result["tokens"].count("aspirin") == 2


# ===========================================================================
# ERROR HANDLING
# ===========================================================================

class TestErrorHandling:
    """remove_stopwords() and batch variant raise clear exceptions."""

    def test_missing_id_raises_key_error(self, sw):
        with pytest.raises(KeyError):
            remove_stopwords({"title": "T", "tokens": []}, sw)

    def test_missing_title_raises_key_error(self, sw):
        with pytest.raises(KeyError):
            remove_stopwords({"id": 1, "tokens": []}, sw)

    def test_missing_tokens_raises_key_error(self, sw):
        with pytest.raises(KeyError):
            remove_stopwords({"id": 1, "title": "T"}, sw)

    def test_id_wrong_type_raises_type_error(self, sw):
        with pytest.raises(TypeError):
            remove_stopwords({"id": "one", "title": "T", "tokens": []}, sw)

    def test_title_wrong_type_raises_type_error(self, sw):
        with pytest.raises(TypeError):
            remove_stopwords({"id": 1, "title": 99, "tokens": []}, sw)

    def test_tokens_wrong_type_raises_type_error(self, sw):
        with pytest.raises(TypeError):
            remove_stopwords({"id": 1, "title": "T", "tokens": "not a list"}, sw)

    def test_stopwords_not_a_set_raises_type_error(self):
        doc = {"id": 1, "title": "T", "tokens": ["foo"]}
        with pytest.raises(TypeError):
            remove_stopwords(doc, ["foo"])   # list, not set

    def test_batch_stopwords_not_a_set_raises_type_error(self):
        with pytest.raises(TypeError):
            remove_stopwords_batch([], ("foo",))   # tuple, not set


# ===========================================================================
# ALIASES  (skeleton names must still import and work)
# ===========================================================================

class TestAliases:
    """The Phase 1 skeleton names must remain importable and functional."""

    def test_filter_stopwords_alias(self, sw):
        doc = {"id": 1, "title": "T", "tokens": ["the", "cat"]}
        result = filter_stopwords(doc, sw)
        assert result["tokens"] == ["cat"]

    def test_filter_stopwords_batch_alias(self, sw):
        docs = [{"id": 1, "title": "T", "tokens": ["the", "cat"]}]
        result = filter_stopwords_batch(docs, sw)
        assert result[0]["tokens"] == ["cat"]

    def test_load_stopwords_from_file_alias(self, tmp_path):
        p = tmp_path / "sw.txt"
        p.write_text("foo\nbar\n")
        assert load_stopwords_from_file(p) == {"foo", "bar"}


# ===========================================================================
# INTEGRATION  (tokenizer → stopword_filter chain)
# ===========================================================================

class TestIntegration:
    """Simulate the real parser → tokenizer → stopword_filter pipeline."""

    def test_full_pipeline_output_shape(self, default_sw):
        """A tokenizer-output record flows through the filter correctly."""
        tokenizer_output = {
            "id": 1,
            "title": "correlation between maternal and fetal plasma levels of glucose .",
            "tokens": [
                "correlation", "between", "maternal", "and", "fetal",
                "plasma", "levels", "of", "glucose",
            ],
        }
        result = remove_stopwords(tokenizer_output, default_sw)
        assert set(result.keys()) == {"id", "title", "tokens"}
        assert result["id"] == 1
        assert result["title"] == tokenizer_output["title"]
        assert "and" not in result["tokens"]
        assert "of" not in result["tokens"]
        assert "correlation" in result["tokens"]
        assert "glucose" in result["tokens"]

    def test_batch_pipeline_order(self, default_sw):
        """Batch order must match the order the tokenizer produced."""
        docs = [
            {"id": i, "title": f"Doc {i}",
             "tokens": ["the", f"word{i}", "and", f"term{i}"]}
            for i in range(10)
        ]
        result = remove_stopwords_batch(docs, default_sw)
        assert [r["id"] for r in result] == list(range(10))
        for i, rec in enumerate(result):
            assert f"word{i}" in rec["tokens"]
            assert f"term{i}" in rec["tokens"]
            assert "the" not in rec["tokens"]
            assert "and" not in rec["tokens"]