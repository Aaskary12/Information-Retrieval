"""
test_tokenizer.py
-----------------
Full test suite for src.preprocessing.tokenizer.

Covers every rule in the tokenizer specification:
  R1  lowercase
  R2  remove punctuation
  R3  remove numbers
  R4  remove special / non-ASCII characters
  R5  split on whitespace
  R6  ignore empty tokens
  R7  preserve document id
  R8  preserve title
  R9  preserve document order (batch)

Also covers:
  - output contract shape  (keys, types)
  - absence of "abstract"  in output
  - error handling         (missing keys, wrong types)
  - edge cases             (empty abstract, whitespace-only, digits-only)
  - the two spec examples  from the approved design
"""

from __future__ import annotations

import pytest

from src.preprocessing.tokenizer import (
    tokenize,
    tokenize_batch,
    _split_into_tokens,
)


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def basic_doc():
    return {"id": 1, "title": "Basic Title", "abstract": "Hello world"}


@pytest.fixture
def spec_doc_1():
    """First spec example from the approved design."""
    return {"id": 10, "title": "T", "abstract": "The Cat, 123 sat on the mat!"}


@pytest.fixture
def spec_doc_2():
    """Second spec example from the approved design."""
    return {"id": 11, "title": "T", "abstract": "COVID-19 and H1N1"}


@pytest.fixture
def batch_docs():
    return [
        {"id": 1, "title": "Doc One",   "abstract": "aspirin inhibits platelet aggregation"},
        {"id": 2, "title": "Doc Two",   "abstract": "glucose and fetal plasma levels 100mg"},
        {"id": 3, "title": "Doc Three", "abstract": "anti-inflammatory drugs: dosage 5mg/kg"},
    ]


# ===========================================================================
# SPEC EXAMPLES  (the two canonical cases from the approved design)
# ===========================================================================

class TestSpecExamples:
    """The two exact test cases specified in the approved design document."""

    def test_spec_case_1_tokens(self, spec_doc_1):
        """'The Cat, 123 sat on the mat!' → ['the','cat','sat','on','the','mat']"""
        result = tokenize(spec_doc_1)
        assert result["tokens"] == ["the", "cat", "sat", "on", "the", "mat"]

    def test_spec_case_2_tokens(self, spec_doc_2):
        """'COVID-19 and H1N1' → ['covid','and','h','n']"""
        result = tokenize(spec_doc_2)
        assert result["tokens"] == ["covid", "and", "h", "n"]


# ===========================================================================
# OUTPUT CONTRACT  (shape, keys, types)
# ===========================================================================

class TestOutputContract:
    """tokenize() output must exactly match the architecture contract."""

    def test_returns_dict(self, basic_doc):
        assert isinstance(tokenize(basic_doc), dict)

    def test_output_keys_are_exactly_id_title_tokens(self, basic_doc):
        assert set(tokenize(basic_doc).keys()) == {"id", "title", "tokens"}

    def test_abstract_not_in_output(self, basic_doc):
        assert "abstract" not in tokenize(basic_doc)

    def test_tokens_is_list(self, basic_doc):
        assert isinstance(tokenize(basic_doc)["tokens"], list)

    def test_every_token_is_str(self, basic_doc):
        for tok in tokenize(basic_doc)["tokens"]:
            assert isinstance(tok, str)

    def test_id_type_is_int(self, basic_doc):
        assert isinstance(tokenize(basic_doc)["id"], int)

    def test_title_type_is_str(self, basic_doc):
        assert isinstance(tokenize(basic_doc)["title"], str)


# ===========================================================================
# R1  LOWERCASE
# ===========================================================================

class TestLowercase:
    """Rule 1 – all output tokens must be lowercase."""

    def test_uppercase_input_lowercased(self):
        doc = {"id": 1, "title": "T", "abstract": "HELLO WORLD"}
        assert tokenize(doc)["tokens"] == ["hello", "world"]

    def test_mixed_case_lowercased(self):
        doc = {"id": 1, "title": "T", "abstract": "The Quick Brown Fox"}
        assert tokenize(doc)["tokens"] == ["the", "quick", "brown", "fox"]

    def test_already_lowercase_unchanged(self):
        doc = {"id": 1, "title": "T", "abstract": "already lowercase"}
        assert tokenize(doc)["tokens"] == ["already", "lowercase"]

    def test_no_uppercase_character_in_any_token(self):
        doc = {"id": 1, "title": "T", "abstract": "MeDiCaL TeRmS AnD aBbReViAtIoNs"}
        for tok in tokenize(doc)["tokens"]:
            assert tok == tok.lower()


# ===========================================================================
# R2  REMOVE PUNCTUATION
# ===========================================================================

class TestRemovePunctuation:
    """Rule 2 – punctuation characters must be stripped, not kept as tokens."""

    def test_comma_removed(self):
        doc = {"id": 1, "title": "T", "abstract": "cats, dogs"}
        assert tokenize(doc)["tokens"] == ["cats", "dogs"]

    def test_period_removed(self):
        doc = {"id": 1, "title": "T", "abstract": "end of sentence."}
        assert tokenize(doc)["tokens"] == ["end", "of", "sentence"]

    def test_exclamation_removed(self):
        doc = {"id": 1, "title": "T", "abstract": "wow!"}
        assert tokenize(doc)["tokens"] == ["wow"]

    def test_question_mark_removed(self):
        doc = {"id": 1, "title": "T", "abstract": "why?"}
        assert tokenize(doc)["tokens"] == ["why"]

    def test_hyphen_removed_splits_word(self):
        """Hyphen is punctuation; hyphenated terms become two tokens."""
        doc = {"id": 1, "title": "T", "abstract": "anti-inflammatory"}
        assert tokenize(doc)["tokens"] == ["anti", "inflammatory"]

    def test_colon_removed(self):
        doc = {"id": 1, "title": "T", "abstract": "result: positive"}
        assert tokenize(doc)["tokens"] == ["result", "positive"]

    def test_semicolon_removed(self):
        doc = {"id": 1, "title": "T", "abstract": "a; b; c"}
        assert tokenize(doc)["tokens"] == ["a", "b", "c"]

    def test_parentheses_removed(self):
        doc = {"id": 1, "title": "T", "abstract": "(observed) results"}
        assert tokenize(doc)["tokens"] == ["observed", "results"]

    def test_slash_removed(self):
        doc = {"id": 1, "title": "T", "abstract": "mg/kg dose"}
        assert tokenize(doc)["tokens"] == ["mg", "kg", "dose"]

    def test_no_punctuation_char_appears_in_any_token(self):
        import string
        doc = {"id": 1, "title": "T",
               "abstract": "hello, world! test: one; two (three) four/five"}
        for tok in tokenize(doc)["tokens"]:
            for ch in string.punctuation:
                assert ch not in tok


# ===========================================================================
# R3  REMOVE NUMBERS
# ===========================================================================

class TestRemoveNumbers:
    """Rule 3 – digit characters must be removed from all tokens."""

    def test_standalone_integer_removed(self):
        doc = {"id": 1, "title": "T", "abstract": "dose 100 mg"}
        assert tokenize(doc)["tokens"] == ["dose", "mg"]

    def test_decimal_number_removed(self):
        doc = {"id": 1, "title": "T", "abstract": "value 3.14 observed"}
        assert tokenize(doc)["tokens"] == ["value", "observed"]

    def test_number_embedded_in_word_digits_dropped(self):
        """H1N1 → digits stripped → 'h' and 'n' survive as separate tokens."""
        doc = {"id": 1, "title": "T", "abstract": "H1N1"}
        assert tokenize(doc)["tokens"] == ["h", "n"]

    def test_digits_only_abstract_yields_empty_tokens(self):
        doc = {"id": 1, "title": "T", "abstract": "100 200 300"}
        assert tokenize(doc)["tokens"] == []

    def test_no_digit_appears_in_any_token(self):
        doc = {"id": 1, "title": "T",
               "abstract": "patient 42 received 100mg on day 3"}
        for tok in tokenize(doc)["tokens"]:
            assert not any(ch.isdigit() for ch in tok)


# ===========================================================================
# R4  REMOVE SPECIAL / NON-ASCII CHARACTERS
# ===========================================================================

class TestRemoveSpecialCharacters:
    """Rule 4 – non-ASCII and special characters must be stripped."""

    def test_non_ascii_symbol_removed(self):
        """μg/kg: μ is non-ASCII → stripped; 'g', 'kg' survive."""
        doc = {"id": 1, "title": "T", "abstract": "μg/kg dose"}
        tokens = tokenize(doc)["tokens"]
        assert all(ch.isascii() for tok in tokens for ch in tok)

    def test_degree_symbol_removed(self):
        doc = {"id": 1, "title": "T", "abstract": "temperature 37°C"}
        tokens = tokenize(doc)["tokens"]
        assert all(ch.isascii() for tok in tokens for ch in tok)

    def test_plus_minus_symbol_removed(self):
        doc = {"id": 1, "title": "T", "abstract": "±5 standard deviation"}
        tokens = tokenize(doc)["tokens"]
        assert "±" not in " ".join(tokens)

    def test_all_tokens_contain_only_lowercase_ascii_letters(self):
        doc = {"id": 1, "title": "T",
               "abstract": "café résumé naïve 100mg μg ±3 °C"}
        for tok in tokenize(doc)["tokens"]:
            assert tok.isalpha() and tok.isascii() and tok == tok.lower()


# ===========================================================================
# R5  SPLIT ON WHITESPACE
# ===========================================================================

class TestSplitOnWhitespace:
    """Rule 5 – tokens are produced by splitting on whitespace boundaries."""

    def test_single_space_split(self):
        doc = {"id": 1, "title": "T", "abstract": "foo bar baz"}
        assert tokenize(doc)["tokens"] == ["foo", "bar", "baz"]

    def test_multiple_spaces_split(self):
        doc = {"id": 1, "title": "T", "abstract": "foo   bar    baz"}
        assert tokenize(doc)["tokens"] == ["foo", "bar", "baz"]

    def test_tab_treated_as_whitespace(self):
        doc = {"id": 1, "title": "T", "abstract": "foo\tbar"}
        assert tokenize(doc)["tokens"] == ["foo", "bar"]

    def test_newline_treated_as_whitespace(self):
        doc = {"id": 1, "title": "T", "abstract": "foo\nbar"}
        assert tokenize(doc)["tokens"] == ["foo", "bar"]


# ===========================================================================
# R6  IGNORE EMPTY TOKENS
# ===========================================================================

class TestIgnoreEmptyTokens:
    """Rule 6 – the token list must never contain empty strings."""

    def test_empty_abstract_yields_empty_list(self):
        doc = {"id": 1, "title": "T", "abstract": ""}
        assert tokenize(doc)["tokens"] == []

    def test_whitespace_only_abstract_yields_empty_list(self):
        doc = {"id": 1, "title": "T", "abstract": "     \n\t   "}
        assert tokenize(doc)["tokens"] == []

    def test_no_empty_string_in_tokens(self):
        doc = {"id": 1, "title": "T",
               "abstract": "   leading   and   trailing   spaces   "}
        assert "" not in tokenize(doc)["tokens"]

    def test_punctuation_only_abstract_yields_empty_list(self):
        doc = {"id": 1, "title": "T", "abstract": "!!! ,,, ..."}
        assert tokenize(doc)["tokens"] == []


# ===========================================================================
# R7  PRESERVE DOCUMENT ID
# ===========================================================================

class TestPreserveId:
    """Rule 7 – 'id' in output must equal 'id' in input, unchanged."""

    def test_id_preserved(self):
        doc = {"id": 99, "title": "T", "abstract": "some text"}
        assert tokenize(doc)["id"] == 99

    def test_id_value_not_modified(self):
        doc = {"id": 42, "title": "T", "abstract": ""}
        assert tokenize(doc)["id"] == 42

    @pytest.mark.parametrize("doc_id", [1, 100, 1033, 0])
    def test_various_ids_preserved(self, doc_id):
        doc = {"id": doc_id, "title": "T", "abstract": "text"}
        assert tokenize(doc)["id"] == doc_id


# ===========================================================================
# R8  PRESERVE TITLE
# ===========================================================================

class TestPreserveTitle:
    """Rule 8 – 'title' in output must equal 'title' in input, unchanged."""

    def test_title_preserved_exactly(self):
        doc = {"id": 1, "title": "Correlation of Glucose Levels", "abstract": "text"}
        assert tokenize(doc)["title"] == "Correlation of Glucose Levels"

    def test_title_not_lowercased(self):
        """Title must NOT be lowercased – only the abstract is processed."""
        doc = {"id": 1, "title": "UPPERCASE TITLE", "abstract": "text"}
        assert tokenize(doc)["title"] == "UPPERCASE TITLE"

    def test_title_with_numbers_preserved(self):
        doc = {"id": 1, "title": "Study 42", "abstract": "text"}
        assert tokenize(doc)["title"] == "Study 42"

    def test_title_with_punctuation_preserved(self):
        doc = {"id": 1, "title": "Results: Positive!", "abstract": "text"}
        assert tokenize(doc)["title"] == "Results: Positive!"

    def test_empty_title_preserved(self):
        doc = {"id": 1, "title": "", "abstract": "text"}
        assert tokenize(doc)["title"] == ""


# ===========================================================================
# R9  PRESERVE DOCUMENT ORDER  (batch)
# ===========================================================================

class TestPreserveDocumentOrder:
    """Rule 9 – tokenize_batch() must return records in the same order."""

    def test_batch_output_length_matches_input(self, batch_docs):
        result = tokenize_batch(batch_docs)
        assert len(result) == len(batch_docs)

    def test_batch_preserves_id_order(self, batch_docs):
        result = tokenize_batch(batch_docs)
        assert [r["id"] for r in result] == [d["id"] for d in batch_docs]

    def test_batch_preserves_title_order(self, batch_docs):
        result = tokenize_batch(batch_docs)
        assert [r["title"] for r in result] == [d["title"] for d in batch_docs]

    def test_batch_empty_input_returns_empty_list(self):
        assert tokenize_batch([]) == []

    def test_batch_single_element(self):
        docs = [{"id": 7, "title": "Solo", "abstract": "one two three"}]
        result = tokenize_batch(docs)
        assert len(result) == 1
        assert result[0]["id"] == 7
        assert result[0]["tokens"] == ["one", "two", "three"]

    def test_batch_each_element_satisfies_contract(self, batch_docs):
        for rec in tokenize_batch(batch_docs):
            assert set(rec.keys()) == {"id", "title", "tokens"}
            assert isinstance(rec["id"], int)
            assert isinstance(rec["title"], str)
            assert isinstance(rec["tokens"], list)


# ===========================================================================
# CONSTRAINTS  (things the tokenizer must NOT do)
# ===========================================================================

class TestConstraints:
    """Verify the tokenizer does not overstep its defined scope."""

    def test_no_stopword_removal(self):
        """Common stopwords ('the','and','of') must be kept as tokens."""
        doc = {"id": 1, "title": "T",
               "abstract": "the effect of aspirin and ibuprofen on platelets"}
        tokens = tokenize(doc)["tokens"]
        assert "the" in tokens
        assert "and" in tokens
        assert "of" in tokens
        assert "on" in tokens

    def test_no_stemming(self):
        """Words must not be stemmed – 'inhibiting' stays 'inhibiting'."""
        doc = {"id": 1, "title": "T",
               "abstract": "inhibiting platelet aggregation"}
        tokens = tokenize(doc)["tokens"]
        assert "inhibiting" in tokens
        assert "inhibit" not in tokens

    def test_order_within_document_preserved(self):
        """Token order within a single document must match the source text."""
        doc = {"id": 1, "title": "T", "abstract": "alpha beta gamma delta"}
        assert tokenize(doc)["tokens"] == ["alpha", "beta", "gamma", "delta"]


# ===========================================================================
# ERROR HANDLING
# ===========================================================================

class TestErrorHandling:
    """tokenize() must raise clear exceptions for invalid input."""

    def test_missing_id_raises_key_error(self):
        with pytest.raises(KeyError):
            tokenize({"title": "T", "abstract": "text"})

    def test_missing_title_raises_key_error(self):
        with pytest.raises(KeyError):
            tokenize({"id": 1, "abstract": "text"})

    def test_missing_abstract_raises_key_error(self):
        with pytest.raises(KeyError):
            tokenize({"id": 1, "title": "T"})

    def test_id_wrong_type_raises_type_error(self):
        with pytest.raises(TypeError):
            tokenize({"id": "one", "title": "T", "abstract": "text"})

    def test_title_wrong_type_raises_type_error(self):
        with pytest.raises(TypeError):
            tokenize({"id": 1, "title": 42, "abstract": "text"})

    def test_abstract_wrong_type_raises_type_error(self):
        with pytest.raises(TypeError):
            tokenize({"id": 1, "title": "T", "abstract": ["not", "a", "str"]})


# ===========================================================================
# INTEGRATION  (parser → tokenizer contract handoff)
# ===========================================================================

class TestIntegration:
    """tokenize() must accept records produced by parse_med_collection()."""

    def test_accepts_parser_output_shape(self):
        """Simulate exactly what the parser produces."""
        parser_record = {
            "id": 1,
            "title": "correlation between maternal and fetal plasma levels of glucose .",
            "abstract": (
                "correlation between maternal and fetal plasma levels of glucose . "
                "correlation coefficients have been determined between the levels "
                "of glucose and ffa in maternal and fetal plasma collected at delivery ."
            ),
        }
        result = tokenize(parser_record)
        assert result["id"] == 1
        assert result["title"] == parser_record["title"]
        assert isinstance(result["tokens"], list)
        assert len(result["tokens"]) > 0
        assert "correlation" in result["tokens"]
        assert "glucose" in result["tokens"]

    def test_numbers_stripped_from_medical_dosage(self):
        """'100mg twice daily' → digits gone, words kept."""
        doc = {"id": 1, "title": "T",
               "abstract": "patients received 100mg twice daily for 14 days"}
        tokens = tokenize(doc)["tokens"]
        assert "mg" in tokens
        assert "twice" in tokens
        assert "daily" in tokens
        assert not any(ch.isdigit() for tok in tokens for ch in tok)