"""
tokenizer.py
------------
Converts parser-output document records into tokenised records for
downstream stopword filtering and indexing.

Architecture contract
~~~~~~~~~~~~~~~~~~~~~
Input  (parser output):
    {"id": int, "title": str, "abstract": str}

Output (tokenizer output):
    {"id": int, "title": str, "tokens": list[str]}

The ``"abstract"`` field is intentionally dropped from the output.
The ``"id"`` and ``"title"`` fields are preserved unchanged.
``"tokens"`` is an ordered list of lowercase alphabetic words extracted
from the abstract.

Tokenisation rules (in application order)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
1. **Lowercase** – the entire abstract is lowercased before processing.
2. **Remove punctuation** – all characters in ``string.punctuation``
   (``!"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~``) are replaced with a space.
3. **Remove digits** – all ASCII digit characters (``0-9``) are
   replaced with a space.
4. **Remove special / non-ASCII characters** – any character that is
   not an ASCII lowercase letter or a space is replaced with a space.
5. **Split on whitespace** – the resulting string is split on runs of
   whitespace; empty strings are discarded.

Consequence for edge cases
~~~~~~~~~~~~~~~~~~~~~~~~~~
* ``"COVID-19"``   → ``"covid"``   (hyphen and digits removed)
* ``"H1N1"``       → ``"h n"``     (digits stripped, leaving two letters;
                                     after split → ``["h", "n"]``)
* ``"100 mg"``     → ``"mg"``      (number removed, unit kept)
* ``"μg"`` / ``"°C"`` → ``""``     (non-ASCII removed entirely → omitted)
* ``"anti-inflammatory"`` → ``["anti", "inflammatory"]``
  (hyphen treated as punctuation → two tokens)

These rules are intentionally strict and minimal.  Medical abbreviations,
chemical symbols, and dosage notation are out of scope for Phase 1.
"""

from __future__ import annotations

import re
import string


# ---------------------------------------------------------------------------
# Pre-compiled regex – built once at import time
# ---------------------------------------------------------------------------

# Matches any character that is NOT a lowercase ASCII letter or a space.
# Used as the sole substitution pattern after lowercasing; replaces digits,
# punctuation, and non-ASCII characters in a single pass.
_NON_ALPHA: re.Pattern[str] = re.compile(r"[^a-z ]")

# Collapses one-or-more consecutive whitespace characters to a single space.
_MULTI_SPACE: re.Pattern[str] = re.compile(r" +")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def tokenize(document: dict) -> dict:
    """Tokenise a single parser-output document record.

    Reads the ``"abstract"`` field of *document*, applies the five-step
    tokenisation pipeline (lowercase → strip punctuation → strip digits →
    strip non-ASCII → split on whitespace), and returns a new dict that
    conforms to the tokenizer output contract.

    The ``"abstract"`` key is **not** present in the returned dict.
    The ``"id"`` and ``"title"`` values are copied verbatim.

    Args:
        document: A parser output record with at minimum the keys
            ``"id"`` (int), ``"title"`` (str), and ``"abstract"`` (str).

    Returns:
        A tokenised record::

            {"id": int, "title": str, "tokens": list[str]}

        ``tokens`` is an ordered list of lowercase alphabetic strings,
        possibly empty if the abstract contains no alphabetic content.

    Raises:
        KeyError:  If *document* is missing ``"id"``, ``"title"``, or
                   ``"abstract"``.
        TypeError: If ``"id"`` is not an int, ``"title"`` is not a str,
                   or ``"abstract"`` is not a str.

    Examples::

        >>> tokenize({"id": 1, "title": "T", "abstract": "The Cat, 123 sat!"})
        {"id": 1, "title": "T", "tokens": ["the", "cat", "sat"]}

        >>> tokenize({"id": 2, "title": "T", "abstract": "COVID-19 and H1N1"})
        {"id": 2, "title": "T", "tokens": ["covid", "and", "h", "n"]}
    """
    _validate_input(document)

    tokens = _split_into_tokens(document["abstract"])

    return {
        "id":     document["id"],
        "title":  document["title"],
        "tokens": tokens,
    }


def tokenize_batch(documents: list[dict]) -> list[dict]:
    """Tokenise a list of parser-output document records.

    Calls :func:`tokenize` for every record and returns the results in
    the same order as the input list.

    Args:
        documents: A list of parser output records.  May be empty.

    Returns:
        A list of tokenised records, one per input record, preserving
        order.  Returns an empty list when *documents* is empty.

    Raises:
        KeyError:  If any record is missing a required field.
        TypeError: If any record has a field with an unexpected type.

    Example::

        >>> tokenize_batch([
        ...     {"id": 1, "title": "A", "abstract": "hello world"},
        ...     {"id": 2, "title": "B", "abstract": "foo bar 42"},
        ... ])
        [
            {"id": 1, "title": "A", "tokens": ["hello", "world"]},
            {"id": 2, "title": "B", "tokens": ["foo", "bar"]},
        ]
    """
    return [tokenize(doc) for doc in documents]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _validate_input(document: dict) -> None:
    """Raise a descriptive exception if *document* violates the input contract.

    Checks performed:
    * ``"id"`` must be present and of type ``int``.
    * ``"title"`` must be present and of type ``str``.
    * ``"abstract"`` must be present and of type ``str``.

    Args:
        document: The dict to validate.

    Raises:
        KeyError:  If any required key is absent.
        TypeError: If any required key has an unexpected type.
    """
    for key in ("id", "title", "abstract"):
        if key not in document:
            raise KeyError(
                f"tokenize() requires key {key!r} in document dict, "
                f"but it is missing.  Received keys: {list(document.keys())}"
            )

    if not isinstance(document["id"], int):
        raise TypeError(
            f"'id' must be an int, got {type(document['id']).__name__!r}."
        )
    if not isinstance(document["title"], str):
        raise TypeError(
            f"'title' must be a str, got {type(document['title']).__name__!r}."
        )
    if not isinstance(document["abstract"], str):
        raise TypeError(
            f"'abstract' must be a str, "
            f"got {type(document['abstract']).__name__!r}."
        )


def _split_into_tokens(text: str) -> list[str]:
    """Apply the full tokenisation pipeline to *text* and return tokens.

    Pipeline (applied in order):

    1. **Lowercase** – ``text.lower()``
    2. **Remove punctuation + digits + non-ASCII** – replace every
       character that is not ``[a-z ]`` with a single space in one
       compiled-regex pass.
    3. **Collapse whitespace** – collapse runs of spaces to one.
    4. **Split** – ``str.split()`` on the resulting string; empty tokens
       are discarded automatically.

    Args:
        text: Raw abstract string (may contain any Unicode).

    Returns:
        An ordered list of lowercase alphabetic token strings.
        Returns an empty list if *text* is empty or contains no
        alphabetic ASCII characters.

    Examples::

        >>> _split_into_tokens("The Cat, 123 sat on the mat!")
        ['the', 'cat', 'sat', 'on', 'the', 'mat']

        >>> _split_into_tokens("COVID-19 and H1N1")
        ['covid', 'and', 'h', 'n']

        >>> _split_into_tokens("")
        []
    """
    # Step 1 – lowercase
    lowered = text.lower()

    # Steps 2+3 – replace everything that is not [a-z ] with a space,
    # then collapse consecutive spaces in one pass each.
    cleaned = _NON_ALPHA.sub(" ", lowered)
    cleaned = _MULTI_SPACE.sub(" ", cleaned)

    # Step 4 – split and discard empties (str.split() handles leading /
    # trailing spaces as well as internal runs automatically).
    return cleaned.split()