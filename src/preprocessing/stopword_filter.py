"""
stopword_filter.py
------------------
Removes stopwords from tokenised records produced by the tokenizer stage.

Pipeline position
~~~~~~~~~~~~~~~~~
    Parser  →  Tokenizer  →  **Stopword Filter**  →  (Indexer — future)

Architecture contracts
~~~~~~~~~~~~~~~~~~~~~~
Input  (tokenizer output — passed in unchanged):
    {"id": int, "title": str, "tokens": list[str]}

Output (identical shape, tokens list filtered):
    {"id": int, "title": str, "tokens": list[str]}

The output shape is intentionally identical to the tokenizer output so
that downstream consumers are stage-agnostic.

Default stopword file
~~~~~~~~~~~~~~~~~~~~~
``data/stopwords.txt`` in the project root.  The file format is:

* One word per line.
* Lines starting with ``#`` are comments and are ignored.
* Blank lines are ignored.
* Words are normalised to lowercase on load.

Comparison rule
~~~~~~~~~~~~~~~
Stopword matching is **case-insensitive**: each token is lowercased before
lookup.  Because the tokenizer already lowercases every token, this is
a no-op in normal pipeline use but provides a safety net when the filter
is called in isolation with mixed-case tokens.
"""

from __future__ import annotations

from pathlib import Path


# ---------------------------------------------------------------------------
# Default stopword file path  (relative to project root)
# ---------------------------------------------------------------------------

_DEFAULT_SW_FILE: Path = Path(__file__).resolve().parent.parent.parent / "data" / "stopwords.txt"


# ---------------------------------------------------------------------------
# Public API  — names match the specification
# ---------------------------------------------------------------------------


def load_stopwords(file_path: str | Path = _DEFAULT_SW_FILE) -> set[str]:
    """Load a stopword list from a plain-text file.

    File format:
    * One stopword per line.
    * Lines whose first non-whitespace character is ``#`` are treated as
      comments and skipped.
    * Blank or whitespace-only lines are skipped.
    * Every loaded word is lowercased so that lookups are always
      case-insensitive.

    Args:
        file_path: Path to the stopword file.  Defaults to
            ``data/stopwords.txt`` relative to the project root.
            Accepts both :class:`str` and :class:`pathlib.Path`.

    Returns:
        A :class:`set` of lowercase stopword strings.  Returns an empty
        set if the file exists but contains no valid words.

    Raises:
        TypeError:         If *file_path* is not a ``str`` or ``Path``.
        FileNotFoundError: If *file_path* does not exist on disk.
        IsADirectoryError: If *file_path* points to a directory.

    Example::

        >>> sw = load_stopwords("data/stopwords.txt")
        >>> "the" in sw
        True
        >>> "aspirin" in sw
        False
    """
    if not isinstance(file_path, (str, Path)):
        raise TypeError(
            f"file_path must be a str or pathlib.Path, "
            f"got {type(file_path).__name__!r}."
        )

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Stopword file not found: {path}"
        )
    if path.is_dir():
        raise IsADirectoryError(
            f"Expected a file, got a directory: {path}"
        )

    stopwords: set[str] = set()
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):   # skip blank lines and comments
            continue
        stopwords.add(line.lower())            # normalise to lowercase

    return stopwords


def remove_stopwords(document: dict, stopwords: set[str]) -> dict:
    """Remove stopword tokens from a single tokenised document record.

    Each token in ``document["tokens"]`` is lowercased before lookup so
    that matching is always case-insensitive, regardless of how the
    tokens were originally produced.

    The ``"id"`` and ``"title"`` fields are copied verbatim to the
    output.  Token order is preserved; only matching tokens are dropped.

    Args:
        document:  A tokenizer-output record::

                       {"id": int, "title": str, "tokens": list[str]}

        stopwords: A set of lowercase stopword strings, as returned by
                   :func:`load_stopwords`.  Must not be ``None`` — callers
                   are responsible for loading the set before calling
                   this function.

    Returns:
        A new dict with the same shape::

            {"id": int, "title": str, "tokens": list[str]}

        ``tokens`` contains only those tokens from the input that are
        **not** in *stopwords* (case-insensitive comparison).  The
        relative order of surviving tokens is unchanged.

    Raises:
        KeyError:  If *document* is missing ``"id"``, ``"title"``, or
                   ``"tokens"``.
        TypeError: If ``"id"`` is not an ``int``, ``"title"`` is not a
                   ``str``, ``"tokens"`` is not a ``list``, or
                   *stopwords* is not a ``set``.

    Example::

        >>> sw = {"and", "the", "is"}
        >>> doc = {"id": 1, "title": "T",
        ...        "tokens": ["aspirin", "and", "the", "platelet"]}
        >>> remove_stopwords(doc, sw)
        {"id": 1, "title": "T", "tokens": ["aspirin", "platelet"]}
    """
    _validate_document(document)
    _validate_stopwords_arg(stopwords)

    filtered = [
        tok for tok in document["tokens"]
        if tok.lower() not in stopwords
    ]

    return {
        "id":     document["id"],
        "title":  document["title"],
        "tokens": filtered,
    }


def remove_stopwords_batch(
    documents: list[dict],
    stopwords: set[str],
) -> list[dict]:
    """Remove stopwords from a list of tokenised document records.

    Calls :func:`remove_stopwords` for every record and returns the
    results in the same order as the input list.  Document order is
    strictly preserved.

    Args:
        documents: A list of tokenizer-output records.  May be empty.
        stopwords: A set of lowercase stopword strings, as returned by
                   :func:`load_stopwords`.

    Returns:
        A list of filtered records, one per input record, in the same
        order.  Returns an empty list when *documents* is empty.

    Raises:
        KeyError:  If any record is missing a required field.
        TypeError: If any record has a field with an unexpected type, or
                   if *stopwords* is not a ``set``.

    Example::

        >>> sw = load_stopwords()
        >>> results = remove_stopwords_batch(tokenized_docs, sw)
        >>> len(results) == len(tokenized_docs)
        True
    """
    _validate_stopwords_arg(stopwords)
    return [remove_stopwords(doc, stopwords) for doc in documents]


# ---------------------------------------------------------------------------
# Aliases — preserve the names used in the Phase 1 skeleton and test file
# ---------------------------------------------------------------------------

#: Alias for :func:`load_stopwords` — used by the Phase 1 test skeleton.
load_stopwords_from_file = load_stopwords

#: Alias for :func:`remove_stopwords` — used by the Phase 1 skeleton.
filter_stopwords = remove_stopwords

#: Alias for :func:`remove_stopwords_batch` — used by the Phase 1 skeleton.
filter_stopwords_batch = remove_stopwords_batch


# ---------------------------------------------------------------------------
# Internal validation helpers
# ---------------------------------------------------------------------------


def _validate_document(document: dict) -> None:
    """Raise a descriptive exception if *document* violates the input contract.

    Checks:
    * ``"id"``     — present, type ``int``.
    * ``"title"``  — present, type ``str``.
    * ``"tokens"`` — present, type ``list``.

    Args:
        document: The dict to validate.

    Raises:
        KeyError:  If any required key is absent.
        TypeError: If any required key has an unexpected type.
    """
    for key in ("id", "title", "tokens"):
        if key not in document:
            raise KeyError(
                f"remove_stopwords() requires key {key!r} in document dict. "
                f"Received keys: {list(document.keys())}"
            )

    if not isinstance(document["id"], int):
        raise TypeError(
            f"'id' must be an int, got {type(document['id']).__name__!r}."
        )
    if not isinstance(document["title"], str):
        raise TypeError(
            f"'title' must be a str, got {type(document['title']).__name__!r}."
        )
    if not isinstance(document["tokens"], list):
        raise TypeError(
            f"'tokens' must be a list, got {type(document['tokens']).__name__!r}."
        )


def _validate_stopwords_arg(stopwords: object) -> None:
    """Raise TypeError if *stopwords* is not a :class:`set`.

    Args:
        stopwords: The value to check.

    Raises:
        TypeError: If *stopwords* is not a ``set``.
    """
    if not isinstance(stopwords, set):
        raise TypeError(
            f"stopwords must be a set, got {type(stopwords).__name__!r}. "
            "Call load_stopwords() first."
        )