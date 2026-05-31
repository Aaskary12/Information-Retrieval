"""
med_parser.py
-------------
Parser for the MED (Medline/Glasgow) plain-text IR test collection.

Collection facts
~~~~~~~~~~~~~~~~
* File:        ``MED.ALL``
* Source:      University of Glasgow IR resources
  (http://ir.dcs.gla.ac.uk/resources/test_collections/medl/)
* Size:        1 033 documents
* Encoding:    ASCII / Latin-1

MED.ALL format specification
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The file is a concatenation of document records.  Each record contains
**exactly two tagged sections**, separated by bare newlines:

.. code-block:: text

    .I <integer_id>
    .W
    <text line 1>
    <text line 2>
    ...
    .I <next_id>
    .W
    ...

Tag semantics
~~~~~~~~~~~~~
``.I`` – **Document identifier** (integer, 1-based, sequential)
    The tag is followed by a single space and then the numeric ID on the
    same line, e.g. ``.I 1``.

``.W`` – **Document text** (abstract)
    Everything that follows ``.W`` until the next ``.I`` tag (or
    end-of-file) is the body of the document.  The MED collection
    contains *no explicit title field* (``.T``).  To satisfy the
    pipeline contract ``{"id", "title", "abstract"}``, this parser
    derives the title from the first sentence of ``.W`` (text up to and
    including the first full-stop ``"."``).  If no full-stop is found
    the entire text is used for both fields.

Output contract
~~~~~~~~~~~~~~~
Every returned dict strictly conforms to:

.. code-block:: python

    {
        "id":       int,   # numeric document identifier
        "title":    str,   # first sentence of .W text (derived)
        "abstract": str,   # full .W text, normalised whitespace
    }

Known quirks of MED.ALL
~~~~~~~~~~~~~~~~~~~~~~~
* Text lines may be wrapped at arbitrary column widths.
* A record's ``.W`` text can contain internal blank lines.
* The numeric IDs are sequential (1–1033) with no gaps in the standard
  distribution, but the parser does **not** rely on that assumption.
* There is no ``.T`` (title) section — unlike CACM, CISI, or Cranfield.
"""

from __future__ import annotations

import re
from pathlib import Path


# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

#: Compiled pattern that matches the start of a new document record.
#: Captures the integer ID that follows ``.I``.
_RECORD_START: re.Pattern[str] = re.compile(r"^\.I\s+(\d+)\s*$")

#: Compiled pattern that matches the ``.W`` section header line.
_SECTION_W: re.Pattern[str] = re.compile(r"^\.W\s*$")

#: Other possible section markers (not used in MED, but guard against
#: malformed input from related collections such as CACM or Cranfield).
_ANY_SECTION: re.Pattern[str] = re.compile(r"^\.[A-Z]\s*$")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def parse_med_collection(file_path: str | Path) -> list[dict]:
    """Parse a MED.ALL collection file and return all document records.

    This is the primary entry point for the MED parser.  It reads the
    file at *file_path*, extracts every document record, and returns
    them as a list of dicts in the order they appear in the file.

    The MED collection uses only two section tags per document:

    * ``.I <id>``  – starts a new document record; ``<id>`` is an int.
    * ``.W``       – the document text (abstract) follows on subsequent
                     lines until the next ``.I`` tag or EOF.

    Because MED.ALL has no explicit title field (``.T``), the title is
    **derived** from the first sentence of the ``.W`` text (the
    substring up to and including the first ``.`` character).  The full
    ``.W`` text is always stored in ``"abstract"``.

    Args:
        file_path: Path to the ``MED.ALL`` file (str or
            :class:`pathlib.Path`).  Both absolute and relative paths
            are accepted.

    Returns:
        A list of document dicts, one per non-empty record, in file
        order.  Each dict conforms to the parser output contract::

            {
                "id":       int,   # document identifier from .I tag
                "title":    str,   # derived from first sentence of .W
                "abstract": str,   # full .W text, whitespace-normalised
            }

        An empty list is returned if the file contains no valid records.

    Raises:
        TypeError:       If *file_path* is not a ``str`` or ``Path``.
        FileNotFoundError: If *file_path* does not exist on disk.
        IsADirectoryError: If *file_path* points to a directory.
        ValueError:      If the file is completely empty (zero bytes) or
                         contains no recognisable ``.I`` markers.
        UnicodeDecodeError: If the file cannot be decoded with the
                         default (UTF-8 / Latin-1 fallback) strategy.

    Example::

        >>> records = parse_med_collection("MED.ALL")
        >>> len(records)
        1033
        >>> records[0]
        {
            'id': 1,
            'title': 'correlation between maternal and fetal plasma '
                     'levels of glucose and free fatty acids .',
            'abstract': 'correlation between maternal and fetal plasma '
                        'levels of glucose and free fatty acids ...'
        }
    """
    # -- input validation ---------------------------------------------------
    _validate_file_path(file_path)

    path = Path(file_path)

    # -- read file ----------------------------------------------------------
    raw_text = _read_file(path)

    if not raw_text.strip():
        raise ValueError(
            f"File is empty or contains only whitespace: {path}"
        )

    # -- parse raw text into records ----------------------------------------
    raw_records = _split_into_raw_records(raw_text)

    if not raw_records:
        raise ValueError(
            f"No document records found in file: {path}. "
            "Verify that the file is in MED.ALL format "
            "(.I <id> / .W / <text>)."
        )

    # -- convert raw records to output dicts --------------------------------
    documents: list[dict] = []
    for doc_id, raw_w_text in raw_records:
        record = _build_record(doc_id, raw_w_text)
        if record is not None:
            documents.append(record)

    return documents


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _validate_file_path(file_path: object) -> None:
    """Raise an appropriate exception if *file_path* is not usable.

    Checks performed (in order):

    1. *file_path* must be a ``str`` or :class:`pathlib.Path`.
    2. The resolved path must exist on disk.
    3. The resolved path must not be a directory.

    Args:
        file_path: The value to validate.

    Raises:
        TypeError:         If *file_path* is not a ``str`` or ``Path``.
        FileNotFoundError: If the path does not exist.
        IsADirectoryError: If the path is a directory.
    """
    if not isinstance(file_path, (str, Path)):
        raise TypeError(
            f"file_path must be a str or pathlib.Path, "
            f"got {type(file_path).__name__!r}."
        )

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"MED collection file not found: {path}"
        )

    if path.is_dir():
        raise IsADirectoryError(
            f"Expected a file, got a directory: {path}"
        )


def _read_file(path: Path) -> str:
    """Read *path* to a string, trying UTF-8 then Latin-1.

    MED.ALL was distributed in the 1990s and is nominally ASCII, but
    some copies contain Latin-1 bytes (e.g. accented characters in
    author names or chemical formulae).  We therefore try UTF-8 first
    (strict) and fall back to Latin-1 (which never raises a decoding
    error for 8-bit byte sequences).

    Args:
        path: A :class:`pathlib.Path` that is known to exist and be a
              regular file.

    Returns:
        The full contents of the file as a single string.

    Raises:
        UnicodeDecodeError: If neither UTF-8 nor Latin-1 can decode the
            file (in practice this should never happen with Latin-1).
    """
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="latin-1")


def _split_into_raw_records(text: str) -> list[tuple[int, str]]:
    """Split the full file text into ``(doc_id, raw_w_text)`` pairs.

    The function implements a line-by-line state machine with three
    states:

    ``SEEKING_ID``
        Waiting for a ``.I <id>`` line.  Blank lines and unrecognised
        content are silently skipped.

    ``SEEKING_W``
        A ``.I`` line has been seen; waiting for the ``.W`` line that
        must follow it.  Any ``.I`` encountered here restarts the state
        machine (handles a record whose ``.W`` section was omitted).

    ``IN_W``
        Accumulating the body text until the next ``.I`` or EOF.

    Args:
        text: The complete file contents as a single string.

    Returns:
        An ordered list of ``(doc_id, raw_w_text)`` tuples, one per
        record in which the ``.W`` section is non-empty after stripping.
        Records where ``.W`` text is absent or blank are omitted (these
        correspond to the "ignore empty records" requirement).
    """
    records: list[tuple[int, str]] = []

    # State variables
    current_id: int | None = None
    w_lines: list[str] = []
    state: str = "SEEKING_ID"   # SEEKING_ID | SEEKING_W | IN_W

    def _flush() -> None:
        """Commit the current accumulation buffer as a finished record."""
        if current_id is not None and w_lines:
            raw_w = "\n".join(w_lines)
            records.append((current_id, raw_w))

    for line in text.splitlines():
        # ---- Check for .I (document boundary) ----------------------------
        id_match = _RECORD_START.match(line)
        if id_match:
            # Flush any previously accumulated record
            _flush()
            current_id = int(id_match.group(1))
            w_lines = []
            state = "SEEKING_W"
            continue

        # ---- Check for .W section header ---------------------------------
        if _SECTION_W.match(line):
            if state == "SEEKING_W":
                state = "IN_W"
            # If we see .W while already IN_W (pathological duplicate),
            # we treat it as a literal text line — fall through below.
            else:
                # Treat as body text (very unlikely but safe)
                if state == "IN_W":
                    w_lines.append(line)
            continue

        # ---- Skip other section markers (guard against mixed corpora) ----
        if _ANY_SECTION.match(line) and state == "IN_W":
            # A non-.W section header inside the body; treat as boundary.
            # This should not occur in well-formed MED.ALL but provides
            # robustness if a CACM/Cranfield file is accidentally supplied.
            continue

        # ---- Accumulate body text ----------------------------------------
        if state == "IN_W":
            w_lines.append(line)

    # Flush the final record
    _flush()

    return records


def _build_record(doc_id: int, raw_w_text: str) -> dict | None:
    """Convert a raw ``(doc_id, raw_w_text)`` pair into an output dict.

    Normalises whitespace in the body text, derives a title from the
    first sentence, and returns a dict that satisfies the parser output
    contract.

    The derived title is the substring of the normalised text from
    position 0 up to and including the first ``"."`` character.  If no
    full-stop is present in the text, the entire text is used as the
    title as well.

    Args:
        doc_id:     The integer document ID from the ``.I`` tag.
        raw_w_text: Raw multi-line string from the ``.W`` section.

    Returns:
        A dict ``{"id": int, "title": str, "abstract": str}`` when the
        text is non-empty after normalisation; ``None`` otherwise (so
        the caller can skip the record and satisfy the "ignore empty
        records" requirement).
    """
    abstract = _normalise_whitespace(raw_w_text)

    if not abstract:
        return None

    title = _derive_title(abstract)

    return {
        "id": doc_id,
        "title": title,
        "abstract": abstract,
    }


def _normalise_whitespace(text: str) -> str:
    """Collapse internal whitespace and strip leading/trailing whitespace.

    MED.ALL line-wraps text at approximately 72 characters.  Consecutive
    whitespace characters (including newlines) are replaced by a single
    space so that the abstract is returned as a single flowing string.

    Args:
        text: Raw multi-line text from a ``.W`` section.

    Returns:
        A single-line string with all whitespace runs collapsed to one
        space, with no leading or trailing whitespace.  Returns an empty
        string if *text* contains only whitespace.
    """
    return re.sub(r"\s+", " ", text).strip()


def _derive_title(abstract: str) -> str:
    """Return a title derived from the first sentence of *abstract*.

    The MED collection has no explicit ``.T`` (title) field.  The
    first sentence — defined as the substring up to and including the
    **first full-stop** (``"."``) — is used as a proxy title.

    If the abstract contains no full-stop, the entire abstract text is
    returned as the title.

    Args:
        abstract: Normalised (single-line) abstract string.

    Returns:
        The derived title string (non-empty, since callers verify that
        *abstract* itself is non-empty before calling this function).

    Examples::

        >>> _derive_title("foo bar baz . more text here .")
        'foo bar baz .'
        >>> _derive_title("no period in this text")
        'no period in this text'
    """
    dot_index = abstract.find(".")
    if dot_index == -1:
        return abstract
    return abstract[: dot_index + 1].strip()


def _validate_record(record: dict) -> bool:
    """Return ``True`` if *record* satisfies the parser output contract.

    A valid record must have:

    * Key ``"id"`` with a value that is an :class:`int`.
    * Key ``"title"`` with a value that is a non-empty :class:`str`.
    * Key ``"abstract"`` with a value that is a non-empty :class:`str`.

    This function is intended for use in unit tests and defensive
    assertions; it is **not** called on the hot path.

    Args:
        record: The document dict to validate.

    Returns:
        ``True`` if all contract constraints are satisfied, ``False``
        otherwise.
    """
    if not isinstance(record, dict):
        return False

    if not isinstance(record.get("id"), int):
        return False

    title = record.get("title")
    if not isinstance(title, str) or not title:
        return False

    abstract = record.get("abstract")
    if not isinstance(abstract, str) or not abstract:
        return False

    return True