"""The texts of a window or an app list with every credential taken out of them.

A reply shows each text on one line, cut to its limit, and may leave rows out. A credential
is known by all of it and by what stands around it: half a token, a password without its
label, or a line of a private key whose first line stood in the row above, matches nothing.
So :func:`clean_rows` finds the credentials in the texts as the app gave them, uncut and in
document order, all read together, and whatever cuts or places a text afterwards has only
cleaned ones. A text is judged by what stood beside it only when that was read: a list row
beside one that was not read is searched, and then not shown.

Only a text changes, never which row holds it: a credential that runs over several texts
leaves its tag in each one it touches. A row's index, role and frame are not texts.
"""

from __future__ import annotations

import hashlib
from bisect import bisect_right
from collections.abc import Sequence

from kiro_crew.computer_use import policy
from kiro_crew.computer_use.types import (
    COLUMN_COPY,
    COLUMN_COPY_CUT,
    UNREAD_ABOVE,
    UNREAD_BESIDE,
)

#: Stands for a text, or the part of it, that a credential was taken out of.
WITHHELD = "[REDACTED: credential]"
#: Stands for a text of a list row while the row beside it was not read: that one can say
#: what this one holds.
BESIDE_UNREAD = "[not shown: the row beside it was not read]"
#: How much of each end of a longer text is searched, so that a document of any size costs
#: a bounded time. No reply shows as much, and no private key is as long.
END = 1_000_000
#: How long a line of a private key is, but for its last.
_KEY_LINE = 64
_BEGINS, _ENDS = "-----BEGIN ", "-----END "
#: What an unread row can say: the ID that a secret key some rows away goes with, and the
#: label of the token in the next row.
_KEY_ID, _LABEL = "AKIA" + "Q7" * 8, "Authorization: Bearer"
_BASE64 = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=")
#: One credential: where it starts and ends in the text that was read, and its tag.
_Span = tuple[int, int, str]


def clean_rows(rows: Sequence[Sequence[str]], unread: Sequence[str] = ()) -> list[tuple[str, ...]]:
    """*rows*, each the texts of one row in their order, with no credential in any text.

    *unread* is ``ElementRec.unread`` of each, where a list was not read whole.
    """
    if not any(unread):
        return _clean_all(rows)
    cleaned = _clean_all(without_unread_context(rows, unread))
    if UNREAD_BESIDE in unread:
        # A row beside an unread one was searched with the others, since it can say what those
        # hold. Then it stands for the unread one, which can name a key further away.
        cleaned = _clean_all(
            [
                (_KEY_ID, *("" for _ in row[1:])) if missing == UNREAD_BESIDE else row
                for row, missing in zip(cleaned, unread)
            ]
        )
    return [
        tuple(BESIDE_UNREAD if text else text for text in row) if missing == UNREAD_BESIDE else left
        for row, left, missing in zip(rows, cleaned, unread)
    ]


def as_rows_show(
    rows: Sequence[Sequence[str]], cleaned: Sequence[tuple[str, ...]], unread: Sequence[str]
) -> list[tuple[str, ...]]:
    """*cleaned*, with each text of a table column as the row that holds it shows it.

    A column holds its table's rows again, with other neighbours. A text that no row holds is
    the column's own when every row was read, and else can be one of a row that was not.
    """
    copies = (COLUMN_COPY, COLUMN_COPY_CUT)
    shown: dict[str, str] = {}
    for row, left, missing in zip(rows, cleaned, unread):
        if missing not in copies:
            for text, said in zip(row, left):
                if shown.get(text) != text:
                    shown[text] = said

    def copy(text: str, said: str, missing: str) -> str:
        there = shown.get(text, BESIDE_UNREAD if missing == COLUMN_COPY_CUT else text)
        return said if not text or there == text else there

    return [
        (
            tuple(copy(text, said, missing) for text, said in zip(row, left))
            if missing in copies
            else left
        )
        for row, left, missing in zip(rows, cleaned, unread)
    ]


def can_be_named(text: str) -> bool:
    """Whether a row that is not read can make a credential of *text*, by naming it."""
    around = [(_LABEL,), (text,), (_KEY_ID,)]
    return clean_rows(around, ["", UNREAD_ABOVE, ""])[1] != (text,)


def clean(text: str) -> str:
    """*text*, which is read with no other text beside it, with no credential in it."""
    return _clean([text])[0]


def _clean_all(rows: Sequence[Sequence[str]]) -> list[tuple[str, ...]]:
    left = iter(_clean([text for row in rows for text in row]))
    return [tuple(next(left) for _ in row) for row in rows]


def ends(text: str) -> str:
    """*text*, or both ends of one too long to search. A key of the whole stands between
    them, so two texts are told apart by their middles too."""
    if len(text) <= 2 * END:
        return text
    return f"{text[:END]}\n…{text_key(text)}…\n{text[-END:]}"


def text_key(text: str) -> str:
    """What *text* is told from another by, where the text itself is not kept."""
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest() if text else ""


def without_unread_context(
    rows: Sequence[Sequence[str]], unread: Sequence[str]
) -> list[tuple[str, ...]]:
    """*rows* without the lines of a private key whose first line may be in an unread row.

    *unread* is ``ElementRec.unread`` of each. Below unread rows a whole text of nothing but
    base64 lines goes when one is as long as a line of a key, and a shorter one when the
    END line of a private key follows it. A text with a space or a full stop in it, or a
    short one, is an ordinary text. A block that a BEGIN line opens is left for
    :func:`clean_rows`, which knows its end.
    """
    kept = [list(row) for row in rows]
    opened = False
    last: tuple[list[str], int] | None = None
    for row, missing in zip(kept, unread):
        if missing == UNREAD_BESIDE:
            opened = False  # what was opened can have ended in an unread row
        for at, text in enumerate(row):
            begins, ends_at = text.rfind(_BEGINS), text.rfind(_ENDS)
            if begins >= 0 or opened:
                opened = begins > ends_at or (opened and ends_at < 0)
                last = None
                continue
            body, end, rest = text.partition(_ENDS)
            lines = [bare for line in body.split("\n") if (bare := line.strip().strip("\"'`,;"))]
            if missing in ("", COLUMN_COPY) or not (lines or end):
                continue
            closes = "PRIVATE KEY" in rest.partition("\n")[0]
            key = lines and (closes or max(map(len, lines)) >= _KEY_LINE)
            if not all(map(_BASE64.issuperset, lines)):
                last = None
            elif key:
                row[at], last = f"{WITHHELD}\n{end}{rest}" if end else WITHHELD, None
            else:
                if closes and last is not None:
                    last[0][last[1]] = WITHHELD
                last = None if end else (row, at)
    return [tuple(row) for row in kept]


def _clean(texts: list[str]) -> list[str]:
    from kiro_crew.security.redaction import _credential_redaction_plan

    document, places = _joined(texts)
    spans = _with_key_lines(document, list(_credential_redaction_plan(document)[0]))
    if spans:
        texts = _cut_out(document, places, spans)
        document, places = _joined(texts)
    redacted = policy.redact_result(document)
    if redacted == document:
        return texts
    # The installed policy knows more than the plan, and says only what is left. Each text
    # goes through it alone, and is shown only when that is what the policy leaves of it
    # among the others too: a match over several texts takes every one it touches.
    alone = [policy.redact_result(text) if text else text for text in texts]
    left, whole = _apart(redacted), _apart(_joined(alone)[0])
    return [
        WITHHELD if text and left.count(_apart(text)) < whole.count(_apart(text)) else text
        for text in alone
    ]


def _apart(text: str) -> str:
    """*text* with a line break of its own on each side of every line, to count texts in."""
    return "\n" + text.replace("\n", "\n\n") + "\n"


def _joined(texts: Sequence[str]) -> tuple[str, list[tuple[int, int]]]:
    """*texts*, each on lines of its own, and where each starts and ends in that."""
    places: list[tuple[int, int]] = []
    at = 0
    for text in texts:
        places.append((at, at + len(text)))
        at += len(text) + 1 if text else 0
    return "\n".join(text for text in texts if text), places


def _with_key_lines(document: str, spans: list[_Span]) -> list[_Span]:
    """*spans* of *document* in order and apart, with the first and last line of each
    private key they hold.

    The plan keeps those lines. One left in a row, with the other in another row or cut
    off, would mark all that a tree writes after it as the key, the next index included.
    """
    from kiro_crew.security.redaction_structured.armour import detect_armour
    from kiro_crew.security.redaction_structured.table import TABLE

    if not spans:
        return []
    hits, _opens, blocks = detect_armour(document, TABLE.armour, final=True)
    keys = blocks + [(hit.anchor, hit.end) for hit in hits]
    merged: list[_Span] = []
    for start, end, tag in sorted(spans + [(start, end, WITHHELD) for start, end in keys]):
        if merged and start < merged[-1][1]:
            first, last, kept = merged[-1]
            merged[-1] = (first, max(end, last), kept)
        else:
            merged.append((start, end, tag))
    return merged


def _cut_out(document: str, places: Sequence[tuple[int, int]], spans: Sequence[_Span]) -> list[str]:
    """The text at each of *places* in *document*, with the tag of each of *spans* there."""
    cleaned: list[str] = []
    for at, stop in places:
        pieces: list[str] = []
        for start, end, tag in spans[bisect_right(spans, at, key=lambda span: span[1]) :]:
            if start >= stop or at >= stop:
                break
            pieces += (document[at : max(at, start)], tag)
            at = end
        cleaned.append("".join((*pieces, document[at:stop])))
    return cleaned
