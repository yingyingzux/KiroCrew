"""The children the macOS walk reads now, and those it leaves for the end of the window.

An app can build a list row only when it is read, which costs a hundred times what a row
on the screen costs. So a list's children are read as two things: the whole ordered
list, and which of it is in view. The walk (``snapshot_macos._walk``) lists the rows in
view in place, with the row on each side of them, everything beside the list next, and
the other rows last.

:func:`children_of_list` splits one list, and :func:`unread` says of each record what
stood beside it and was not read. Nothing here reads a row itself.
"""

from __future__ import annotations

from bisect import bisect_left
from typing import Any, Collection, Iterable, Mapping, NamedTuple, Sequence

from kiro_crew.computer_use import macos_ffi
from kiro_crew.computer_use.tree_cut import AFTER_ROWS
from kiro_crew.computer_use.types import (
    AX_CHILDREN,
    AX_DESCRIPTION,
    AX_EXPANDED,
    AX_ROLE,
    AX_ROWS,
    AX_SELECTED,
    AX_VALUE,
    AX_VISIBLE_CHILDREN,
    AX_VISIBLE_ROWS,
    COLUMN_COPY,
    COLUMN_COPY_CUT,
    TRAIT_EDITABLE,
    TRAIT_EXPANDED,
    TRAIT_SELECTED,
    UNREAD_ABOVE,
    UNREAD_BESIDE,
)

# The attributes a node's value text comes from, first non-empty wins. ``AXTitle`` is
# not one: the walk reads it once per node, into the record's title.
_VALUE_ATTRIBUTES: tuple[str, ...] = (AX_VALUE, AX_DESCRIPTION)
#: A table lists its columns beside its rows. Their children are the rows, or the cells
#: the rows hold, those out of view too.
AX_COLUMN_ROLE = "AXColumn"


class Siblings:
    """One container's children on the walk's stack, for the rows held for them.

    ``held_upto`` is the last child position a row is held for or already reached; the
    children are popped in position order, so a held row is spent when its child is
    popped.
    """

    __slots__ = ("count", "held_upto")

    def __init__(self, count: int) -> None:
        self.count = count
        self.held_upto = 0


class Entry(NamedTuple):
    """One node on the walk's stack."""

    element: Any
    depth: int
    #: False only for the caller's root.
    owned: bool = True
    #: The sibling group it is child ``position`` of, when the walk holds rows for it.
    run: "Siblings | None" = None
    position: int = 0
    #: Its position among its parent's children, after those of every element above it.
    place: tuple[int, ...] = ()


class Rows(NamedTuple):
    """The rows of one list, by position."""

    total: int
    #: Those the walk takes. The child cap leaves the others out.
    kept: frozenset[int]
    #: Where the columns stand among the list's children.
    columns: frozenset[int] = frozenset()


class Children(NamedTuple):
    """One node's children, each a retained element with its position."""

    now: list[tuple[Any, int]]
    #: List rows out of view, in the list's order.
    later: list[tuple[Any, int]] = []
    #: The columns of a list that has such rows.
    columns: list[tuple[Any, int]] = []
    rows: "Rows | None" = None
    capped: bool = False

    def every(self) -> list[Any]:
        """All of them in the container's order."""
        parts = (*self.now, *self.later, *self.columns)
        return [child for child, _ in sorted(parts, key=lambda at: at[1])]


def unread(
    lists: Mapping[tuple[int, ...], Rows],
    columns: Collection[tuple[int, ...]],
    left: Iterable[tuple[int, ...]],
    places: Sequence[tuple[int, ...]],
    said: Sequence[bool],
) -> tuple[list[str], int]:
    """``ElementRec.unread`` of the record at each of *places*, and how many rows were not
    read whole.

    *columns* are the places of the table columns, *left* those the walk came to and did not
    list, and *said* tells the records that have a text. What a row holds can stand in the
    text before or after it. So of every gap in a list, the row with the next text on each
    side is :data:`UNREAD_BESIDE`, in view or not. The other rows below it are
    :data:`UNREAD_ABOVE`.
    """

    def rows_around(place: tuple[int, ...]) -> list[tuple[int, ...]]:
        """The place of each list row *place* is in or is, the outermost first."""
        return [
            place[: depth + 1]
            for depth, position in enumerate(place)
            if position < AFTER_ROWS and place[:depth] in lists
        ]

    def column_of(place: tuple[int, ...]) -> tuple[int, ...]:
        """The place of the column *place* is in or is, or ``()``."""
        prefixes = (place[: depth + 1] for depth in range(len(place)))
        return next((prefix for prefix in prefixes if prefix in columns), ())

    # A column holds the rows again, so what it holds stands beside none of them.
    gaps = [place for place in left if not column_of(place)]
    parts = {row for gap in gaps for row in rows_around(gap) if row[-1] in lists[row[:-1]].kept}
    count = len(parts) + sum(rows.total - len(rows.kept) for rows in lists.values())
    for at, rows in lists.items():
        before = -1
        for position in (*sorted(rows.kept), rows.total):
            if position > before + 1:
                gaps.append((*at, before + 1))
            before = position

    first: dict[tuple[int, ...], tuple[int, ...]] = {}
    beside: set[tuple[int, ...]] = set()
    texts = sorted(
        place for place, has_text in zip(places, said) if has_text and not column_of(place)
    )
    for gap in gaps:
        cut = {row[:-1] for row in rows_around(gap)}
        for at in cut:
            first[at] = min(gap, first.get(at, gap))
        after = bisect_left(texts, gap)
        for near in texts[max(after - 1, 0) : after + 1]:
            around = rows_around(near)
            if any(row[:-1] in cut for row in around):
                beside.add(around[-1])

    def mark(place: tuple[int, ...]) -> str:
        column = column_of(place)
        if column and column != place:
            return COLUMN_COPY_CUT if column[:-1] in first else COLUMN_COPY
        around = rows_around(place)
        if around and around[-1] in beside:
            return UNREAD_BESIDE
        below = any(first.get(row[:-1], place) < place for row in around)
        return UNREAD_ABOVE if below else ""

    return [mark(place) for place in places], count


def dedup_against(seen: list, found: list, limit: int) -> list:
    """Entries of *found* not already in *seen*, capped, releasing the rejects.

    Identity comparison via ``CFEqual``, see ``read_children`` in the walk. Rejected entries
    are released here rather than returned, because they are +1 references the walk
    owns and nothing downstream will ever see them again.

    Only reached when a node genuinely exposes children in more than one
    collection, which is the uncommon case; the single-collection path skips this
    scan entirely.
    """
    kept: list = []
    for child in found:
        if len(seen) + len(kept) >= limit or any(
            macos_ffi.same_element(child, other) for other in (*seen, *kept)
        ):
            macos_ffi.release_all([child])
            continue
        kept.append(child)
    return kept


def drop_self_references(parent: object, children: list) -> list:
    """*children* without any entry that IS *parent*, releasing the dropped ones.

    A degraded accessibility server can answer ``AXChildren`` with the element
    itself (measured on macOS 26.5: an ``AXApplication`` listed as its own first
    child). Walking that entry pushes the same element one level deeper on every
    pass, so the walk renders one node repeated to the node budget, reports itself
    truncated, and the fail-closed capture rule then suppresses the screenshot for
    a reason that does not describe the window. The dropped entry is the element
    already being classified, so ``saw_secure`` loses nothing.
    """
    kept: list = []
    for child in children:
        if macos_ffi.same_element(child, parent):
            macos_ffi.release_all([child])
            continue
        kept.append(child)
    return kept


def first_text(element: object) -> tuple[str, bool]:
    """First non-empty text attribute of *element* (value, then description), and whether it
    is the description.

    ``AXTitle`` is never read here: the walk already read it for the title, so a
    node neither reports the same string twice nor pays a second round trip for a
    title it found empty. ``AXDescription`` is the last resort: icon-only buttons
    carry their meaning ONLY there, and without it the model sees an unlabelled
    button it cannot reason about.
    """
    for name in _VALUE_ATTRIBUTES:
        text = macos_ffi.ax_str(element, name)
        if text:
            return text, name == AX_DESCRIPTION
    return "", False


def traits(element: object, *, secure: bool) -> tuple[str, ...]:
    """Observed trait words for *element* (``selected``, ``expanded``, ``editable``).

    Each source attribute is read as a TRI-STATE and only a definite ``True``
    produces a word: ``AXSelected`` is absent on the great majority of elements,
    and turning absent into ``not selected`` would attach a trait to every node in
    the tree.

    ``editable`` comes from ``AXUIElementIsAttributeSettable(AXValue)`` rather than
    from ``AXEnabled``, because those answer different questions: a read-only text
    field (a disabled form input, a log pane) reports ``AXEnabled=true`` with a
    readable value, and typing into it silently does nothing. This is the trait that
    turns that dead end into something the model can see before it acts.

    A *secure* element gets NO traits. Not for tidiness: ``editable`` would confirm
    the password box accepts input, and the established rule for a secure node is
    that only its existence is disclosed, for the same reason its title and value are
    withheld.
    """
    if secure:
        return ()
    words: list[str] = []
    if macos_ffi.ax_bool_opt(element, AX_SELECTED) is True:
        words.append(TRAIT_SELECTED)
    if macos_ffi.ax_bool_opt(element, AX_EXPANDED) is True:
        words.append(TRAIT_EXPANDED)
    if macos_ffi.ax_is_settable(element, AX_VALUE):
        words.append(TRAIT_EDITABLE)
    return tuple(words)


def children_of_list(element: Any, limit: int, *, from_the_top: bool = False) -> Children:
    """The children of a row-bearing *element*, at most *limit* of them.

    The rows are ``AXRows``, or the children of a list that has none, and
    ``AXVisibleRows`` or ``AXVisibleChildren`` says which are in view. Those and the row on
    each side of them take the allowance first, then what is no row, then the other rows
    in order. A list that names no visible subset has every row in view as far as anyone can
    tell, and so has every list with *from_the_top*: its rows are read in order.
    """
    visible = () if from_the_top else (AX_VISIBLE_ROWS, AX_VISIBLE_CHILDREN)
    for name in (AX_ROWS, AX_CHILDREN, AX_VISIBLE_CHILDREN):
        rows = macos_ffi.ax_ordered(element, name, visible, limit=limit)
        if rows.total:
            break
    beside, more = macos_ffi.ax_elements_outside(
        element, (AX_CHILDREN, AX_VISIBLE_CHILDREN), element, name, limit=limit
    )
    listed = [at for at in rows.kept if not macos_ffi.same_element(at[0], element)]
    macos_ffi.release_all(
        [child for child, _ in rows.kept if macos_ffi.same_element(child, element)]
    )
    beside = drop_self_references(element, beside)
    now = [at for at in listed if rows.visible is None or at[1] in rows.around]
    later = [at for at in listed if rows.visible is not None and at[1] not in rows.around]
    room = limit - len(now)
    macos_ffi.release_all(beside[room:])
    del beside[room:]
    room -= len(beside)
    macos_ffi.release_all([child for child, _ in later[room:]])
    dropped = {position for _, position in later[room:]}
    del later[room:]
    kept = frozenset(position for _, position in rows.kept if position not in dropped)
    placed = [(child, AFTER_ROWS + at) for at, child in enumerate(beside)]
    columns = [at for at in placed if macos_ffi.ax_str(at[0], AX_ROLE) == AX_COLUMN_ROLE]
    read = Rows(rows.total, kept, frozenset(position for _, position in columns))
    # A column holds the rows out of view too, so it is as slow as they are, those the cap
    # left out included.
    if rows.visible is None or len(rows.around) == rows.total:
        columns = []
    late = {position for _, position in columns}
    now += [at for at in placed if at[1] not in late]
    capped = more or len(kept) < rows.total or room == 0
    return Children(now, later, columns, read, capped)
