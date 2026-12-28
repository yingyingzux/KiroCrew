"""A list gives its visible rows first, and what stands beside it before the others.

An app can build a list row only when it is read, so a walk that reads every row of a
long list spends its time limit there and never reaches the open item. What these tests
pin: the rows in view, the row on each side of them and the content beside the list are
read and numbered first, the other rows after them and only for ``MAX_UNSEEN_ROWS_SECS``;
no row is shown when the one that can say what it holds was not read; every record stands
at its place in the window; an index names the same element in a second read and in the
lookup; and an index among the visible rows is refused once the list was scrolled.
"""

from __future__ import annotations

import base64
import itertools
import math
import random
from dataclasses import replace
from types import SimpleNamespace

import pytest
from computer_use_snapshot_macos_helpers import (  # noqa: F401
    _APP,
    _req,
    _stage_element,
    _stage_window,
    fakes_fixture,
)
from test_computer_use_ffi import _Fakes

from kiro_crew.computer_use import (
    credential_fields,
    macos_ffi,
    render,
    snapshot_macos,
    type_text_macos,
    walk_stop,
)
from kiro_crew.computer_use.types import ElementRec, Snapshot
from kiro_crew.platform.context import current_context, scoped_context
from kiro_crew.platform.defaults import DefaultCredentialPolicy
from kiro_crew.testing.synthetic_credentials import aws_secret, synth

pytestmark = pytest.mark.usefixtures("fresh_darwin_libc_handles")


def _row(fakes: _Fakes, name: str) -> int:
    return _stage_element(
        fakes, {"role": "AXRow", "children": [{"role": "AXStaticText", "value": name}]}
    )


def _key_line(seed: int) -> str:
    """A line as a private key has them."""
    return base64.b64encode(random.Random(seed).randbytes(48)).decode()


def _see(fakes: _Fakes, table: int, rows: list[int], attribute: str = "AXVisibleRows") -> None:
    fakes.ax.attrs[(table, attribute)] = fakes.new_array(rows)


def _table(fakes: _Fakes, rows: list[int], visible: list[int]) -> int:
    table = _stage_element(fakes, {"role": "AXTable", "title": "Items"})
    fakes.ax.attrs[(table, "AXRows")] = fakes.new_array(rows)
    if visible:
        _see(fakes, table, visible)
    return table


def _column(fakes: _Fakes, cells: list[int]) -> int:
    column = _stage_element(fakes, {"role": "AXColumn"})
    _see(fakes, column, cells, "AXChildren")
    return column


def _with_columns(fakes: _Fakes, lines: "list[tuple[str, ...]]", visible: "slice | None") -> int:
    """A window with a table of *lines*, whose columns hold the cells of the rows again."""
    cells = [
        [_stage_element(fakes, {"role": "AXStaticText", "value": text}) for text in line]
        for line in lines
    ]
    rows = [_stage_element(fakes, {"role": "AXRow"}) for _ in lines]
    for row, own in zip(rows, cells):
        _see(fakes, row, own, "AXChildren")
    table = _table(fakes, rows, rows[visible] if visible else [])
    columns = [_column(fakes, [own[at] for own in cells]) for at in range(len(lines[0]))]
    _see(fakes, table, [*rows, *columns], "AXChildren")
    return _beside(fakes, table)


def _shown(window: int, **budget: int) -> "tuple[list[str], str]":
    """The texts a read gives, and the reply."""
    with macos_ffi.ax_read_scope():
        records, stats = _walked(window, **budget)
    snap = Snapshot(app=_APP, elements=records, truncated=stats.truncated)
    return _texts(render.cleaned(snap).elements), render.render_tree(snap, text_limit=500)


def _beside(fakes: _Fakes, *first: int) -> int:
    """A window of the elements *first* with a text after them. Returns the window."""
    text = _stage_element(fakes, {"role": "AXTextArea", "value": "The open item"})
    window = _stage_window(fakes)
    fakes.ax.attrs[(window, "AXChildren")] = fakes.new_array([*first, text])
    return window


def _walked(window: int, **budget: int) -> "tuple[tuple[ElementRec, ...], object]":
    records, stats, _ = snapshot_macos._walk(window, _req(**budget))
    return records, stats


def _texts(records: "tuple[ElementRec, ...]") -> list[str]:
    return [rec.value for rec in records if rec.value]


def _by_index(records: "tuple[ElementRec, ...]") -> list[str]:
    return _texts(tuple(sorted(records, key=lambda rec: rec.index)))


def _stop_after(monkeypatch: pytest.MonkeyPatch, reads: int) -> None:
    """The clock stands still, then passes every deadline after *reads* native reads."""
    left = itertools.chain(itertools.repeat(0.0, reads), itertools.repeat(1e9))
    clock = SimpleNamespace(monotonic=lambda: next(left))
    monkeypatch.setattr(snapshot_macos, "time", clock)


@pytest.fixture(name="no_time_for_the_rest")
def no_time_fixture(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(snapshot_macos, "MAX_UNSEEN_ROWS_SECS", 0.0)


@pytest.mark.parametrize("first", [0, 3, 8], ids=["whole", "from-the-middle", "last-lines"])
def test_a_key_whose_first_rows_were_not_read(
    fakes: _Fakes, monkeypatch: pytest.MonkeyPatch, first: int
):
    """The rows in view are read first, and those above them may stay unread."""
    monkeypatch.setattr(snapshot_macos, "MAX_UNSEEN_ROWS_SECS", 0.0, raising=False)
    dashes, kind = "-" * 5, "RSA PRIVATE" + " KEY"
    body = [*(_key_line(seed) for seed in range(7)), "c2hvcnQx"]
    lines = [f"{dashes}BEGIN {kind}{dashes}", *body, f"{dashes}END {kind}{dashes}", "After it."]
    rows = [_row(fakes, line) for line in lines]
    _beside(fakes, _table(fakes, rows, rows[first:]))
    snap = snapshot_macos.build_snapshot(_APP, _req())
    tree = render.render_tree(snap, text_limit=500)
    assert [line for line in body if line[:12] in tree] == []
    assert '"The open item"' in tree


@pytest.mark.parametrize("seconds", [0.0, 60.0], ids=["no-time", "time"])
@pytest.mark.parametrize(
    ("label", "value"),
    [("Authorization: Bearer", "qx7-lm2.pw9zz"), ("aws_access_key_id = AKIA", "")],
)
def test_a_value_whose_label_is_in_the_row_above(
    fakes: _Fakes, monkeypatch: pytest.MonkeyPatch, label: str, value: str, seconds: float
):
    """The row above those in view is read with them, however little time the others get."""
    monkeypatch.setattr(snapshot_macos, "MAX_UNSEEN_ROWS_SECS", seconds, raising=False)
    if not value:
        label, value = f"aws_access_key_id = AKIA{'QX7LM2PW9ZZT4RVB'}", f'"{aws_secret()}"'
    lines = [*(f"Row {i}" for i in range(9)), label, value, "The next one"]
    rows = [_row(fakes, line) for line in lines]
    _beside(fakes, _table(fakes, rows, rows[10:]))
    snap = snapshot_macos.build_snapshot(_APP, _req())
    tree = render.render_tree(snap, text_limit=500)
    assert value.strip('"')[:12] not in tree and '"The next one"' in tree


def test_the_rows_in_view_are_read_in_order_with_the_one_on_each_side(fakes: _Fakes):
    rows = [_row(fakes, f"Row {i}") for i in range(8)]
    records, _stats = _walked(_beside(fakes, _table(fakes, rows, rows[3:5])))
    piece = [f"Row {i}" for i in range(2, 6)]
    assert _by_index(records) == [*piece, "The open item", "Row 0", "Row 1", "Row 6", "Row 7"]


@pytest.mark.parametrize("budget", [{}, {"max_nodes": 9}, {"max_depth": 3}], ids=str)
@pytest.mark.parametrize("cap", [512, 3])
def test_no_row_is_shown_without_the_one_above_it(
    fakes: _Fakes, monkeypatch: pytest.MonkeyPatch, budget: dict, cap: int
):
    """Wherever a read stops: by time, by the node budget or by the child cap."""
    monkeypatch.setattr(snapshot_macos, "MAX_CHILDREN_PER_NODE", cap)
    rows = [_row(fakes, f"Row {i}") for i in range(12)]
    window = _beside(fakes, _table(fakes, rows, rows[5:8]))
    seen = set()
    for reads in range(1, 900, 7):
        with pytest.MonkeyPatch.context() as patch, macos_ffi.ax_read_scope():
            _stop_after(patch, reads)
            records, _stats = _walked(window, **budget)
        snap = render.cleaned(Snapshot(app=_APP, elements=records))
        read = [int(text[4:]) for text in _texts(records) if text.startswith("Row")]
        shown = [int(text[4:]) for text in _texts(snap.elements) if text.startswith("Row")]
        assert [at for at in shown if at and at - 1 not in read] == []
        assert [at for at in shown if at != 11 and at + 1 not in read] == []
        seen.add(tuple(shown))
    assert len(seen) > 1


def test_a_row_whose_neighbour_was_not_read_says_so(fakes: _Fakes, no_time_for_the_rest: None):
    rows = [_row(fakes, f"Row {i}") for i in range(9)]
    _beside(fakes, _table(fakes, rows, rows[4:6]))
    snap = render.cleaned(snapshot_macos.build_snapshot(_APP, _req()))
    hidden = credential_fields.BESIDE_UNREAD
    assert _texts(snap.elements) == [hidden, "Row 4", "Row 5", hidden, "The open item"]


@pytest.mark.parametrize("last", ["mine", "secret"])
def test_a_value_named_by_the_row_below(fakes: _Fakes, no_time_for_the_rest: None, last: str):
    """The last row in view, and the one below it, which stands above an unread one."""
    secret, key_id = f'"{aws_secret()}"', f"aws_access_key_id = AKIA{'QX7LM2PW9ZZT4RVB'}"
    lines = ["Top", "Next", *([secret] if last == "mine" else ["Mid", secret]), key_id, "End"]
    rows = [_row(fakes, line) for line in lines]
    _beside(fakes, _table(fakes, rows, rows[1:3]))
    tree = render.render_tree(snapshot_macos.build_snapshot(_APP, _req()), text_limit=500)
    assert secret.strip('"')[:12] not in tree and '"Next"' in tree


_KEY_ID = "aws_access_key_id = AKIA" + "QX7LM2PW9ZZT4RVB"


@pytest.mark.parametrize("cap", [512, 4])
def test_a_secret_in_view_waits_for_the_row_below_it(
    fakes: _Fakes, monkeypatch: pytest.MonkeyPatch, cap: int
):
    """Both are in view, and the read stops between them, at every point it can."""
    monkeypatch.setattr(snapshot_macos, "MAX_CHILDREN_PER_NODE", cap)
    secret = aws_secret()
    lines = [("Top", "a"), ("Mid", "b"), ("Key", f'"{secret}"'), ("ID", _KEY_ID), ("End", "c")]
    window = _with_columns(fakes, lines, slice(1, 5))
    told = set()
    for reads in range(1, 700, 3):
        with pytest.MonkeyPatch.context() as patch:
            _stop_after(patch, reads)
            texts, tree = _shown(window)
        assert secret[:12] not in tree, reads
        told.update(texts)
    for nodes in range(1, 40):
        assert secret[:12] not in _shown(window, max_nodes=nodes)[1], nodes
    assert {"Mid", credential_fields.BESIDE_UNREAD} <= told


def test_a_secret_whose_id_is_two_rows_away(fakes: _Fakes, no_time_for_the_rest: None):
    """An unread row stands behind the row above those in view."""
    secret = aws_secret()
    lines = [_KEY_ID, "Example user", f'"{secret}"', "Next", "Last", "More", "End"]
    rows = [_row(fakes, line) for line in lines]
    window = _beside(fakes, _table(fakes, rows, rows[2:4]))
    texts, tree = _shown(window)
    assert secret[:12] not in tree and "Next" in texts


@pytest.mark.parametrize("seen", [1, 2], ids=["alone", "with-a-line-before"])
def test_the_last_line_of_a_key_whose_end_stands_above_an_unread_row(
    fakes: _Fakes, no_time_for_the_rest: None, seen: int
):
    """Its first lines were not read, and the END line is the row below those in view."""
    dashes, last = "-" * 5, synth(44, "abcdefghijkmnpqrstuvwxyz23456789", 5)
    lines = [f"{dashes}BEGIN PRIVATE" + f" KEY{dashes}", *(_key_line(i) for i in range(4)), last]
    lines += [f"{dashes}END PRIVATE" + f" KEY{dashes}", "After it", "End"]
    rows = [_row(fakes, line) for line in lines]
    window = _beside(fakes, _table(fakes, rows, rows[6 - seen : 6]))
    texts, tree = _shown(window)
    assert last[:12] not in tree and credential_fields.WITHHELD in texts


class TestAListInsideARow:
    def _nested(self, fakes: _Fakes, inner_seen: int) -> int:
        inner_rows = [_row(fakes, f"Inner {i}") for i in range(6)]
        rows = [_row(fakes, f"Outer {i}") for i in range(4)]
        _see(fakes, rows[1], [_table(fakes, inner_rows, inner_rows[:inner_seen])], "AXChildren")
        return _beside(fakes, _table(fakes, rows, rows))

    def test_only_the_rows_at_the_gap_are_left_out(self, fakes: _Fakes, no_time_for_the_rest: None):
        hidden = credential_fields.BESIDE_UNREAD
        texts, _tree = _shown(self._nested(fakes, 2))
        assert texts == [
            "Outer 0",
            "Inner 0",
            "Inner 1",
            hidden,
            hidden,
            "Outer 3",
            "The open item",
        ]

    def test_the_child_cap_makes_a_gap_too(self, fakes: _Fakes, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(snapshot_macos, "MAX_CHILDREN_PER_NODE", 5)
        hidden = credential_fields.BESIDE_UNREAD
        texts, _tree = _shown(self._nested(fakes, 0))
        assert texts[4:] == ["Inner 3", hidden, hidden, "Outer 3", "The open item"]


def test_a_row_with_no_text_does_not_stand_for_a_neighbour(
    fakes: _Fakes, no_time_for_the_rest: None
):
    rows = [_row(fakes, text) for text in ("Top", "Next", "", "In view", "Mid", "Low", "End")]
    texts, _tree = _shown(_beside(fakes, _table(fakes, rows, rows[3:5])))
    hidden = credential_fields.BESIDE_UNREAD
    assert texts == [hidden, "Mid", hidden, "The open item"]


def test_a_key_in_rows_without_a_name_of_their_own(fakes: _Fakes, no_time_for_the_rest: None):
    """The containers are left out of the tree, and the rows are told by their position."""
    lines = [f"{'-' * 5}BEGIN PRIVATE KEY{'-' * 5}", *(_key_line(seed) for seed in range(8))]
    items = [
        _stage_element(
            fakes, {"role": "AXGroup", "children": [{"role": "AXStaticText", "value": line}]}
        )
        for line in lines
    ]
    box = _stage_element(fakes, {"role": "AXList", "title": "Items"})
    _see(fakes, box, items, "AXChildren")
    _see(fakes, box, items[4:7], "AXVisibleChildren")
    _beside(fakes, box)
    snap = snapshot_macos.build_snapshot(_APP, _req())
    assert "AXGroup" not in [rec.role for rec in snap.elements]
    tree = render.render_tree(snap, text_limit=500)
    assert [line for line in lines[1:] if line[:12] in tree] == []


def test_ordinary_rows_below_unread_ones_are_shown_as_they_are(
    fakes: _Fakes, no_time_for_the_rest: None
):
    names = ["Screenshot", "Quarterly-planning", "Meeting notes", "IMG_20261227", "general"]
    rows = [_row(fakes, name) for name in (*(f"Row {i}" for i in range(9)), *names)]
    _beside(fakes, _table(fakes, rows, rows[9:]))
    snap = snapshot_macos.build_snapshot(_APP, _req())
    tree = render.render_tree(snap, text_limit=500)
    assert snap.walk_stop == walk_stop.ROWS and "REDACTED" not in tree
    assert [name for name in names if f'"{name}"' not in tree] == []


def test_a_window_reads_the_same_however_many_rows_there_was_time_for(
    fakes: _Fakes, monkeypatch: pytest.MonkeyPatch
):
    """Typing compares two readings of a window to tell that its text has arrived."""
    rows = [_row(fakes, f"Row {i}") for i in range(9)]
    _beside(fakes, _table(fakes, rows, rows[5:7]))

    def read(seconds: float) -> "type_text_macos.Reading | None":
        monkeypatch.setattr(snapshot_macos, "MAX_UNSEEN_ROWS_SECS", seconds)
        return type_text_macos._read_window(_APP, None, "open")

    quick, slow = read(math.inf), read(0.0)
    assert type_text_macos._same(slow, quick) and slow is not None and slow.shown == 1


@pytest.mark.parametrize("seconds", [math.inf, 0.0], ids=["read", "not-read"])
def test_text_that_only_a_column_shows_counts_when_both_readings_have_it(
    fakes: _Fakes, monkeypatch: pytest.MonkeyPatch, seconds: float
):
    rows = [_row(fakes, f"Row {i}") for i in range(9)]
    table = _table(fakes, rows, rows[5:7])
    cell = _stage_element(fakes, {"role": "AXStaticText", "value": "old"})
    _see(fakes, table, [*rows, _column(fakes, [cell])], "AXChildren")
    _beside(fakes, table)
    monkeypatch.setattr(snapshot_macos, "MAX_UNSEEN_ROWS_SECS", seconds)
    before = type_text_macos._read_window(_APP, None, "new")
    fakes.ax.attrs[(cell, "AXValue")] = fakes.new_string("new")
    after = type_text_macos._read_window(_APP, None, "new")
    assert before is not None and after is not None
    assert type_text_macos._same(before, after) is (seconds == 0.0)


class _Unasked(DefaultCredentialPolicy):
    @property
    def rules_read_one_text(self) -> bool:
        raise RuntimeError("not now")


@pytest.mark.parametrize(
    ("declared", "from_the_top"),
    [("missing", True), (False, True), (1, True), (True, False), ("raises", True)],
)
def test_an_installed_policy_says_whether_rows_may_be_left_unread(
    fakes: _Fakes, monkeypatch: pytest.MonkeyPatch, declared: object, from_the_top: bool
):
    """Its rule can need the row above, as this one does unless it says that none does."""
    monkeypatch.setattr(snapshot_macos, "MAX_UNSEEN_ROWS_SECS", 0.0)

    class _Own(DefaultCredentialPolicy):
        def redact(self, text: str) -> str:
            return super().redact(text).replace("Badge no.\n4711", "[badge]")

    own = _Unasked() if declared == "raises" else _Own()
    if declared not in ("raises", "missing"):
        own.rules_read_one_text = declared  # type: ignore[attr-defined]
    rows = [_row(fakes, text) for text in ("Top", "Badge no.", "4711", "Row 0", "Row 1")]
    window = _beside(fakes, _table(fakes, rows, rows[2:4]))
    assert "Top" not in _texts(_walked(window)[0])
    with scoped_context(replace(current_context(), credentials=own)):
        records, _stats = _walked(window)
        snap = snapshot_macos.build_snapshot(_APP, _req())
        tree = render.render_tree(snap, text_limit=500)
    assert ("Top" in _texts(records)) is from_the_top
    if from_the_top:
        assert _by_index(records)[:5] == ["Top", "Badge no.", "4711", "Row 0", "Row 1"]
    if declared not in ("raises",) and declared is not True:
        assert "4711" not in tree


def test_a_key_is_known_with_such_a_policy_too(fakes: _Fakes, monkeypatch: pytest.MonkeyPatch):
    """The built-in rule for a key whose first rows were not read stays on."""
    monkeypatch.setattr(snapshot_macos, "MAX_UNSEEN_ROWS_SECS", 0.0)

    class _One(DefaultCredentialPolicy):
        rules_read_one_text = True

    line = _key_line(3)
    rows = [_row(fakes, text) for text in (f"{'-' * 5}BEGIN PRIVATE" + f" KEY{'-' * 5}", line)]
    window = _beside(fakes, _table(fakes, rows, rows[1:]))
    with scoped_context(replace(current_context(), credentials=_One())):
        snap = snapshot_macos.build_snapshot(_APP, _req())
        assert line[:12] not in render.render_tree(snap, text_limit=500)
    assert window


class TestTheRowsInViewComeFirst:
    @pytest.mark.parametrize("attribute", ["AXVisibleRows", "AXVisibleChildren"])
    def test_they_and_the_content_are_numbered_before_the_others(
        self, fakes: _Fakes, attribute: str
    ):
        rows = [_row(fakes, f"Row {i}") for i in range(6)]
        table = _table(fakes, rows, [])
        _see(fakes, table, rows[2:4], attribute)
        records, stats = _walked(_beside(fakes, table))
        assert _by_index(records)[:5] == [*(f"Row {i}" for i in range(1, 5)), "The open item"]
        # Each stands where it is in the window, and every one was read.
        assert _texts(records) == [*(f"Row {i}" for i in range(6)), "The open item"]
        assert sorted(rec.index for rec in records) == list(range(len(records)))
        assert (stats.truncated, stats.stop) == (False, "")

    def test_the_content_is_read_when_there_is_no_time_for_the_other_rows(
        self, fakes: _Fakes, no_time_for_the_rest: None
    ):
        rows = [_row(fakes, f"Row {i}") for i in range(6)]
        records, stats = _walked(_beside(fakes, _table(fakes, rows, rows[2:4])))
        assert _texts(records) == [*(f"Row {i}" for i in range(1, 5)), "The open item"]
        assert (stats.truncated, stats.time_truncated) == (True, False)
        assert (stats.stop, stats.pending) == (walk_stop.ROWS, 2)
        snap = Snapshot(
            app=_APP, elements=records, truncated=True, walk_stop=stats.stop, walk_pending=2
        )
        note = walk_stop.truncated_note(snap, response_cut=False)
        assert "so 2 were not read" in note and "scroll a list" in note

    def test_a_list_inside_a_visible_row_keeps_its_place(self, fakes: _Fakes):
        inner_rows = [_row(fakes, f"Inner {i}") for i in range(3)]
        inner = _table(fakes, inner_rows, inner_rows[:1])
        rows = [_row(fakes, "Outer 0"), _row(fakes, "Outer 1"), _row(fakes, "Outer 2")]
        fakes.ax.attrs[(rows[1], "AXChildren")] = fakes.new_array([inner])
        records, _ = _walked(_beside(fakes, _table(fakes, rows, rows[1:2])))
        assert _by_index(records)[:5] == [
            *("Outer 0", "Inner 0", "Inner 1"),
            *("Outer 2", "The open item"),
        ]
        assert _texts(records) == [
            "Outer 0",
            *("Inner 0", "Inner 1", "Inner 2"),
            "Outer 2",
            "The open item",
        ]

    def test_a_list_named_by_its_children_reads_its_visible_ones_first(self, fakes: _Fakes):
        """No ``AXRows``: the children are the rows and ``AXVisibleChildren`` the subset."""
        items = [_row(fakes, f"Item {i}") for i in range(6)]
        box = _stage_element(fakes, {"role": "AXList", "title": "Items"})
        _see(fakes, box, items, "AXChildren")
        _see(fakes, box, items[3:5], "AXVisibleChildren")
        records, _ = _walked(_beside(fakes, box))
        assert _by_index(records)[:5] == [*(f"Item {i}" for i in range(2, 6)), "The open item"]
        assert _texts(records) == [*(f"Item {i}" for i in range(6)), "The open item"]

    def test_nothing_in_view_is_not_an_attribute_the_app_lacks(self, fakes: _Fakes):
        rows = [_row(fakes, f"Row {i}") for i in range(3)]
        table = _table(fakes, rows, [])
        _see(fakes, table, [])
        assert _by_index(_walked(_beside(fakes, table))[0])[0] == "The open item"

    def test_a_frozen_first_row_keeps_the_rows_in_order(self, fakes: _Fakes):
        rows = [_row(fakes, f"Row {i}") for i in range(8)]
        bar = _stage_element(fakes, {"role": "AXStaticText", "value": "Footer"})
        table = _table(fakes, rows, [rows[0], rows[5]])
        _see(fakes, table, [*rows, bar], "AXChildren")
        records, _ = _walked(_beside(fakes, table))
        assert _by_index(records)[:6] == [*(f"Row {i}" for i in (0, 1, 4, 5, 6)), "Footer"]
        assert _texts(records) == [*(f"Row {i}" for i in range(8)), "Footer", "The open item"]

    @pytest.mark.parametrize("header", [False, True])
    def test_visible_rows_past_the_child_cap_take_the_allowance_first(
        self, fakes: _Fakes, monkeypatch: pytest.MonkeyPatch, header: bool
    ):
        """Whatever stands beside the rows in the visible set, and never more than the cap."""
        monkeypatch.setattr(snapshot_macos, "MAX_CHILDREN_PER_NODE", 5)
        rows = [_row(fakes, f"Row {i}") for i in range(12)]
        table = _table(fakes, rows, [])
        head = _stage_element(fakes, {"role": "AXGroup", "title": "Header"})
        _see(fakes, table, [*([head] if header else []), *rows[8:11]], "AXVisibleChildren")
        records, stats = _walked(_beside(fakes, table))
        assert _by_index(records)[:5] == [f"Row {i}" for i in range(7, 12)]
        assert "Header" not in [rec.title for rec in records]
        assert (stats.truncated, stats.stop) == (True, walk_stop.CHILDREN)

    @pytest.mark.parametrize("seen", [0, 4], ids=["not-said", "all"])
    def test_a_list_that_hides_no_row_reads_in_order(self, fakes: _Fakes, seen: int):
        rows = [_row(fakes, f"Row {i}") for i in range(4)]
        records, _ = _walked(_beside(fakes, _table(fakes, rows, rows[:seen])))
        assert [rec.index for rec in records] == list(range(len(records)))
        assert {rec.place for rec in records} == {()}

    def test_a_cut_walk_releases_every_row(self, fakes: _Fakes, no_time_for_the_rest: None):
        rows = [_row(fakes, f"Row {i}") for i in range(6)]
        window = _beside(fakes, _table(fakes, rows, rows[2:4]))
        before = len(fakes.heap.live)
        _walked(window)
        assert len(fakes.heap.live) == before


class TestAnIndexNamesTheSameElement:
    def test_the_lookup_finds_a_row_out_of_view_without_the_short_limit(
        self, fakes: _Fakes, monkeypatch: pytest.MonkeyPatch
    ):
        rows = [_row(fakes, f"Row {i}") for i in range(6)]
        window = _beside(fakes, _table(fakes, rows, rows[2:4]))
        records, _ = _walked(window)
        monkeypatch.setattr(snapshot_macos, "MAX_UNSEEN_ROWS_SECS", 0.0)
        for rec in records:
            again, _, element = snapshot_macos._walk(window, _req(), keep_index=rec.index)
            found = next(r for r in again if r.index == rec.index)
            assert render.fingerprint(found) == render.fingerprint(rec)
            assert element is not None

    def test_an_index_among_the_visible_rows_differs_once_the_list_was_scrolled(
        self, fakes: _Fakes
    ):
        """The rows have no title, so the row's number is what tells them apart."""
        rows = [_row(fakes, f"Row {i}") for i in range(9)]
        table = _table(fakes, rows, rows[1:3])
        window = _beside(fakes, table)
        before = {rec.index: rec for rec in _walked(window)[0]}
        _see(fakes, table, rows[4:6])
        after = {rec.index: rec for rec in _walked(window)[0]}
        first = next(i for i, rec in before.items() if rec.role == "AXRow")
        assert after[first].role == "AXRow"
        assert render.fingerprint(before[first]) != render.fingerprint(after[first])
        # What is beside the list is the same element.
        text = next(i for i, rec in before.items() if rec.value == "The open item")
        assert render.fingerprint(before[text]) == render.fingerprint(after[text])

    def test_a_scrolled_outer_list_changes_the_identity_of_an_inner_row(self, fakes: _Fakes):
        """Two outer rows hold the same list, so only the outer row tells them apart."""
        outer = []
        for _ in range(6):
            button = {"role": "AXButton", "title": "Edit", "actions": ["AXPress"]}
            inner_rows = [
                _stage_element(fakes, {"role": "AXRow", "children": [button]}) for _ in range(3)
            ]
            row = _stage_element(fakes, {"role": "AXRow"})
            _see(fakes, row, [_table(fakes, inner_rows, inner_rows[:1])], "AXChildren")
            outer.append(row)
        table = _table(fakes, outer, outer[:1])
        window = _beside(fakes, table)
        before = {rec.index: rec for rec in _walked(window)[0]}
        _see(fakes, table, outer[3:4])
        after = {rec.index: rec for rec in _walked(window)[0]}
        edit = min(i for i, rec in before.items() if rec.title == "Edit")
        assert after[edit].title == "Edit"
        assert render.fingerprint(before[edit]) != render.fingerprint(after[edit])

    def test_a_scrolled_list_whose_rows_in_view_fill_the_cap(
        self, fakes: _Fakes, monkeypatch: pytest.MonkeyPatch
    ):
        """No other row is left to read later, and the list can be scrolled all the same."""
        monkeypatch.setattr(snapshot_macos, "MAX_CHILDREN_PER_NODE", 2)
        rows = [_row(fakes, f"Row {i}") for i in range(6)]
        table = _table(fakes, rows, rows[0:2])
        window = _beside(fakes, table)
        before = {rec.index: rec for rec in _walked(window)[0]}
        _see(fakes, table, rows[3:5])
        after = {rec.index: rec for rec in _walked(window)[0]}
        first = next(i for i, rec in before.items() if rec.role == "AXRow")
        assert render.fingerprint(before[first]) != render.fingerprint(after[first])

    def test_a_row_past_the_cap_is_told_apart_with_no_index_from_the_app(
        self, fakes: _Fakes, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(snapshot_macos, "MAX_CHILDREN_PER_NODE", 3)
        rows = [_row(fakes, "Same text") for _ in range(9)]
        table = _table(fakes, rows, rows[6:7])
        window = _beside(fakes, table)
        before = {rec.index: rec for rec in _walked(window)[0]}
        _see(fakes, table, rows[7:8])
        after = {rec.index: rec for rec in _walked(window)[0]}
        row = min(i for i, rec in before.items() if rec.role == "AXRow")
        assert render.fingerprint(before[row]) != render.fingerprint(after[row])

    def test_an_untitled_button_beside_the_list_is_told_apart_too(self, fakes: _Fakes):
        """A visible row with more cells moves every index after it."""
        rows = [
            _stage_element(
                fakes,
                {"role": "AXRow", "children": [{"role": "AXButton"} for _ in range(cells)]},
            )
            for cells in (1, 2, 1)
        ]
        table = _table(fakes, rows, rows[:1])
        buttons = [_stage_element(fakes, {"role": "AXButton"}) for _ in range(3)]
        window = _beside(fakes, table, *buttons)
        before = {rec.index: rec for rec in _walked(window)[0]}
        _see(fakes, table, rows[1:2])
        after = {rec.index: rec for rec in _walked(window)[0]}
        second = next(i for i, rec in before.items() if rec.place == (2,))
        assert after[second].role == "AXButton"
        assert render.fingerprint(before[second]) != render.fingerprint(after[second])


class TestAWalkThatStops:
    def test_a_row_cut_among_its_cells_counts_once(self, fakes: _Fakes):
        cells = [{"role": "AXStaticText", "value": f"c{i}"} for i in range(6)]
        rows = [_stage_element(fakes, {"role": "AXRow", "children": cells}) for _ in range(5)]
        table = _table(fakes, rows, rows[:1])
        window = _beside(fakes, table)
        stops = set()
        for reads in range(1, 700, 9):
            with pytest.MonkeyPatch.context() as patch, macos_ffi.ax_read_scope():
                _stop_after(patch, reads)
                before = len(fakes.heap.live)
                records, stats = _walked(window)
            assert len(fakes.heap.live) == before
            if stats.stop == walk_stop.ROWS:
                assert 0 < stats.pending <= 3
                assert "The open item" in _texts(records)
            else:
                assert stats.stop in (walk_stop.TIME, "")
            assert stats.truncated is bool(stats.stop)
            stops.add(stats.stop)
        assert stops == {walk_stop.ROWS, walk_stop.TIME, ""}

    def test_no_read_is_sent_past_the_deadline(self, fakes: _Fakes):
        window = _beside(fakes, _table(fakes, [_row(fakes, "Row")], []))
        with macos_ffi.ax_read_scope():
            macos_ffi.ax_stop_reads_when(lambda: True)
            assert macos_ffi.ax_reads_stopped() and not macos_ffi.ax_read_timed_out()
            assert macos_ffi.ax_str(window, "AXTitle") == ""
            macos_ffi.ax_stop_reads_when(None)
            assert macos_ffi.ax_str(window, "AXTitle") == "Fixture Window"

    def test_rows_past_the_cap_are_counted_with_the_unread_ones(
        self, fakes: _Fakes, monkeypatch: pytest.MonkeyPatch, no_time_for_the_rest: None
    ):
        monkeypatch.setattr(snapshot_macos, "MAX_CHILDREN_PER_NODE", 5)
        rows = [_row(fakes, f"Row {i}") for i in range(30)]
        _, stats = _walked(_beside(fakes, _table(fakes, rows, rows[8:10])))
        assert (stats.stop, stats.pending) == (walk_stop.ROWS, 26)


class TestTheColumnsOfAList:
    """A column holds the rows again, or their cells, those out of view too."""

    def _with_column(self, fakes: _Fakes, rows: list[int], visible: list[int]) -> int:
        table = _table(fakes, rows, visible)
        field = {"role": "AXTextField", "subrole": "AXSecureTextField"}
        only = {"role": "AXButton", "title": "Only here"}
        column = _stage_element(fakes, {"role": "AXColumn", "children": [only, field]})
        _see(fakes, table, [*rows, column], "AXChildren")
        return _beside(fakes, table)

    def test_they_are_read_after_the_rows_out_of_view(self, fakes: _Fakes):
        rows = [_row(fakes, f"Row {i}") for i in range(6)]
        records, stats = _walked(self._with_column(fakes, rows, rows[:1]))
        index = {rec.title or rec.value: rec.index for rec in records}
        assert index["The open item"] < index["Row 5"] < index["Only here"]
        assert stats.saw_secure is True and not stats.truncated

    def test_they_stand_beside_the_rows_when_none_is_out_of_view(self, fakes: _Fakes):
        records, _stats = _walked(self._with_column(fakes, [_row(fakes, "Row 0")], []))
        assert [rec.index for rec in records] == list(range(len(records)))
        assert [rec.title for rec in records if rec.title][-1] == "Only here"

    @pytest.mark.parametrize("seconds", [math.inf, 0.0])
    @pytest.mark.parametrize("visible", [None, slice(1, 4)], ids=["all", "scrolled"])
    def test_a_token_is_no_more_shown_there_than_in_its_row(
        self,
        fakes: _Fakes,
        monkeypatch: pytest.MonkeyPatch,
        visible: "slice | None",
        seconds: float,
    ):
        monkeypatch.setattr(snapshot_macos, "MAX_UNSEEN_ROWS_SECS", seconds)
        token = "qx7-lm2." + "pw9zz-k4"
        lines = [("Name", f"v{i}") for i in range(7)]
        lines[2] = ("Authorization: Bearer", token)
        texts, tree = _shown(_with_columns(fakes, lines, visible))
        assert token not in tree and "v1" in texts and "v3" in texts
        if seconds:
            assert credential_fields.WITHHELD in texts and texts.count("v3") == 2

    def test_a_column_among_the_rows_is_known_too(self, fakes: _Fakes):
        """A table with no ``AXRows``: its children are the rows and the columns."""
        token = "qx7-lm2." + "pw9zz-k4"
        lines = [("Name", "v0"), ("Authorization: Bearer", token), ("Name", "v2")]
        window = _with_columns(fakes, lines, None)
        for key in [key for key in fakes.ax.attrs if key[1] == "AXRows"]:
            del fakes.ax.attrs[key]
        texts, tree = _shown(window)
        assert token not in tree and texts.count("v2") == 2

    def test_a_copy_of_a_row_past_the_cap_is_not_shown(
        self, fakes: _Fakes, monkeypatch: pytest.MonkeyPatch
    ):
        """The column takes as many children as the table, which shares its own with it."""
        monkeypatch.setattr(snapshot_macos, "MAX_CHILDREN_PER_NODE", 5)
        lines = [(f"v{i}",) for i in range(9)]
        texts, _tree = _shown(_with_columns(fakes, lines, slice(0, 2)))
        # Five of the table: rows 0 to 3 and the column. The column takes rows 0 to 4.
        hidden = credential_fields.BESIDE_UNREAD
        assert texts == [
            "v0",
            "v1",
            "v2",
            hidden,
            "v0",
            "v1",
            "v2",
            hidden,
            hidden,
            "The open item",
        ]

    def test_they_wait_when_the_cap_leaves_no_row_out_of_view(
        self, fakes: _Fakes, monkeypatch: pytest.MonkeyPatch, no_time_for_the_rest: None
    ):
        monkeypatch.setattr(snapshot_macos, "MAX_CHILDREN_PER_NODE", 5)
        lines = [(f"v{i}", f"w{i}") for i in range(9)]
        window = _with_columns(fakes, lines, slice(0, 2))
        records, stats = _walked(window)
        assert _by_index(records)[-1] == "The open item"
        assert "AXColumn" not in [rec.role for rec in records]
        assert stats.stop == walk_stop.COLUMNS

    def test_a_note_says_when_one_was_not_finished(self, fakes: _Fakes, no_time_for_the_rest: None):
        rows = [_row(fakes, f"Row {i}") for i in range(6)]
        records, stats = _walked(self._with_column(fakes, rows, rows[:1]))
        assert (stats.truncated, stats.stop, stats.pending) == (True, walk_stop.COLUMNS, 4)
        snap = Snapshot(app=_APP, elements=records, truncated=True, walk_stop=stats.stop)
        assert "only a column has can be missing" in walk_stop.truncated_note(
            snap, response_cut=False
        )
