"""macOS apps that have no window to see: hidden, minimized, or running without one.

What was measured on macOS 26 with TextEdit, PowerPoint, Chrome and Electron, another app
in front (``computer-use.md``, "A hidden or minimized window"):

* Accessibility hands out the whole tree of a hidden app and of a minimized window, and an
  element action or a value written there arrives. A hidden app takes keys too.
* A click at a point never arrives, there is no picture, and keys to a minimized window are
  lost, while every call answers success. For those the window has to be shown.
* Writing ``AXHidden`` or ``AXMinimized`` false shows it without bringing its app forward.
  Written to an app that is visible already, ``AXHidden`` false DOES bring it forward, so
  the state is read right before every write.
* An action can show the window by itself: PowerPoint does on Save.

:func:`parked` finds such windows for ``apps_macos.list_apps``. :func:`as_it_was` runs one
action and leaves the window in the state it had. Neither decides whether an app may be
driven: the target policy has said so before an action comes here, and :func:`parked` asks
it before it reads anything of a process.
"""

from __future__ import annotations

import logging
import threading
import time
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from typing import Any, Callable, Collection, Final, Iterator

from kiro_crew.computer_use import (
    apps_macos,
    enable_state,
    floors,
    macos_ffi,
    macos_skylight,
    other_space_macos,
    policy,
    served_call,
)
from kiro_crew.computer_use.types import (
    OFF_HIDDEN,
    OFF_MINIMIZED,
    OFF_NO_WINDOW,
    AppRef,
    ComputerUseError,
    PolicyConfig,
)

logger = logging.getLogger(__name__)

_AX_HIDDEN: Final = "AXHidden"
_AX_MINIMIZED: Final = "AXMinimized"
#: How long a window may take to be on the screen and to stand still there.
SHOW_WAIT_SECS: Final = 3.0
_POLL_SECS: Final = 0.1
#: Time for the app to draw what was off the screen.
_DRAW_SECS: Final = 0.3
#: Time for the app to work through the action, before its state is read again.
_WORK_SECS: Final = 0.4

_ERR_NOT_SHOWN: Final = (
    "nothing was sent: this needs the window of '{app}' on the screen, and it did not come up. "
    "Ask the user to open it"
)
_ERR_MOVED: Final = (
    "nothing was sent: the window of '{app}' came up in another place than the last "
    "computer_get_state read. Call computer_get_state again and take the point from there"
)
_PUT_BACK: Final = "; its window was shown for this and is {state} again"
_PUT_BACK_ITS_OWN: Final = "; the app showed its window by itself, and it is {state} again"
_LEFT: Final = (
    "; its window was {state} before and is on the user's screen now, because {why}. Tell the user"
)
_WHY_IN_FRONT: Final = "the user may be working in it"
_WHY_REFUSED: Final = "the app did not take it back"

#: One at a time: a call that puts a window back must not take it from another one.
_lock = threading.Lock()
#: Of the call that holds the lock.
_current: "list[Shown]" = []


@dataclass
class Shown:
    """What :func:`as_it_was` did."""

    #: What to add to the result, set once the block has ended.
    note: str = ""
    #: The window was put on the screen for the call, not by its app.
    asked: bool = False


def parked(
    represented: "Collection[int]", meant: "Callable[[AppRef], bool]" = lambda _app: True
) -> "tuple[AppRef, ...]":
    """The hidden and minimized apps not *represented* yet, each by one window. Never raises.

    Only an app that can be *meant* is asked for its windows.

    A window with a title is chosen before one without. Its title is the one accessibility
    gives now, as for a window on another Space. One with a refused title, by accessibility
    or by the window list, is left out by itself, and so is one whose title did not come;
    nothing is asked of an app the target policy refuses. Only a window on the Space the
    person has now is read here: one elsewhere is ``other_space_macos``'s.
    """
    found: list[AppRef] = []
    try:
        off = [w for w in other_space_macos.app_windows_off_screen() if w.pid not in represented]
        here = macos_skylight.on_current_space(w.window_id for w in off)
        titles: dict[int, dict[int, str]] = {}
        names: dict[int, str] = {}
        for window in off:
            if window.window_id in here and window.owner_name:
                titles.setdefault(window.pid, {})[window.window_id] = window.title
                names[window.pid] = window.owner_name
        cfg = enable_state.load_policy_config()
        for pid, wanted in titles.items():
            app = apps_macos.identified(AppRef(name=names[pid], pid=pid))
            if meant(app) and policy.check_app(app, cfg, verify_anchor=lambda _app: None) is None:
                windows = _parked_windows(app, wanted, cfg)
                found += sorted(windows, key=lambda ref: not ref.window_title)[:1]
    except Exception:
        logger.debug("hidden and minimized windows could not be read", exc_info=True)
    return tuple(found)


def _parked_windows(app: AppRef, titles: "dict[int, str]", cfg: PolicyConfig) -> "list[AppRef]":
    found = []
    with (
        macos_ffi.ax_read_scope(),
        macos_ffi.ax_application(app.pid) as app_elem,
        closing(other_space_macos.handed_windows(app_elem)) as windows,
    ):
        hidden = macos_ffi.ax_bool_opt(app_elem, _AX_HIDDEN) is True
        for window in windows:
            window_id = macos_ffi.ax_window_id(window)
            minimized = macos_ffi.ax_bool_opt(window, _AX_MINIMIZED) is True
            if window_id not in titles or not (hidden or minimized):
                continue
            now = other_space_macos.title_now(window)
            both = (titles[window_id], now or "")
            # One whose title did not come is not known to be allowed.
            if now is not None and not any(policy.title_is_refused(title, cfg) for title in both):
                # Minimized says more: it takes no keys, and it comes up over everything.
                state = OFF_MINIMIZED if minimized else OFF_HIDDEN
                title = both[1] or both[0]
                found.append(
                    replace(app, window_id=window_id, window_title=title, off_screen=state)
                )
    return found


def await_put_back() -> None:
    """Wait, for as long as a call waits for its turn, while a window is shown for another.

    An app is looked up after this, so that a window shown for a moment does not pass for
    one that is on the screen.
    """
    if _lock.acquire(timeout=served_call.TURN_WAIT_SECS):
        _lock.release()


def is_hidden(pid: int) -> bool:
    """Does *pid* say that it is hidden? BLOCKING, and False when it does not answer."""
    with macos_ffi.ax_read_scope(), macos_ffi.ax_application(pid) as app_elem:
        return macos_ffi.ax_bool_opt(app_elem, _AX_HIDDEN) is True


def without_window(
    represented: "Collection[int]", meant: "Callable[[AppRef], bool]" = lambda _app: True
) -> "tuple[AppRef, ...]":
    """The apps that run with no window at all. Never raises.

    Of the processes the window list names, an application with a place in the Dock whose
    accessibility answers and hands out no window. One that hands out any, a denied one
    say, is not among them.
    """
    found: list[AppRef] = []
    try:
        cfg = enable_state.load_policy_config()
        names = {w.pid: w.owner_name for w in macos_ffi.all_windows(titles=False) if w.owner_name}
        for pid, name in names.items():
            if pid in represented or not apps_macos.has_dock_icon(pid):
                continue
            app = apps_macos.identified(AppRef(name=name, pid=pid, off_screen=OFF_NO_WINDOW))
            if not meant(app):
                continue
            if policy.check_app(app, cfg, verify_anchor=lambda _app: None) is None and _bare(pid):
                found.append(app)
    except Exception:
        logger.debug("apps without a window could not be read", exc_info=True)
    return tuple(found)


def _bare(pid: int) -> bool:
    with macos_ffi.ax_read_scope() as scope, macos_ffi.ax_application(pid) as app_elem:
        with closing(other_space_macos.handed_windows(app_elem)) as windows:
            if next(windows, None) is not None:
                return False
        _present, err = macos_ffi.ax_attr_error(app_elem, other_space_macos.AX_WINDOWS)
        return err == macos_ffi.AX_ERR_SUCCESS and not scope.timed_out


def frame(app: AppRef) -> "tuple[float, float, float, float] | None":
    """The rect of *app*'s window by accessibility, which has it in every state."""
    with macos_ffi.ax_read_scope(), _target(app) as (_app_elem, window):
        return None if window is None else macos_ffi.ax_frame(window)


@contextmanager
def as_it_was(
    app: AppRef, done: Shown, *, show: bool = False, at_point: bool = False
) -> "Iterator[None]":
    """Run the block with *app*'s window on the screen when *show*, and put it back after.

    *done* says what was done once the block has ended, however it ended. A no-op for a
    window that was on the screen or on another Space when the call resolved
    it. The window goes back to the state read here, also when the app showed it by itself,
    when the block raised and when the person pressed Stop; it stays when its app came to
    the front meanwhile, since the person may have taken it. Raises, with nothing sent, when the
    window does not come up, and with *at_point* when it comes up in another place.
    """
    if not app.off_screen:
        yield
        return
    with served_call.turn(_lock):
        was = _states(app)
        before = frame(app) if at_point else None
        behind = apps_macos.is_frontmost(app.pid) is not True
        _current.append(done)
        try:
            if show and was:
                bounds = _show(app, was)
                if at_point and (before is None or not floors.same_frame(before, bounds)):
                    raise ComputerUseError(_ERR_MOVED.format(app=app.name))
                served_call.check()
            yield
        finally:
            _current.clear()
            if was:
                done.note = _put_back(app, was, shown=done.asked, behind=behind)


def show_now(app: AppRef) -> None:
    """Show *app*'s window inside :func:`as_it_was`, which puts it back at its end.

    For what turns out to need it: a page keeps its basic tree until it was drawn once.
    """
    if was := _states(app):
        _show(app, was)


@contextmanager
def _target(app: AppRef) -> "Iterator[tuple[Any, Any]]":
    """The app's element and the one of its window, or ``None`` for one not handed out."""
    with macos_ffi.ax_application(app.pid) as app_elem:
        with closing(other_space_macos.handed_windows(app_elem)) as windows:
            yield app_elem, next(
                (w for w in windows if macos_ffi.ax_window_id(w) == app.window_id), None
            )


def _states(app: AppRef) -> "tuple[str, ...]":
    """What keeps *app*'s window off the screen now, the app's own state first."""
    with macos_ffi.ax_read_scope(), _target(app) as (app_elem, window):
        states = ((OFF_HIDDEN, app_elem, _AX_HIDDEN), (OFF_MINIMIZED, window, _AX_MINIMIZED))
        return tuple(
            state
            for state, element, name in states
            if element is not None and macos_ffi.ax_bool_opt(element, name) is True
        )


def _write(app: AppRef, state: str, value: bool) -> None:
    """Write one state, unless the app has it already: see the module's third fact."""
    with _target(app) as (app_elem, window):
        element, name = (app_elem, _AX_HIDDEN) if state == OFF_HIDDEN else (window, _AX_MINIMIZED)
        if element is None or macos_ffi.ax_bool_opt(element, name) is not (not value):
            return
        err = macos_ffi.ax_set_bool(element, name, value)
        logger.debug("%s of pid %s set to %s answered %s", name, app.pid, value, err)


def _show(app: AppRef, was: "tuple[str, ...]") -> "tuple[float, float, float, float]":
    served_call.check()
    _current[0].asked = True
    for state in was:
        _write(app, state, False)
    ends, last = time.monotonic() + SHOW_WAIT_SECS, None
    while time.monotonic() < ends:
        time.sleep(_POLL_SECS)
        bounds = None if _states(app) else apps_macos.window_bounds(app.window_id, app.pid)
        if bounds is not None and bounds == last:
            time.sleep(_DRAW_SECS)
            if apps_macos.window_bounds(app.window_id, app.pid) == bounds:
                return bounds
        last = bounds
    raise ComputerUseError(_ERR_NOT_SHOWN.format(app=app.name))


def _put_back(app: AppRef, was: "tuple[str, ...]", *, shown: bool, behind: bool) -> str:
    """Give the window the states it had. What to add to the result, or ``""``. Never raises."""
    state = app.off_screen
    try:
        time.sleep(_WORK_SECS)
        with _target(app) as (_app_elem, window):
            if window is None:
                return ""  # the action closed it
        lost = [name for name in was if name not in _states(app)]
        if not lost:
            return ""
        if behind and apps_macos.is_frontmost(app.pid) is not False:
            return _LEFT.format(state=state, why=_WHY_IN_FRONT)
        for name in reversed(lost):
            _write(app, name, True)
        ends = time.monotonic() + SHOW_WAIT_SECS
        while time.monotonic() < ends:
            if set(was) <= set(_states(app)):
                return (_PUT_BACK if shown else _PUT_BACK_ITS_OWN).format(state=state)
            time.sleep(_POLL_SECS)
    except Exception:
        logger.warning("a window that was shown could not be put back", exc_info=True)
    return _LEFT.format(state=state, why=_WHY_REFUSED)


__all__ = [
    "SHOW_WAIT_SECS",
    "Shown",
    "as_it_was",
    "await_put_back",
    "frame",
    "is_hidden",
    "parked",
    "show_now",
    "without_window",
]
