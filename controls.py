"""Pinch-driven on-screen controls. Pure logic: no camera, drawing, or MIDI.

All coordinates are normalized to the (mirrored) frame: x, y in 0..1, origin top-left.
"""

from dataclasses import dataclass, replace
from typing import Mapping, Sequence

from gestures import INDEX_TIP, THUMB_TIP, Point, pinch_ratio

# Hysteresis: a pinch starts below GRAB_BELOW and only ends above RELEASE_ABOVE,
# so values hovering near one threshold don't flicker between states.
GRAB_BELOW = 0.25
RELEASE_ABOVE = 0.40

# Exponential smoothing of the cursor: weight given to the newest position (1 = no smoothing).
CURSOR_SMOOTHING = 0.5


@dataclass(frozen=True)
class Pointer:
    """One hand's cursor: the midpoint between thumb tip and index tip."""

    label: str
    x: float
    y: float
    pinched: bool
    pressed: bool  # True only on the frame the pinch began


@dataclass(frozen=True)
class Rect:
    left: float
    top: float
    right: float
    bottom: float

    @property
    def height(self) -> float:
        return self.bottom - self.top

    def contains(self, x: float, y: float) -> bool:
        return self.left <= x <= self.right and self.top <= y <= self.bottom


@dataclass(frozen=True)
class FaderState:
    value: float  # 0 (bottom) .. 1 (top)
    owner: str | None = None  # label of the hand currently holding the fader
    grab_y: float = 0.0
    grab_value: float = 0.0


def is_pinched(was_pinched: bool, ratio: float) -> bool:
    return ratio <= RELEASE_ABOVE if was_pinched else ratio < GRAB_BELOW


def update_pointers(
    previous: Mapping[str, Pointer],
    hands: Sequence[tuple[str, Sequence[Point]]],
) -> dict[str, Pointer]:
    """Build this frame's pointers from (label, landmarks) pairs, using last frame's for continuity.

    If MediaPipe reports two hands with the same label, only the first is used.
    """
    pointers: dict[str, Pointer] = {}
    for label, landmarks in hands:
        if label in pointers:
            continue
        thumb, index = landmarks[THUMB_TIP], landmarks[INDEX_TIP]
        raw_x, raw_y = (thumb[0] + index[0]) / 2, (thumb[1] + index[1]) / 2
        prev = previous.get(label)
        if prev is None:
            x, y, was_pinched = raw_x, raw_y, False
        else:
            x = prev.x + CURSOR_SMOOTHING * (raw_x - prev.x)
            y = prev.y + CURSOR_SMOOTHING * (raw_y - prev.y)
            was_pinched = prev.pinched
        pinched = is_pinched(was_pinched, pinch_ratio(landmarks))
        pointers[label] = Pointer(label, x, y, pinched, pressed=pinched and not was_pinched)
    return pointers


@dataclass(frozen=True)
class ButtonState:
    held_by: str | None = None  # label of the hand holding the button down


def update_button(state: ButtonState, rect: Rect, pointers: Mapping[str, Pointer]) -> ButtonState:
    """Down when a pinch *begins* inside the button; up when that pinch ends or the hand is lost.

    Dragging an existing pinch onto the button does nothing. Like a physical button, it stays
    down for as long as you hold the pinch, so DJ software sees a real press and release.
    """
    if state.held_by is not None:
        holder = pointers.get(state.held_by)
        return state if holder is not None and holder.pinched else ButtonState()
    for label in sorted(pointers):
        p = pointers[label]
        if p.pressed and rect.contains(p.x, p.y):
            return ButtonState(held_by=label)
    return state


def is_hovered(rect: Rect, pointers: Mapping[str, Pointer]) -> bool:
    return any(rect.contains(p.x, p.y) for p in pointers.values())


def update_fader(state: FaderState, rect: Rect, pointers: Mapping[str, Pointer]) -> FaderState:
    """Grab with a pinch that starts on the fader; movement is relative to the grab point."""
    if state.owner is not None:
        holder = pointers.get(state.owner)
        if holder is None or not holder.pinched:
            return replace(state, owner=None)
        delta = (state.grab_y - holder.y) / rect.height  # moving up raises the value
        return replace(state, value=min(1.0, max(0.0, state.grab_value + delta)))

    for label in sorted(pointers):
        p = pointers[label]
        if p.pressed and rect.contains(p.x, p.y):
            return FaderState(value=state.value, owner=label, grab_y=p.y, grab_value=state.value)
    return state


def nudge_fader(state: FaderState, amount: float) -> FaderState:
    return replace(state, value=min(1.0, max(0.0, state.value + amount)))
