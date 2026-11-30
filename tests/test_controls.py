import pytest

from controls import (
    ButtonState,
    FaderState,
    Pointer,
    Rect,
    is_pinched,
    nudge_fader,
    update_button,
    update_fader,
    update_pointers,
)
from gestures import INDEX_TIP, MIDDLE_MCP, NUM_LANDMARKS, THUMB_TIP, WRIST

BUTTON = Rect(0.1, 0.5, 0.3, 0.7)
FADER = Rect(0.8, 0.3, 0.9, 0.8)  # height 0.5


def hand_with_pinch(ratio: float, at: tuple[float, float] = (0.5, 0.5)) -> list[tuple[float, float]]:
    """Landmarks with hand size 0.2 and thumb/index spread so pinch_ratio == ratio, centered on `at`."""
    x, y = at
    half_gap = ratio * 0.2 / 2
    points = [(x, y)] * NUM_LANDMARKS
    overrides = {WRIST: (x, y + 0.3), MIDDLE_MCP: (x, y + 0.1), THUMB_TIP: (x - half_gap, y), INDEX_TIP: (x + half_gap, y)}
    return [overrides.get(i, p) for i, p in enumerate(points)]


def pointer(label="Right", x=0.5, y=0.5, pinched=False, pressed=False) -> Pointer:
    return Pointer(label, x, y, pinched, pressed)


# --- pinch hysteresis -------------------------------------------------------

@pytest.mark.parametrize(
    ("was_pinched", "ratio", "expected"),
    [
        (False, 0.20, True),   # below grab threshold starts a pinch
        (False, 0.30, False),  # in the dead zone: stays open
        (True, 0.30, True),    # in the dead zone: stays pinched
        (True, 0.45, False),   # above release threshold ends it
    ],
)
def test_is_pinched_uses_hysteresis(was_pinched, ratio, expected):
    assert is_pinched(was_pinched, ratio) is expected


def test_pressed_is_true_only_on_first_pinched_frame():
    first = update_pointers({}, [("Right", hand_with_pinch(0.1))])
    second = update_pointers(first, [("Right", hand_with_pinch(0.1))])
    assert first["Right"].pressed and second["Right"].pinched
    assert not second["Right"].pressed


def test_cursor_is_thumb_index_midpoint_and_smoothed():
    first = update_pointers({}, [("Right", hand_with_pinch(0.5, at=(0.2, 0.2)))])
    assert (first["Right"].x, first["Right"].y) == pytest.approx((0.2, 0.2))
    second = update_pointers(first, [("Right", hand_with_pinch(0.5, at=(0.4, 0.2)))])
    assert first["Right"].x < second["Right"].x < 0.4  # moves toward the new point, not all the way


def test_duplicate_labels_keep_first_hand():
    pointers = update_pointers({}, [("Right", hand_with_pinch(0.5, at=(0.2, 0.2))), ("Right", hand_with_pinch(0.5, at=(0.8, 0.8)))])
    assert list(pointers) == ["Right"] and pointers["Right"].x == pytest.approx(0.2)


# --- button -----------------------------------------------------------------

def test_button_goes_down_when_pinch_begins_inside():
    state = update_button(ButtonState(), BUTTON, {"Right": pointer(x=0.2, y=0.6, pinched=True, pressed=True)})
    assert state.held_by == "Right"


def test_button_ignores_pinch_dragged_onto_it():
    state = update_button(ButtonState(), BUTTON, {"Right": pointer(x=0.2, y=0.6, pinched=True, pressed=False)})
    assert state.held_by is None


def test_button_ignores_press_outside():
    state = update_button(ButtonState(), BUTTON, {"Right": pointer(x=0.6, y=0.6, pinched=True, pressed=True)})
    assert state.held_by is None


def test_button_stays_down_while_pinch_held_even_if_hand_drifts_off():
    held = ButtonState(held_by="Right")
    assert update_button(held, BUTTON, {"Right": pointer(x=0.9, y=0.9, pinched=True)}).held_by == "Right"


@pytest.mark.parametrize("pointers", [{}, {"Right": pointer(x=0.2, y=0.6, pinched=False)}], ids=["hand lost", "pinch released"])
def test_button_releases_when_pinch_ends(pointers):
    assert update_button(ButtonState(held_by="Right"), BUTTON, pointers).held_by is None


# --- fader ------------------------------------------------------------------

def test_fader_grabs_on_press_inside_without_changing_value():
    state = update_fader(FaderState(0.5), FADER, {"Right": pointer(x=0.85, y=0.6, pinched=True, pressed=True)})
    assert state.owner == "Right" and state.value == 0.5


def test_fader_moves_relative_to_grab_point():
    grabbed = FaderState(0.5, owner="Right", grab_y=0.6, grab_value=0.5)
    moved = update_fader(grabbed, FADER, {"Right": pointer(x=0.5, y=0.5, pinched=True)})  # up 0.1 = 20% of height
    assert moved.value == pytest.approx(0.7)


def test_fader_clamps_to_range():
    near_top = FaderState(0.9, owner="Right", grab_y=0.6, grab_value=0.9)
    assert update_fader(near_top, FADER, {"Right": pointer(y=0.0, pinched=True)}).value == 1.0  # +120% of height
    middle = FaderState(0.5, owner="Right", grab_y=0.6, grab_value=0.5)
    assert update_fader(middle, FADER, {"Right": pointer(y=1.0, pinched=True)}).value == 0.0  # -80% of height


@pytest.mark.parametrize("pointers", [{}, {"Right": pointer(pinched=False)}], ids=["hand lost", "pinch released"])
def test_fader_releases_and_keeps_value(pointers):
    released = update_fader(FaderState(0.7, owner="Right", grab_y=0.6, grab_value=0.5), FADER, pointers)
    assert released.owner is None and released.value == 0.7


def test_fader_ignores_other_hand_while_held():
    held = FaderState(0.5, owner="Right", grab_y=0.6, grab_value=0.5)
    pointers = {"Right": pointer(y=0.6, pinched=True), "Left": pointer("Left", x=0.85, y=0.4, pinched=True, pressed=True)}
    assert update_fader(held, FADER, pointers).owner == "Right"


def test_nudge_fader_clamps():
    assert nudge_fader(FaderState(0.98), 0.05).value == 1.0
    assert nudge_fader(FaderState(0.02), -0.05).value == 0.0
