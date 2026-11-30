import pytest

from gestures import (
    INDEX_TIP,
    MIDDLE_MCP,
    NUM_LANDMARKS,
    THUMB_TIP,
    WRIST,
    hand_size,
    pinch_ratio,
    wrist_height,
)


def make_hand(overrides: dict[int, tuple[float, float]]) -> list[tuple[float, float]]:
    points = [(0.5, 0.5)] * NUM_LANDMARKS
    return [overrides.get(i, p) for i, p in enumerate(points)]


def test_hand_size_is_wrist_to_middle_knuckle():
    hand = make_hand({WRIST: (0.5, 0.8), MIDDLE_MCP: (0.5, 0.6)})
    assert hand_size(hand) == pytest.approx(0.2)


def test_pinch_ratio_is_zero_when_thumb_and_index_touch():
    hand = make_hand({WRIST: (0.5, 0.8), MIDDLE_MCP: (0.5, 0.6), THUMB_TIP: (0.4, 0.5), INDEX_TIP: (0.4, 0.5)})
    assert pinch_ratio(hand) == pytest.approx(0.0)


def test_pinch_ratio_does_not_change_with_distance_from_camera():
    near = make_hand({WRIST: (0.5, 0.9), MIDDLE_MCP: (0.5, 0.5), THUMB_TIP: (0.3, 0.4), INDEX_TIP: (0.5, 0.4)})
    far = make_hand({WRIST: (0.5, 0.6), MIDDLE_MCP: (0.5, 0.5), THUMB_TIP: (0.45, 0.48), INDEX_TIP: (0.5, 0.48)})
    assert pinch_ratio(near) == pytest.approx(0.5)
    assert pinch_ratio(far) == pytest.approx(0.5)


def test_pinch_ratio_returns_zero_for_degenerate_hand():
    assert pinch_ratio(make_hand({})) == 0.0


@pytest.mark.parametrize(
    ("wrist_y", "expected"),
    [(1.0, 0.0), (0.0, 1.0), (0.25, 0.75), (1.3, 0.0), (-0.2, 1.0)],
)
def test_wrist_height_is_flipped_and_clamped(wrist_y, expected):
    assert wrist_height(make_hand({WRIST: (0.5, wrist_y)})) == pytest.approx(expected)


@pytest.mark.parametrize("func", [hand_size, pinch_ratio, wrist_height])
def test_rejects_wrong_landmark_count(func):
    with pytest.raises(ValueError):
        func([(0.0, 0.0)] * 5)
