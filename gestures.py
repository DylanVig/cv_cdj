"""Pure geometry on hand landmarks. No camera or MediaPipe imports, so it is easy to test.

Landmarks are 21 (x, y) points in normalized image coordinates (0..1, origin top-left),
indexed per MediaPipe's hand model:
https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker#models
"""

import math
from typing import Sequence

Point = tuple[float, float]

WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_MCP = 9
NUM_LANDMARKS = 21

# Below this hand size the ratio math becomes unstable (hand is a few pixels wide).
MIN_HAND_SIZE = 1e-6


def _validate(landmarks: Sequence[Point]) -> None:
    if len(landmarks) != NUM_LANDMARKS:
        raise ValueError(f"expected {NUM_LANDMARKS} landmarks, got {len(landmarks)}")


def distance(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def hand_size(landmarks: Sequence[Point]) -> float:
    """Wrist to middle-finger knuckle: a stable reference length that doesn't change with finger pose."""
    _validate(landmarks)
    return distance(landmarks[WRIST], landmarks[MIDDLE_MCP])


def pinch_ratio(landmarks: Sequence[Point]) -> float:
    """Thumb-tip to index-tip distance divided by hand size.

    Dividing by hand size makes the value roughly independent of how far the hand is
    from the camera. ~0 means pinched; ~1+ means fingers spread apart.
    """
    size = hand_size(landmarks)
    if size < MIN_HAND_SIZE:
        return 0.0
    return distance(landmarks[THUMB_TIP], landmarks[INDEX_TIP]) / size


def wrist_height(landmarks: Sequence[Point]) -> float:
    """Wrist height in the frame: 0.0 at the bottom edge, 1.0 at the top, clamped."""
    _validate(landmarks)
    return min(1.0, max(0.0, 1.0 - landmarks[WRIST][1]))
