"""Drawing for the camera window: hands, debug text, and on-screen controls."""

import cv2
import numpy as np
from mediapipe.tasks.python.vision import HandLandmarksConnections

from controls import FaderState, Pointer, Rect
from gestures import WRIST, pinch_ratio, wrist_height
from tracking import TrackedHand

# BGR colors
HAND_COLORS = {"Left": (255, 170, 0), "Right": (0, 200, 255)}
TEXT_COLOR = (255, 255, 255)
IDLE_COLOR = (200, 200, 200)
HOVER_COLOR = (0, 220, 255)
ACTIVE_COLOR = (80, 220, 80)
FONT = cv2.FONT_HERSHEY_DUPLEX

# Text sizing is relative to frame width so it reads the same at 720p and 1080p.
TEXT_SCALE_PER_PIXEL = 0.7 / 1280
MIN_TEXT_SCALE = 0.5
PANEL_DARKEN = 0.6  # how much the box behind text/controls darkens the video (0 = none, 1 = black)
PANEL_PADDING = 6
LINE_GAP = 4
MARGIN = 10
FLASH_FRAMES = 6  # how long the button stays lit after a press


def text_style(frame: np.ndarray) -> tuple[float, int]:
    """Font scale and stroke thickness for this frame size."""
    scale = max(MIN_TEXT_SCALE, frame.shape[1] * TEXT_SCALE_PER_PIXEL)
    return scale, max(1, round(scale * 1.5))


def line_height(frame: np.ndarray) -> int:
    scale, thickness = text_style(frame)
    (_, text_h), baseline = cv2.getTextSize("Ag", FONT, scale, thickness)
    return text_h + baseline + 2 * PANEL_PADDING + LINE_GAP


def darken(frame: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> None:
    frame_h, frame_w = frame.shape[:2]
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, frame_w), min(y1, frame_h)
    if x1 > x0 and y1 > y0:
        region = frame[y0:y1, x0:x1]
        region[:] = (region * (1 - PANEL_DARKEN)).astype(np.uint8)


def put_text(frame: np.ndarray, text: str, origin: tuple[int, int]) -> None:
    """Draw white text on a translucent dark box. origin is the text's top-left corner."""
    scale, thickness = text_style(frame)
    (text_w, text_h), baseline = cv2.getTextSize(text, FONT, scale, thickness)
    left, top = origin
    darken(frame, left, top, left + text_w + 2 * PANEL_PADDING, top + text_h + baseline + 2 * PANEL_PADDING)
    baseline_point = (left + PANEL_PADDING, top + PANEL_PADDING + text_h)
    cv2.putText(frame, text, baseline_point, FONT, scale, TEXT_COLOR, thickness, cv2.LINE_AA)


def to_pixels(frame: np.ndarray, rect: Rect) -> tuple[int, int, int, int]:
    height, width = frame.shape[:2]
    return int(rect.left * width), int(rect.top * height), int(rect.right * width), int(rect.bottom * height)


def draw_hand(frame: np.ndarray, hand: TrackedHand) -> None:
    height, width = frame.shape[:2]
    pixels = [(int(x * width), int(y * height)) for x, y in hand.landmarks]
    color = HAND_COLORS.get(hand.label, TEXT_COLOR)
    for connection in HandLandmarksConnections.HAND_CONNECTIONS:
        cv2.line(frame, pixels[connection.start], pixels[connection.end], color, 2, cv2.LINE_AA)
    for point in pixels:
        cv2.circle(frame, point, 4, TEXT_COLOR, -1, cv2.LINE_AA)
    wrist_x, wrist_y = pixels[WRIST]
    put_text(frame, f"{hand.label} {hand.score:.2f}", (wrist_x - 40, wrist_y + 12))


def draw_status(frame: np.ndarray, hands: tuple[TrackedHand, ...], fps: float, port_name: str) -> None:
    step = line_height(frame)
    put_text(frame, f"FPS {fps:4.1f}   hands {len(hands)}   MIDI: {port_name}", (MARGIN, MARGIN))
    for row, hand in enumerate(sorted(hands, key=lambda h: h.label), start=1):
        put_text(
            frame,
            f"{hand.label:<5}  pinch {pinch_ratio(hand.landmarks):.2f}   "
            f"height {wrist_height(hand.landmarks):.2f}",
            (MARGIN, MARGIN + step * row),
        )
    put_text(frame, "keys: space play/pause  -/= volume  q quit", (MARGIN, frame.shape[0] - step))


def draw_pointer(frame: np.ndarray, pointer: Pointer) -> None:
    height, width = frame.shape[:2]
    center = (int(pointer.x * width), int(pointer.y * height))
    color = ACTIVE_COLOR if pointer.pinched else HOVER_COLOR
    cv2.circle(frame, center, 12, color, -1 if pointer.pinched else 3, cv2.LINE_AA)


def draw_play_button(frame: np.ndarray, rect: Rect, hovered: bool, flash: bool) -> None:
    x0, y0, x1, y1 = to_pixels(frame, rect)
    darken(frame, x0, y0, x1, y1)
    color = ACTIVE_COLOR if flash else HOVER_COLOR if hovered else IDLE_COLOR
    cv2.rectangle(frame, (x0, y0), (x1, y1), color, 3, cv2.LINE_AA)
    # Play triangle on the left half, pause bars on the right half.
    size = (y1 - y0) // 3
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    triangle = np.array([[cx - size - 10, cy - size], [cx - size - 10, cy + size], [cx - 10, cy]], np.int32)
    cv2.fillPoly(frame, [triangle], color, cv2.LINE_AA)
    bar_w = max(4, size // 3)
    for bar_x in (cx + 10, cx + 10 + 2 * bar_w):
        cv2.rectangle(frame, (bar_x, cy - size), (bar_x + bar_w, cy + size), color, -1)


def draw_fader(frame: np.ndarray, rect: Rect, state: FaderState, hovered: bool, label: str) -> None:
    x0, y0, x1, y1 = to_pixels(frame, rect)
    darken(frame, x0, y0, x1, y1)
    color = ACTIVE_COLOR if state.owner else HOVER_COLOR if hovered else IDLE_COLOR
    cx = (x0 + x1) // 2
    cv2.line(frame, (cx, y0 + 10), (cx, y1 - 10), IDLE_COLOR, 3, cv2.LINE_AA)
    handle_y = int(y1 - 10 - state.value * (y1 - y0 - 20))
    cv2.rectangle(frame, (x0 + 4, handle_y - 8), (x1 - 4, handle_y + 8), color, -1)
    cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2, cv2.LINE_AA)
    put_text(frame, f"{label} {round(state.value * 100)}%", (x0 - 40, y1 + 6))
