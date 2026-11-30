"""Phase 1: open the webcam, track hands, and show a debug overlay. Press q to quit."""

import argparse
import sys
import time

import cv2
import numpy as np
from mediapipe.tasks.python.vision import HandLandmarksConnections

from gestures import WRIST, pinch_ratio, wrist_height
from tracking import HandTracker, TrackedHand

WINDOW_NAME = "cv_cdj - hand tracking (q to quit)"
QUIT_KEY = ord("q")
FPS_SMOOTHING = 0.9  # exponential moving average weight for the FPS readout

# BGR colors
HAND_COLORS = {"Left": (255, 170, 0), "Right": (0, 200, 255)}
TEXT_COLOR = (255, 255, 255)
FONT = cv2.FONT_HERSHEY_DUPLEX

# Text sizing is relative to frame width so it reads the same at 720p and 1080p.
TEXT_SCALE_PER_PIXEL = 0.7 / 1280
MIN_TEXT_SCALE = 0.5
PANEL_DARKEN = 0.6  # how much the box behind text darkens the video (0 = none, 1 = black)
PANEL_PADDING = 6
LINE_GAP = 4
MARGIN = 10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    return parser.parse_args()


def text_style(frame: np.ndarray) -> tuple[float, int]:
    """Font scale and stroke thickness for this frame size."""
    scale = max(MIN_TEXT_SCALE, frame.shape[1] * TEXT_SCALE_PER_PIXEL)
    return scale, max(1, round(scale * 1.5))


def line_height(frame: np.ndarray) -> int:
    scale, thickness = text_style(frame)
    (_, text_h), baseline = cv2.getTextSize("Ag", FONT, scale, thickness)
    return text_h + baseline + 2 * PANEL_PADDING + LINE_GAP


def put_text(frame: np.ndarray, text: str, origin: tuple[int, int]) -> None:
    """Draw white text on a translucent dark box. origin is the text's top-left corner."""
    scale, thickness = text_style(frame)
    (text_w, text_h), baseline = cv2.getTextSize(text, FONT, scale, thickness)
    frame_h, frame_w = frame.shape[:2]
    left, top = origin
    x0, y0 = max(left, 0), max(top, 0)
    x1 = min(left + text_w + 2 * PANEL_PADDING, frame_w)
    y1 = min(top + text_h + baseline + 2 * PANEL_PADDING, frame_h)
    if x1 > x0 and y1 > y0:
        panel = frame[y0:y1, x0:x1]
        panel[:] = (panel * (1 - PANEL_DARKEN)).astype(np.uint8)
    baseline_point = (left + PANEL_PADDING, top + PANEL_PADDING + text_h)
    cv2.putText(frame, text, baseline_point, FONT, scale, TEXT_COLOR, thickness, cv2.LINE_AA)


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


def draw_overlay(frame: np.ndarray, hands: tuple[TrackedHand, ...], fps: float) -> None:
    step = line_height(frame)
    put_text(frame, f"FPS {fps:4.1f}   hands {len(hands)}", (MARGIN, MARGIN))
    for row, hand in enumerate(sorted(hands, key=lambda h: h.label), start=1):
        put_text(
            frame,
            f"{hand.label:<5}  pinch {pinch_ratio(hand.landmarks):.2f}   "
            f"height {wrist_height(hand.landmarks):.2f}",
            (MARGIN, MARGIN + step * row),
        )


def open_camera(index: int) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(index)
    if not capture.isOpened():
        sys.exit(
            f"Could not open camera {index}.\n"
            "On first run macOS shows a permission prompt and this attempt fails: click Allow, "
            "then run again.\n"
            "Otherwise enable your terminal or VS Code in System Settings > Privacy & Security > "
            "Camera, then fully quit (Cmd+Q) and reopen that app."
        )
    return capture


def run(camera_index: int) -> None:
    capture = open_camera(camera_index)
    fps = 0.0
    last_time = time.perf_counter()
    try:
        with HandTracker() as tracker:
            while True:
                ok, frame = capture.read()
                if not ok:
                    print("Camera stopped returning frames; exiting.", file=sys.stderr)
                    break
                frame = cv2.flip(frame, 1)  # mirror view; also required for correct handedness
                hands = tracker.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

                now = time.perf_counter()
                instant_fps = 1.0 / max(now - last_time, 1e-6)
                fps = instant_fps if fps == 0.0 else FPS_SMOOTHING * fps + (1 - FPS_SMOOTHING) * instant_fps
                last_time = now

                for hand in hands:
                    draw_hand(frame, hand)
                draw_overlay(frame, hands, fps)
                cv2.imshow(WINDOW_NAME, frame)
                if cv2.waitKey(1) & 0xFF == QUIT_KEY:
                    break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run(parse_args().camera)
