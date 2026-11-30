"""Gesture DJ controller: tracks your hands and sends MIDI to DJ software (e.g. Serato).

Pinch the on-screen button to toggle play/pause; pinch and drag the fader to set volume.
Press q to quit.
"""

import argparse
import sys
import time

import cv2

from controls import (
    ButtonState,
    FaderState,
    Rect,
    is_hovered,
    nudge_fader,
    update_button,
    update_fader,
    update_pointers,
)
from midi_out import DEFAULT_PORT_NAME, MidiController, open_virtual_port
from tracking import HandTracker
from ui import draw_fader, draw_hand, draw_play_button, draw_pointer, draw_status, FLASH_FRAMES

WINDOW_NAME = "cv_cdj (q to quit)"
FPS_SMOOTHING = 0.9  # exponential moving average weight for the FPS readout

# Control layout in normalized coordinates, kept in the lower part of the frame to save your arms.
PLAY_BUTTON = Rect(left=0.05, top=0.55, right=0.22, bottom=0.75)
VOLUME_FADER = Rect(left=0.84, top=0.35, right=0.91, bottom=0.85)
INITIAL_VOLUME = 0.8

QUIT_KEY = ord("q")
PLAY_KEY = ord(" ")
VOLUME_DOWN_KEY = ord("-")
VOLUME_UP_KEY = ord("=")
KEY_VOLUME_STEP = 0.05
KEY_PRESS_SECONDS = 0.1  # how long a keyboard press holds the play button down


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    parser.add_argument("--port", default=DEFAULT_PORT_NAME, help=f"virtual MIDI port name (default {DEFAULT_PORT_NAME})")
    return parser.parse_args()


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


def run(camera_index: int, port_name: str) -> None:
    try:
        midi = MidiController(open_virtual_port(port_name))
    except RuntimeError as error:
        sys.exit(str(error))

    capture = open_camera(camera_index)
    # Resizable window that keeps the camera's aspect ratio instead of stretching the image.
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    pointers: dict = {}
    fader = FaderState(value=INITIAL_VOLUME)
    play_button = ButtonState()
    key_release_at: float | None = None  # when a keyboard-triggered press should be released
    flash_frames_left = 0
    fps = 0.0
    last_time = time.perf_counter()
    try:
        with midi, HandTracker() as tracker:
            while True:
                ok, frame = capture.read()
                if not ok:
                    print("Camera stopped returning frames; exiting.", file=sys.stderr)
                    break
                frame = cv2.flip(frame, 1)  # mirror view; also required for correct handedness
                hands = tracker.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

                pointers = update_pointers(pointers, [(h.label, h.landmarks) for h in hands])
                new_play_button = update_button(play_button, PLAY_BUTTON, pointers)
                fader = update_fader(fader, VOLUME_FADER, pointers)

                key = cv2.waitKey(1) & 0xFF
                if key == QUIT_KEY:
                    break
                if key == VOLUME_DOWN_KEY:
                    fader = nudge_fader(fader, -KEY_VOLUME_STEP)
                elif key == VOLUME_UP_KEY:
                    fader = nudge_fader(fader, KEY_VOLUME_STEP)

                # Play button: pinch holds it down until released; space taps it for KEY_PRESS_SECONDS.
                now_press = time.perf_counter()
                if new_play_button.held_by and not play_button.held_by:
                    midi.set_play_button(True)
                    flash_frames_left = FLASH_FRAMES
                elif play_button.held_by and not new_play_button.held_by:
                    midi.set_play_button(False)
                play_button = new_play_button
                if key == PLAY_KEY and key_release_at is None and not play_button.held_by:
                    midi.set_play_button(True)
                    key_release_at = now_press + KEY_PRESS_SECONDS
                    flash_frames_left = FLASH_FRAMES
                elif key_release_at is not None and now_press >= key_release_at:
                    midi.set_play_button(False)
                    key_release_at = None
                if fader.owner is not None or key in (VOLUME_DOWN_KEY, VOLUME_UP_KEY):
                    midi.set_volume(fader.value)  # only sent when the user moves it, so Serato never jumps at startup

                now = time.perf_counter()
                instant_fps = 1.0 / max(now - last_time, 1e-6)
                fps = instant_fps if fps == 0.0 else FPS_SMOOTHING * fps + (1 - FPS_SMOOTHING) * instant_fps
                last_time = now

                for hand in hands:
                    draw_hand(frame, hand)
                draw_play_button(frame, PLAY_BUTTON, is_hovered(PLAY_BUTTON, pointers), flash_frames_left > 0)
                draw_fader(frame, VOLUME_FADER, fader, is_hovered(VOLUME_FADER, pointers), "VOL")
                for pointer in pointers.values():
                    draw_pointer(frame, pointer)
                draw_status(frame, hands, fps, port_name)
                flash_frames_left = max(0, flash_frames_left - 1)
                cv2.imshow(WINDOW_NAME, frame)
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    args = parse_args()
    run(args.camera, args.port)
