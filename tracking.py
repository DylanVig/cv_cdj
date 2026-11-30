"""Thin wrapper around MediaPipe's HandLandmarker (Tasks API) for a live video stream."""

import time
from dataclasses import dataclass
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from gestures import Point

DEFAULT_MODEL_PATH = Path(__file__).parent / "models" / "hand_landmarker.task"
MAX_HANDS = 2


@dataclass(frozen=True)
class TrackedHand:
    label: str  # "Left" or "Right"
    score: float  # handedness confidence, 0..1
    landmarks: tuple[Point, ...]  # 21 normalized (x, y) points


class HandTracker:
    """Detects hands in successive RGB frames.

    Frames must be mirrored (selfie view) before being passed in: MediaPipe's
    handedness labels assume a mirrored image, so this keeps Left/Right correct.
    """

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH, max_hands: int = MAX_HANDS):
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Hand model not found at {model_path}. See README.md for the download command."
            )
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1

    def _next_timestamp_ms(self) -> int:
        # VIDEO mode requires strictly increasing timestamps.
        now_ms = time.monotonic_ns() // 1_000_000
        self._last_timestamp_ms = max(now_ms, self._last_timestamp_ms + 1)
        return self._last_timestamp_ms

    def detect(self, rgb_frame: np.ndarray) -> tuple[TrackedHand, ...]:
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_frame))
        result = self._landmarker.detect_for_video(image, self._next_timestamp_ms())
        return tuple(
            TrackedHand(
                label=handedness[0].category_name,
                score=handedness[0].score,
                landmarks=tuple((lm.x, lm.y) for lm in landmarks),
            )
            for handedness, landmarks in zip(result.handedness, result.hand_landmarks)
        )

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()
