"""Runs the real MediaPipe model on synthetic frames. No camera needed."""

from pathlib import Path

import numpy as np
import pytest

from tracking import HandTracker


def test_blank_frame_yields_no_hands():
    with HandTracker() as tracker:
        assert tracker.detect(np.zeros((240, 320, 3), dtype=np.uint8)) == ()


def test_consecutive_frames_get_increasing_timestamps():
    # VIDEO mode raises if timestamps repeat; back-to-back calls must still work.
    with HandTracker() as tracker:
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        for _ in range(5):
            tracker.detect(frame)


def test_missing_model_gives_clear_error(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="Hand model not found"):
        HandTracker(model_path=tmp_path / "missing.task")
