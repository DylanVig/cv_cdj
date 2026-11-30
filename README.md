# cv_cdj

Control music playback with hand gestures via webcam. Phase 1: hand tracking with a debug overlay.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
mkdir -p models
curl -fsSL -o models/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

## Run

```bash
.venv/bin/python main.py            # default camera
.venv/bin/python main.py --camera 1 # another camera (e.g. iPhone Continuity Camera)
```

Press `q` in the video window to quit. On first run macOS asks for camera permission for
your terminal / VS Code; if it was denied, enable it in
System Settings > Privacy & Security > Camera and restart the app.

Overlay values per hand:
- `pinch`: thumb-to-index distance divided by hand size (~0 pinched, ~1+ spread)
- `height`: wrist height in the frame (0 bottom, 1 top)

## Test

```bash
.venv/bin/python -m pytest
```
