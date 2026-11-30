# cv_cdj

Control DJ software with hand gestures via webcam. Tracks your hands, turns pinch gestures on
on-screen controls into MIDI, and sends them to Serato DJ Pro (or any software with MIDI learn).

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

## Controls

The program creates a virtual MIDI device called `cv_cdj` that DJ software sees as a controller.

- **Play/pause button** (left): pinch on it to send a play/pause press.
- **Volume fader** (right): pinch on it to grab, move your hand up/down, open your fingers to release.
  Movement is relative to where you grabbed, so grabbing never makes the volume jump.
- Keyboard fallback (handy while mapping): `space` play/pause, `-` / `=` volume down/up.

## Connecting to Serato DJ Pro

1. Start `main.py` first, then open (or restart) Serato so it sees the `cv_cdj` device.
2. In Serato: **Setup > MIDI** and make sure `cv_cdj` is enabled.
3. Click **MIDI** (top bar) to enter MIDI Assign mode.
4. Click Deck 1's **Play/Pause** button in Serato, then press `space` (or pinch the on-screen button).
5. Click Deck 1's **channel volume fader** in Serato, then press `-` / `=` (or move the on-screen fader).
6. Click **MIDI** again to leave assign mode. Mappings can be saved as a preset in Setup > MIDI.

MIDI sent: channel 1, note 60 = play/pause, CC 7 = volume (0-127). The same mapping steps work in
other software with MIDI learn, such as Mixxx.

## Test

```bash
.venv/bin/python -m pytest
```
