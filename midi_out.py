"""Sends control messages to DJ software (Serato, Mixxx, ...) over a virtual MIDI port."""

from typing import Protocol

import mido

DEFAULT_PORT_NAME = "cv_cdj"
MIDI_CHANNEL = 0  # shown as channel 1 in most DJ software
PLAY_PAUSE_NOTE = 60
VOLUME_CC = 7
MIDI_MAX = 127


class OutputPort(Protocol):
    def send(self, message: mido.Message) -> None: ...
    def close(self) -> None: ...


def _discard(_message: mido.Message) -> None:
    """Drop feedback from the DJ software (e.g. LED updates); we don't use it yet."""


class VirtualDevice:
    """A two-way virtual MIDI device: an output we send on, plus a same-named input.

    DJ software such as Serato treats real controllers as bidirectional (it sends LED
    feedback back to them); exposing both directions makes ours look like one.
    """

    def __init__(self, name: str):
        self._output = mido.open_output(name, virtual=True)
        try:
            self._feedback = mido.open_input(name, virtual=True, callback=_discard)
        except Exception:
            self._output.close()
            raise

    def send(self, message: mido.Message) -> None:
        self._output.send(message)

    def close(self) -> None:
        self._feedback.close()
        self._output.close()


def open_virtual_port(name: str = DEFAULT_PORT_NAME) -> OutputPort:
    try:
        return VirtualDevice(name)
    except (OSError, NotImplementedError) as error:
        raise RuntimeError(f"Could not create virtual MIDI port '{name}': {error}") from error


class MidiController:
    """Maps control actions to MIDI messages. Unchanged fader values are not re-sent."""

    def __init__(self, port: OutputPort):
        self._port = port
        self._last_volume: int | None = None

    def set_play_button(self, down: bool) -> None:
        """Press (note-on) or release (note-off) the play/pause button.

        Send these separately, with a real gap between them, like a physical button:
        some DJ software ignores a press that is released in the same instant.
        """
        if down:
            self._port.send(mido.Message("note_on", channel=MIDI_CHANNEL, note=PLAY_PAUSE_NOTE, velocity=MIDI_MAX))
        else:
            self._port.send(mido.Message("note_off", channel=MIDI_CHANNEL, note=PLAY_PAUSE_NOTE, velocity=0))

    def set_volume(self, value: float) -> None:
        """value: 0..1 fader position."""
        midi_value = round(min(1.0, max(0.0, value)) * MIDI_MAX)
        if midi_value == self._last_volume:
            return
        self._port.send(mido.Message("control_change", channel=MIDI_CHANNEL, control=VOLUME_CC, value=midi_value))
        self._last_volume = midi_value

    def close(self) -> None:
        self._port.close()

    def __enter__(self) -> "MidiController":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()
