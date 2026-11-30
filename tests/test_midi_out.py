import mido

from midi_out import PLAY_PAUSE_NOTE, VOLUME_CC, MidiController


class FakePort:
    def __init__(self):
        self.sent: list[mido.Message] = []
        self.closed = False

    def send(self, message: mido.Message) -> None:
        self.sent.append(message)

    def close(self) -> None:
        self.closed = True


def test_play_button_press_and_release_are_separate_messages():
    port = FakePort()
    controller = MidiController(port)
    controller.set_play_button(True)
    assert [(m.type, m.note, m.velocity) for m in port.sent] == [("note_on", PLAY_PAUSE_NOTE, 127)]
    controller.set_play_button(False)
    assert [(m.type, m.note) for m in port.sent[1:]] == [("note_off", PLAY_PAUSE_NOTE)]


def test_volume_scales_to_midi_range_and_clamps():
    port = FakePort()
    controller = MidiController(port)
    for value in (0.0, 0.5, 1.0, 1.7):
        controller.set_volume(value)
    assert [(m.control, m.value) for m in port.sent] == [(VOLUME_CC, 0), (VOLUME_CC, 64), (VOLUME_CC, 127)]


def test_unchanged_volume_is_not_resent():
    port = FakePort()
    controller = MidiController(port)
    controller.set_volume(0.5)
    controller.set_volume(0.501)  # rounds to the same MIDI value
    assert len(port.sent) == 1


def test_context_manager_closes_port():
    port = FakePort()
    with MidiController(port):
        pass
    assert port.closed
