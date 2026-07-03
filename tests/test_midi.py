import unittest
from unittest.mock import MagicMock, patch
from vaver.midi.constants import (
    FM1_NOTE_NAMES,
    FM1_PAD_NOTES,
    FM1_CC,
    FM1_TRANSPORT_NOTES,
    FM1_PITCH_BEND,
    FM1_CHANNEL_DEFAULT,
)
from mido import Message
from vaver.midi.port import MidiPort


class TestFM1Constants(unittest.TestCase):
    def test_note_names_have_valid_range(self):
        for name, note in FM1_NOTE_NAMES.items():
            self.assertGreaterEqual(note, 0)
            self.assertLessEqual(note, 127)

    def test_pad_notes_have_valid_range(self):
        for name, note in FM1_PAD_NOTES.items():
            self.assertGreaterEqual(note, 0)
            self.assertLessEqual(note, 127)

    def test_cc_values_have_valid_range(self):
        for name, cc in FM1_CC.items():
            self.assertGreaterEqual(cc, 0)
            self.assertLessEqual(cc, 127)

    def test_pitch_bend_range(self):
        self.assertEqual(FM1_PITCH_BEND["MIN"], -8192)
        self.assertEqual(FM1_PITCH_BEND["CENTER"], 0)
        self.assertEqual(FM1_PITCH_BEND["MAX"], 8191)

    def test_default_channel(self):
        self.assertEqual(FM1_CHANNEL_DEFAULT, 1)


class TestMidiPortInit(unittest.TestCase):
    def test_default_channel(self):
        port = MidiPort()
        self.assertEqual(port.channel, 0)

    def test_custom_channel(self):
        port = MidiPort(channel=10)
        self.assertEqual(port.channel, 9)

    def test_send_without_open_raises(self):
        port = MidiPort()
        msg = Message("note_on", note=60, velocity=100)
        with self.assertRaises(RuntimeError):
            port.send(msg)

    @patch("vaver.midi.port.mido.get_output_names", return_value=["Test MIDI Out"])
    @patch("vaver.midi.port.mido.open_output")
    def test_open_output_auto(self, mock_open, mock_get):
        port = MidiPort()
        result = port.open_output()
        self.assertIs(result, port)
        self.assertIsNotNone(port._output)
        mock_open.assert_called_once_with("Test MIDI Out")

    @patch("vaver.midi.port.mido.get_output_names", return_value=[])
    def test_open_output_no_devices(self, mock_get):
        port = MidiPort()
        with self.assertRaises(RuntimeError):
            port.open_output()

    def test_find_fm1_ports_matches_fm1(self):
        with patch("vaver.midi.port.mido.get_output_names", return_value=["FM-1 Midi 4", "Other"]), \
             patch("vaver.midi.port.mido.get_input_names", return_value=["FM-1 Midi 3", "Other"]):
            result = MidiPort.find_fm1_ports()
        self.assertEqual(result["outputs"], ["FM-1 Midi 4"])
        self.assertEqual(result["inputs"], ["FM-1 Midi 3"])


if __name__ == "__main__":
    unittest.main()
