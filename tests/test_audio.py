import unittest
from unittest.mock import MagicMock, patch
from vaver.audio.device import list_input_devices, list_output_devices, find_fm1_audio


class TestAudioDevice(unittest.TestCase):
    @patch("vaver.audio.device.sd.query_devices")
    @patch("vaver.audio.device.sd.default")
    def test_list_input_devices(self, mock_default, mock_query):
        mock_query.return_value = [
            {"name": "Mic", "hostapi": 0, "max_input_channels": 2, "max_output_channels": 0, "default_samplerate": 44100.0},
            {"name": "Speakers", "hostapi": 0, "max_input_channels": 0, "max_output_channels": 2, "default_samplerate": 44100.0},
        ]
        mock_default.device = [0, 1]
        result = list_input_devices()
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].name, "Mic")
        self.assertTrue(result[0].is_default_input)

    @patch("vaver.audio.device.sd.query_devices")
    @patch("vaver.audio.device.sd.default")
    def test_find_fm1_audio(self, mock_default, mock_query):
        mock_query.return_value = [
            {"name": "M-VAVE FM1 Input", "hostapi": 0, "max_input_channels": 2, "max_output_channels": 0, "default_samplerate": 44100.0},
            {"name": "M-VAVE FM1 Output", "hostapi": 0, "max_input_channels": 0, "max_output_channels": 2, "default_samplerate": 44100.0},
        ]
        mock_default.device = [0, 1]
        inp, out = find_fm1_audio()
        self.assertIsNotNone(inp)
        self.assertIsNotNone(out)
        self.assertIn("M-VAVE", inp.name)
        self.assertIn("M-VAVE", out.name)

    @patch("vaver.audio.device.sd.query_devices")
    @patch("vaver.audio.device.sd.default")
    def test_find_fm1_audio_fm1_dash(self, mock_default, mock_query):
        mock_query.return_value = [
            {"name": "Mic (FM-1 Audio)", "hostapi": 0, "max_input_channels": 2, "max_output_channels": 0, "default_samplerate": 44100.0},
            {"name": "Speaker (FM-1 Audio)", "hostapi": 0, "max_input_channels": 0, "max_output_channels": 2, "default_samplerate": 44100.0},
        ]
        mock_default.device = [0, 1]
        inp, out = find_fm1_audio()
        self.assertIsNotNone(inp)
        self.assertIsNotNone(out)


if __name__ == "__main__":
    unittest.main()
