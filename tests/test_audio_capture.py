import unittest
from unittest.mock import MagicMock, patch
import numpy as np
from vaver.audio.capture import AudioCapture


class TestAudioCapture(unittest.TestCase):
    def test_defaults(self):
        cap = AudioCapture()
        self.assertEqual(cap.sample_rate, 44100)
        self.assertEqual(cap.channels, 2)
        self.assertFalse(cap.is_recording)
        self.assertIsNone(cap.output_path)

    def test_custom_values(self):
        cap = AudioCapture(sample_rate=48000, channels=1, device_index=3)
        self.assertEqual(cap.sample_rate, 48000)
        self.assertEqual(cap.channels, 1)
        self.assertEqual(cap.device_index, 3)

    def test_elapsed_when_idle(self):
        cap = AudioCapture()
        self.assertEqual(cap.elapsed, 0.0)

    def test_save_without_frames_raises(self):
        cap = AudioCapture()
        with self.assertRaises(RuntimeError):
            cap.save(path="test.wav")

    @patch("vaver.audio.capture.sd.InputStream")
    @patch("vaver.audio.capture.time.sleep", return_value=None)
    def test_record_duration_mocked(self, mock_sleep, mock_stream_cls):
        mock_stream = MagicMock()
        mock_stream_cls.return_value = mock_stream
        fake_frames = np.zeros((44100, 1), dtype="int16")

        cap = AudioCapture(sample_rate=44100, channels=1)
        with patch.object(cap, "get_frames", return_value=fake_frames):
            frames = cap.record_duration(1.0)

        self.assertEqual(frames.shape[0], 44100)
        mock_stream.start.assert_called_once()
        mock_stream.stop.assert_called_once()
        mock_stream.close.assert_called_once()

    def test_elapsed_after_stop(self):
        cap = AudioCapture(sample_rate=44100, channels=1)
        cap._recording = True
        cap._start_time = 0.0
        cap._elapsed = 2.5
        cap._recording = False
        self.assertEqual(cap.elapsed, 2.5)


if __name__ == "__main__":
    unittest.main()
