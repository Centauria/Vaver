import unittest
import os
import tempfile
from vaver.test.results import ResultStore, JsonResultStore
from vaver.test.analyzer import spectral_diff


class TestResultStore(unittest.TestCase):
    def test_csv_write_and_read(self):
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w", newline="", encoding="utf-8") as tmp:
            path = tmp.name
        try:
            with ResultStore(path, ["a", "b", "c"]) as store:
                store.write({"a": "1", "b": "2", "c": "3"})
                store.write({"a": "4", "b": "5", "c": "6"})
            with open(path, newline="", encoding="utf-8") as f:
                lines = f.readlines()
            self.assertEqual(len(lines), 3)
            self.assertIn("1,2,3", lines[1])
            self.assertIn("4,5,6", lines[2])
        finally:
            os.unlink(path)

    def test_json_write_and_read(self):
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w", encoding="utf-8") as tmp:
            path = tmp.name
        try:
            with JsonResultStore(path) as store:
                store.write({"key": "value1"})
                store.write({"key": "value2"})
            import json
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            self.assertEqual(len(data), 2)
            self.assertEqual(data[0]["key"], "value1")
        finally:
            os.unlink(path)


class TestSpectralDiff(unittest.TestCase):
    def test_identical_signals(self):
        sr = 44100
        t = __import__("numpy").linspace(0, 0.1, int(sr * 0.1))
        sig = __import__("numpy").sin(2 * 3.14159 * 440 * t).astype("float32")
        result = spectral_diff(sig, sig, sr)
        self.assertFalse(result["changed"])
        self.assertLess(result["cosine"], 0.1)

    def test_different_signals(self):
        sr = 44100
        n = int(sr * 0.1)
        t = __import__("numpy").linspace(0, 0.1, n)
        sig_a = (__import__("numpy").sin(2 * 3.14159 * 440 * t) * 0.5).astype("float32")
        sig_b = (__import__("numpy").sin(2 * 3.14159 * 3000 * t) * 0.5).astype("float32")
        result = spectral_diff(sig_a, sig_b, sr)
        self.assertTrue(result["changed"],
                        f"Expected changed=True, got cosine={result['cosine']}, rms_ratio={result['rms_ratio']}")

    def test_too_short(self):
        sig = __import__("numpy").zeros(10, dtype="float32")
        result = spectral_diff(sig, sig, 44100)
        self.assertIn("error", result)


if __name__ == "__main__":
    unittest.main()
