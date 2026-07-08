"""FM-1 Audio Interface Sample Rate Detection.

Tests what sample rates the FM-1 audio interface supports,
and measures AM depth at each rate to see if the SRC behavior changes.

Usage:
    uv run python scripts/test_audio_samplerates.py
    uv run python scripts/test_audio_samplerates.py --dry-run
"""
import argparse
import os
import sys
import time

import numpy as np
from scipy.io import wavfile
from scipy.signal import hilbert

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from vaver.audio.capture import AudioCapture
from vaver.audio.device import find_fm1_audio
from vaver.midi.port import MidiPort

OUTPUT_DIR = "results/eg_calibration"

_OP6 = 105
_P = {"r1": 0, "r2": 1, "r3": 2, "r4": 3, "l1": 4, "l2": 5, "l3": 6, "l4": 7,
      "ol": 16, "fc": 18, "ff": 19}

# Standard sample rates to test
SAMPLE_RATES = [44100, 48000, 88200, 96000, 176400, 192000]

# Test frequency: 8kHz (high AM noise, easy to detect)
TEST_NOTE = 61  # C4
TEST_FC = 26
TEST_FF = 11
TEST_FREQ = 7999.5  # Hz


def setup_hw():
    fm1_in, _ = find_fm1_audio()
    audio_dev = fm1_in.index if fm1_in else None
    midi = MidiPort(channel=1)
    midi.open_output(None)
    print(f"Audio: idx={audio_dev}, MIDI: {midi._output.name}")
    return midi, audio_dev


def _midi_retry(fn, *a, retries=5, **kw):
    for i in range(retries):
        try:
            return fn(*a, **kw)
        except Exception as e:
            if i < retries - 1:
                time.sleep(1.0 * (i + 1))
                continue
            raise


def sp(midi, off, val):
    _midi_retry(midi.send_dx7_param, _OP6 + off, val)
    time.sleep(0.5)


def kill_notes(midi):
    try:
        _midi_retry(midi.send_pc, 0)
    except Exception:
        time.sleep(0.5)
    time.sleep(1.0)
    try:
        _midi_retry(midi.send_pc, 127)
    except Exception:
        time.sleep(0.5)
    time.sleep(3.0)


def setup_voice(midi, note, fc, ff):
    kill_notes(midi)
    time.sleep(1.0)
    for off, val in [(_P["r1"], 99), (_P["l1"], 99), (_P["r2"], 0), (_P["l2"], 99),
                     (_P["r3"], 0), (_P["l3"], 99), (_P["r4"], 0), (_P["l4"], 0),
                     (_P["ol"], 99), (_P["fc"], fc), (_P["ff"], ff)]:
        sp(midi, off, val)


def measure_am_depth(mono, sr):
    """Measure AM depth using Hilbert envelope."""
    n = len(mono)
    seg = mono[n // 4:3 * n // 4]  # Middle 50%
    env = np.abs(hilbert(seg))
    mean_env = np.mean(env)
    std_env = np.std(env)
    am_depth = std_env / mean_env if mean_env > 0 else 0.0
    return am_depth


def test_sample_rate(midi, audio_dev, sr, duration=5.0):
    """Test if a sample rate works and measure AM depth."""
    print(f"\n  Testing {sr} Hz...", end=" ", flush=True)

    try:
        cap = AudioCapture(device_index=audio_dev, sample_rate=sr, channels=2, dtype="int16")
        cap.start()
        time.sleep(0.5)
        cap.flush()

        # Play note
        _midi_retry(midi.send_note_on, TEST_NOTE, 100)
        time.sleep(duration)
        frames = cap.stop()
        _midi_retry(midi.send_note_off, TEST_NOTE)

        if frames.ndim > 1:
            mono = frames.astype(np.float64).mean(axis=1) / 32768.0
        else:
            mono = frames.astype(np.float64) / 32768.0

        am_depth = measure_am_depth(mono, sr)
        print(f"OK  AM = {am_depth*100:.3f}%")

        # Save WAV
        wav_path = os.path.join(OUTPUT_DIR, f"sr_test_{sr}hz.wav")
        wavfile.write(wav_path, sr, (mono * 32767).astype(np.int16))

        return {
            "sample_rate": sr,
            "status": "ok",
            "am_depth": am_depth,
            "am_depth_pct": am_depth * 100,
            "n_samples": len(mono),
        }

    except Exception as e:
        print(f"FAILED: {e}")
        return {
            "sample_rate": sr,
            "status": "failed",
            "am_depth": None,
            "am_depth_pct": None,
            "n_samples": 0,
        }


def main():
    parser = argparse.ArgumentParser(description="FM-1 audio interface sample rate detection")
    parser.add_argument("--duration", type=float, default=5.0,
                        help="Recording duration per sample rate (seconds)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print plan without recording")
    args = parser.parse_args()

    print(f"FM-1 Audio Interface Sample Rate Detection")
    print(f"=" * 60)
    print(f"Test frequency: {TEST_FREQ} Hz (high AM noise)")
    print(f"Sample rates to test: {SAMPLE_RATES}")
    print(f"Duration: {args.duration}s per rate")
    print()

    if args.dry_run:
        print("Dry run — would test:")
        for sr in SAMPLE_RATES:
            print(f"  {sr} Hz")
        return

    midi, audio_dev = setup_hw()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    results = []

    try:
        # Setup voice
        setup_voice(midi, TEST_NOTE, TEST_FC, TEST_FF)

        # Test each sample rate
        for sr in SAMPLE_RATES:
            result = test_sample_rate(midi, audio_dev, sr, args.duration)
            results.append(result)
            time.sleep(2.0)  # Pause between tests

    finally:
        kill_notes(midi)
        midi.close()

    # Print summary
    print(f"\n{'='*60}")
    print("RESULTS")
    print(f"{'='*60}")

    working_rates = [r for r in results if r["status"] == "ok"]
    failed_rates = [r for r in results if r["status"] == "failed"]

    print(f"\nWorking sample rates: {len(working_rates)}/{len(results)}")
    for r in working_rates:
        print(f"  {r['sample_rate']:6d} Hz  AM = {r['am_depth_pct']:.3f}%")

    if failed_rates:
        print(f"\nFailed sample rates: {len(failed_rates)}")
        for r in failed_rates:
            print(f"  {r['sample_rate']:6d} Hz")

    # Analysis
    if len(working_rates) >= 2:
        print(f"\nAnalysis:")
        print(f"  If FM-1 uses different SRC for different output rates,")
        print(f"  the AM depth should vary with sample rate.")
        print(f"  Lower AM = better SRC quality or closer to internal rate.")

        # Find rate with lowest AM
        best = min(working_rates, key=lambda r: r["am_depth"])
        print(f"\n  Best sample rate: {best['sample_rate']} Hz (AM = {best['am_depth_pct']:.3f}%)")

        # Check if any rate is close to internal rate (53333 Hz)
        internal_rate = 53333.33
        closest = min(working_rates, key=lambda r: abs(r["sample_rate"] - internal_rate))
        print(f"  Closest to internal rate ({internal_rate:.0f} Hz): {closest['sample_rate']} Hz")

    # Save results
    import csv
    csv_path = os.path.join(OUTPUT_DIR, "sample_rate_test.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sample_rate", "status", "am_depth_pct", "n_samples"])
        w.writeheader()
        for r in results:
            w.writerow({
                "sample_rate": r["sample_rate"],
                "status": r["status"],
                "am_depth_pct": f"{r['am_depth_pct']:.3f}" if r["am_depth_pct"] else "",
                "n_samples": r["n_samples"],
            })
    print(f"\nSaved results to {csv_path}")


if __name__ == "__main__":
    main()
