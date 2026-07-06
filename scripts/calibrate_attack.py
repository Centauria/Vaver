"""FM-1 Attack Envelope Calibration — Hilbert-based extraction.

Records HW attack for each R1 value using unified config:
  R1=X, L1=99, R2=0, L2=99, R3=0, L3=99, R4=0, L4=0, OL=99

R2=0, L2=99 → holds at peak after attack completes (no decay).

Uses Hilbert transform for smooth, sample-accurate envelope extraction.
Kills note after each recording to prevent sustain overlap.

Usage:
  uv run python scripts/calibrate_attack.py
  uv run python scripts/calibrate_attack.py --r1 40,70,99
  uv run python scripts/calibrate_attack.py --dry-run
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from scipy.signal import hilbert

SR = 44100
NOTE = 84  # C6 for high-frequency attack resolution
VELOCITY = 100
OUTPUT_DIR = "results/eg_calibration"
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "attack_hilbert_hw.csv")

_OP6 = 105
_P = {
    "r1": 0, "r2": 1, "r3": 2, "r4": 3,
    "l1": 4, "l2": 5, "l3": 6, "l4": 7,
    "ol": 16,
    "freq_coarse": 18,
}

# R1 values and their recording durations (seconds)
R1_SPECS = [
    (0,  90),    # slow growth, needs long observation
    (10, 30),    # ~20s to peak
    (20, 15),    # ~10s to peak
    (25, 15),
    (30, 10),
    (40, 8),
    (50, 5),
    (60, 3),
    (70, 3),
    (80, 2),
    (90, 2),
    (99, 2),
]


def _init_hw():
    from vaver.audio.capture import AudioCapture
    from vaver.audio.device import find_fm1_audio
    from vaver.midi.port import MidiPort
    return AudioCapture, find_fm1_audio, MidiPort


def setup_hw():
    """Initialize MIDI and audio hardware. Returns (midi, cap)."""
    AudioCapture, find_fm1_audio, MidiPort = _init_hw()

    fm1_in, _ = find_fm1_audio()
    audio_dev = fm1_in.index if fm1_in else None
    if fm1_in:
        print(f"FM1 audio: idx={audio_dev} ('{fm1_in.name}')")
    else:
        print("WARNING: No FM1 audio detected, using default.")

    cap = AudioCapture(device_index=audio_dev, sample_rate=SR, channels=2, dtype="int16")
    midi = MidiPort(channel=1)
    midi.open_output(None)  # auto-detect
    print(f"MIDI output: {midi._output.name if midi._output else 'auto'}")
    return midi, cap


def _midi_retry(fn, *args, retries=5, **kwargs):
    for attempt in range(retries):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            if "MidiOut" in str(e) or "SystemError" in str(e):
                if attempt < retries - 1:
                    time.sleep(1.0 * (attempt + 1))
                    continue
            raise


def sp(midi, param_offset, value, delay=0.35):
    _midi_retry(midi.send_dx7_param, _OP6 + param_offset, value)
    time.sleep(delay)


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


def to_mono_f64(frames):
    """Stereo int16 → mono float64 [-1, 1]."""
    mono = frames.astype(np.float64).mean(axis=1)
    return mono / 32768.0


def hilbert_envelope(mono):
    """Extract instantaneous envelope via Hilbert transform.

    Returns array of same length as mono, values in amplitude units.
    """
    analytic = hilbert(mono)
    return np.abs(analytic)


def find_onset(env, threshold_factor=0.001):
    """Find onset: first sample exceeding threshold_factor * peak."""
    peak = float(np.max(env))
    if peak < 1e-10:
        return 0
    threshold = peak * threshold_factor
    above = np.where(env > threshold)[0]
    return int(above[0]) if len(above) > 0 else 0


def record_and_extract(midi, cap, r1, duration):
    """Record one attack, return (time_ms, envelope) arrays.

    Envelope is Hilbert-based, normalized by settle level.
    Assumes cap stream is already open (cap.start() called once).
    """
    # Set unified config: R1=X, L1=99, hold at peak
    kill_notes(midi)
    sp(midi, _P["r1"], r1)
    sp(midi, _P["l1"], 99)
    sp(midi, _P["r2"], 0)
    sp(midi, _P["l2"], 99)
    sp(midi, _P["r3"], 0)
    sp(midi, _P["l3"], 99)
    sp(midi, _P["r4"], 0)
    sp(midi, _P["l4"], 0)
    sp(midi, _P["ol"], 99)
    sp(midi, _P["freq_coarse"], 8)  # 8*C6=8.4kHz, 5.25 samples/cycle at 44.1kHz

    # Flush buffer, wait for residual to pass, flush again
    cap.flush()
    time.sleep(0.5)
    cap.flush()

    # Record: flush → silence → note_on → wait → grab frames
    cap.flush()
    time.sleep(0.1)  # 100ms of clean silence
    _midi_retry(midi.send_note_on, NOTE, VELOCITY)
    time.sleep(duration)
    frames = cap.get_frames()

    try:
        _midi_retry(midi.send_note_off, NOTE)
    except Exception:
        pass

    # Process
    mono = to_mono_f64(frames)
    env = hilbert_envelope(mono)

    # Find onset
    onset = find_onset(env)

    # Find peak for normalization (after onset)
    peak_val = float(np.max(env[onset:]))
    if peak_val < 1e-10:
        peak_val = 1e-10

    # Extract from onset, normalized by peak
    t_ms = np.arange(len(env) - onset) / SR * 1000.0
    env_norm = env[onset:] / peak_val

    return t_ms, env_norm, mono[onset:], peak_val


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--r1", type=str, default=None,
                        help="Comma-separated R1 values (default: all)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        print("Dry run — would record R1 values:")
        for r1, dur in R1_SPECS:
            print(f"  R1={r1:2d}  duration={dur}s")
        return

    midi, cap = setup_hw()

    if args.r1:
        r1_list = [int(x) for x in args.r1.split(",")]
        # Fast attacks (>=80) only need ~2s recording
        specs = [(r1, 2 if r1 >= 80 else 15) for r1 in r1_list]
    else:
        specs = R1_SPECS

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    rows = []

    # Open stream once — keeps WASAPI session alive between recordings
    cap.start()
    time.sleep(1.0)  # let stream stabilize
    cap.flush()

    try:
        for idx, (r1, dur) in enumerate(specs):
            print(f"\n[{idx+1}/{len(specs)}] R1={r1}  recording {dur}s...")
            t_ms, env_norm, raw, settle = record_and_extract(midi, cap, r1, dur)

            print(f"  settle={settle:.6f}  onset_samples={len(env_norm)}")

            # Save raw wav for verification
            from scipy.io import wavfile
            wav_path = os.path.join(OUTPUT_DIR, f"attack_r1_{r1:02d}_hw.wav")
            wavfile.write(wav_path, SR, (raw * 32767).astype(np.int16))

            # Downsample to 1ms resolution for CSV
            step = max(1, int(SR / 1000))  # ~44 samples per ms
            for i in range(0, len(env_norm), step):
                rows.append({
                    "r1": r1,
                    "time_ms": f"{t_ms[i]:.2f}",
                    "envelope": f"{env_norm[i]:.6f}",
                    "amplitude": f"{env_norm[i] * settle:.8f}",
                })

            # Also save full-resolution data per R1
            full_csv = os.path.join(OUTPUT_DIR, f"attack_r1_{r1:02d}_hw_full.csv")
            with open(full_csv, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["time_ms", "envelope", "amplitude"])
                w.writeheader()
                for i in range(len(env_norm)):
                    w.writerow({
                        "time_ms": f"{t_ms[i]:.3f}",
                        "envelope": f"{env_norm[i]:.6f}",
                        "amplitude": f"{env_norm[i] * settle:.8f}",
                    })
            print(f"  Saved {full_csv} ({len(env_norm)} samples)")

        # Save combined CSV (inside try so it runs before cleanup)
        with open(OUTPUT_CSV, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["r1", "time_ms", "envelope", "amplitude"])
            w.writeheader()
            w.writerows(rows)
        print(f"\nSaved {len(rows)} rows to {OUTPUT_CSV}")
    finally:
        # Close stream
        cap.stop()
        # Kill any residual notes (L4=0 doesn't stop sustained notes)
        kill_notes(midi)
        midi.close()


if __name__ == "__main__":
    main()
