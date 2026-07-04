"""Automated envelope parameter measurement for FM-1 hardware calibration.

For each (param, value) pair:
  1. Send SysEX to set the parameter
  2. Record hardware audio
  3. Render SIM audio with same parameters
  4. Extract envelope metrics
  5. Save to CSV
"""
from __future__ import annotations

import csv
import os
import sys
import time
import math
import numpy as np
import soundfile as sf
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from vaver.test.sysex_params import (
    DX7Synth, load_yaml_voice, yaml_to_voice, _OP_BASE, PARAM_TABLE,
    _scale_outlevel,
)
from vaver.midi import MidiPort
from vaver.audio import AudioCapture, find_fm1_audio


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
SR = 44100
TEST_NOTE = 60  # C4
ATTACK_DUR = 0.2
SUSTAIN_DUR = 0.5
RELEASE_DUR = 0.5
SETTLE_TIME = 0.5
NOTE_OFF_TIME = 0.7  # note-off at 0.7s for release measurement
OUTPUT_GAIN = 0.08

MEASURE_DIR = "recordings/envelope_measurements"
RESULTS_DIR = "results"


def ensure_dirs():
    os.makedirs(MEASURE_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Envelope extraction
# ---------------------------------------------------------------------------
def extract_release_metrics(hw: np.ndarray, sim: np.ndarray, sr: int,
                             hw_noff: int, sim_noff: int) -> dict:
    """Extract release envelope metrics from HW and SIM audio."""
    hw_r = hw[hw_noff:]
    sim_r = sim[sim_noff:]

    # Peak envelope (64-sample windows)
    def peak_env(sig, window=64):
        env = []
        for i in range(0, len(sig), window):
            chunk = sig[i:i+window]
            if len(chunk) > 0:
                env.append(np.max(np.abs(chunk)))
        return np.array(env)

    hw_env = peak_env(hw_r)
    sim_env = peak_env(sim_r)

    # Find 50% decay time
    hw_init = hw_env[0]
    sim_init = sim_env[0]
    hw_50 = None
    sim_50 = None
    for i, val in enumerate(hw_env):
        if val < hw_init * 0.5 and hw_50 is None:
            hw_50 = i * 64
    for i, val in enumerate(sim_env):
        if val < sim_init * 0.5 and sim_50 is None:
            sim_50 = i * 64

    # Find 10% decay time
    hw_10 = None
    sim_10 = None
    for i, val in enumerate(hw_env):
        if val < hw_init * 0.1 and hw_10 is None:
            hw_10 = i * 64
    for i, val in enumerate(sim_env):
        if val < sim_init * 0.1 and sim_10 is None:
            sim_10 = i * 64

    # Cosine similarity on release region
    min_len = min(len(hw_r), len(sim_r))
    if min_len > 0 and np.linalg.norm(hw_r[:min_len]) > 0 and np.linalg.norm(sim_r[:min_len]) > 0:
        cos_r = np.dot(hw_r[:min_len], sim_r[:min_len]) / (
            np.linalg.norm(hw_r[:min_len]) * np.linalg.norm(sim_r[:min_len])
        )
    else:
        cos_r = 0.0

    return {
        "hw_init": float(hw_init),
        "sim_init": float(sim_init),
        "hw_50": hw_50 if hw_50 is not None else -1,
        "sim_50": sim_50 if sim_50 is not None else -1,
        "hw_10": hw_10 if hw_10 is not None else -1,
        "sim_10": sim_10 if sim_10 is not None else -1,
        "release_cosine": float(cos_r),
    }


def extract_attack_metrics(hw: np.ndarray, sim: np.ndarray, sr: int,
                            note_on_sample: int = 0) -> dict:
    """Extract attack envelope metrics."""
    # Attack region: first 0.5s
    att_len = int(0.5 * sr)
    hw_a = hw[note_on_sample:note_on_sample + att_len]
    sim_a = sim[note_on_sample:note_on_sample + att_len]

    # Find peak
    hw_peak = np.max(np.abs(hw_a)) if len(hw_a) > 0 else 0
    sim_peak = np.max(np.abs(sim_a)) if len(sim_a) > 0 else 0

    # Find 90% rise time
    hw_90 = None
    sim_90 = None
    threshold = 0.9 * hw_peak
    for i, val in enumerate(hw_a):
        if val >= threshold and hw_90 is None:
            hw_90 = i
    threshold = 0.9 * sim_peak
    for i, val in enumerate(sim_a):
        if val >= threshold and sim_90 is None:
            sim_90 = i

    return {
        "hw_peak": float(hw_peak),
        "sim_peak": float(sim_peak),
        "hw_90": hw_90 if hw_90 is not None else -1,
        "sim_90": sim_90 if sim_90 is not None else -1,
    }


# ---------------------------------------------------------------------------
# Recording and rendering
# ---------------------------------------------------------------------------
def record_hardware(midi: MidiPort, cap: AudioCapture, note: int = TEST_NOTE) -> np.ndarray:
    """Record a note burst from hardware."""
    midi.send_cc(64, 0)  # sustain off
    try:
        cap.start()
        time.sleep(0.05)
        midi.send_note_on(note, velocity=100)
        time.sleep(ATTACK_DUR + SUSTAIN_DUR)
        midi.send_note_off(note)
        time.sleep(RELEASE_DUR)
        cap.stop()
    except Exception as e:
        print(f"Recording error: {e}")
    frames = cap.get_frames()
    return frames[:, 0] if frames.ndim > 1 else frames


def render_sim(voice: bytearray, param_number: int = -1, param_value: int = None) -> np.ndarray:
    """Render SIM audio with optional parameter override."""
    if param_number >= 0 and param_value is not None:
        voice = bytearray(voice)
        voice[param_number] = param_value
    synth = DX7Synth(voice)
    return synth.render(
        midinote=TEST_NOTE,
        velocity=100,
        duration=ATTACK_DUR + SUSTAIN_DUR + RELEASE_DUR,
        sr=SR,
        output_gain=OUTPUT_GAIN,
        note_off_time=NOTE_OFF_TIME,
    )


# ---------------------------------------------------------------------------
# Measurement functions
# ---------------------------------------------------------------------------
def measure_release_curve(r4_value: int, yaml_path: str = "128 SINE.yaml") -> dict:
    """Measure release characteristics for a given R4 value."""
    ensure_dirs()

    # Load voice and set R4 for the active operator (YAML OP6 = DX7 OP1, base=105)
    voice = load_yaml_voice(yaml_path)
    voice = bytearray(voice)
    # DX7 OP1 R4 is at offset 108 (base 105 + 3)
    voice[108] = r4_value
    r4_param = 108  # DX7 param number for OP1 R4

    # Setup MIDI and audio
    midi = MidiPort(channel=1)
    midi.open_output('FM-1 Midi 4')
    fm1_in, _ = find_fm1_audio()
    audio_dev = fm1_in.index if fm1_in else None
    cap = AudioCapture(device_index=audio_dev, sample_rate=SR, channels=2,
                       output_path=f"{MEASURE_DIR}/temp.wav")

    # Send modified R4 parameter (assumes SINE preset is already loaded)
    midi.send_dx7_param(r4_param, r4_value)
    time.sleep(0.5)

    # Record hardware
    print(f"Recording HW: R4={r4_value}")
    hw_audio = record_hardware(midi, cap)

    # Render SIM
    sim_audio = render_sim(voice)

    # Save recordings
    hw_path = f"{MEASURE_DIR}/r4_{r4_value:03d}_hw.wav"
    sim_path = f"{MEASURE_DIR}/r4_{r4_value:03d}_sim.wav"
    sf.write(hw_path, hw_audio.astype(np.float32), SR)
    sf.write(sim_path, sim_audio.astype(np.float32), SR)

    # Extract metrics
    hw_noff = int((0.05 + ATTACK_DUR + SUSTAIN_DUR) * SR)
    sim_noff = int(NOTE_OFF_TIME * SR)
    metrics = extract_release_metrics(hw_audio, sim_audio, SR, hw_noff, sim_noff)
    metrics["r4"] = r4_value
    metrics["hw_path"] = hw_path
    metrics["sim_path"] = sim_path

    return metrics


def measure_all_release_rates(yaml_path: str = "128 SINE.yaml") -> list[dict]:
    """Measure release for R4=0,10,20,...,99."""
    results = []
    for r4 in range(0, 100, 10):
        try:
            metrics = measure_release_curve(r4, yaml_path)
            results.append(metrics)
            print(f"  R4={r4}: HW_50={metrics['hw_50']} SIM_50={metrics['sim_50']} "
                  f"cos={metrics['release_cosine']:.3f}")
        except Exception as e:
            print(f"  R4={r4}: ERROR {e}")
        time.sleep(SETTLE_TIME)
    return results


def save_results(results: list[dict], filename: str = "release_calibration.csv"):
    """Save measurement results to CSV."""
    path = os.path.join(RESULTS_DIR, filename)
    if not results:
        return
    fields = list(results[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved {len(results)} results to {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Measure FM-1 envelope parameters")
    parser.add_argument("--param", default="release", choices=["release", "attack", "decay1", "decay2", "level"])
    parser.add_argument("--yaml", default="128 SINE.yaml")
    parser.add_argument("--from-val", type=int, default=0)
    parser.add_argument("--to-val", type=int, default=99)
    parser.add_argument("--step", type=int, default=10)
    args = parser.parse_args()

    ensure_dirs()

    if args.param == "release":
        print("=== Measuring Release (R4) ===")
        results = []
        for r4 in range(args.from_val, args.to_val + 1, args.step):
            try:
                metrics = measure_release_curve(r4, args.yaml)
                results.append(metrics)
                print(f"  R4={r4}: HW_50={metrics['hw_50']} SIM_50={metrics['sim_50']} "
                      f"cos={metrics['release_cosine']:.3f}")
            except Exception as e:
                print(f"  R4={r4}: ERROR {e}")
            time.sleep(SETTLE_TIME)
        save_results(results, "release_calibration.csv")

    elif args.param == "attack":
        print("=== Measuring Attack (R1) ===")
        # TODO: implement
        print("Not yet implemented")

    elif args.param == "decay1":
        print("=== Measuring Decay1 (R2) ===")
        # TODO: implement
        print("Not yet implemented")

    elif args.param == "decay2":
        print("=== Measuring Decay2 (R3) ===")
        # TODO: implement
        print("Not yet implemented")

    elif args.param == "level":
        print("=== Measuring Level (L1-L4) ===")
        # TODO: implement
        print("Not yet implemented")
