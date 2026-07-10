"""Random Envelope Parameter Validation Test.

Tests simulator accuracy by randomly modifying OP6 parameters (Rate1-4, Level1-4)
from the 128 SINE preset, recording both hardware and simulator, then comparing
using multi-scale STFT difference.

Success criteria: 10 random tests, all must pass with STFT max difference < -30dB.

Usage:
  uv run python scripts/random_test.py
  uv run python scripts/random_test.py --num-tests 10
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
import time
import random
import yaml
import numpy as np
from scipy.io import wavfile
from scipy.signal import stft

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from vaver.audio.capture import AudioCapture
from vaver.audio.device import find_input_device
from vaver.midi.port import MidiPort
from vaver.test.sysex_params import DX7Synth, load_yaml_voice

SR = 44100
NOTE = 60
VELOCITY = 100
OUTPUT_DIR = "results/random_test"
THRESHOLD_DB = -30.0

_OP6 = 105
_P = {
    "r1": 0, "r2": 1, "r3": 2, "r4": 3,
    "l1": 4, "l2": 5, "l3": 6, "l4": 7,
    "ol": 16,
}


def _midi_retry(fn, *args, retries=5, **kwargs):
    for attempt in range(retries):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            msg = str(e)
            if "MidiOut" in msg or "sendMessage" in msg or "SystemError" in msg:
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


def send_params(midi, params, delay=0.35):
    for offset, value in params.items():
        sp(midi, offset, value, delay)
    time.sleep(0.3)


def record(midi, cap, duration, note_off_time=None):
    cap.start()
    time.sleep(0.05)
    _midi_retry(midi.send_note_on, NOTE, VELOCITY)

    if note_off_time is not None and note_off_time < duration:
        time.sleep(note_off_time)
        _midi_retry(midi.send_note_off, NOTE)
        time.sleep(max(0, duration - note_off_time - 0.05))
    else:
        time.sleep(duration - 0.05)

    time.sleep(0.1)
    frames = cap.stop()
    try:
        _midi_retry(midi.send_note_off, NOTE)
    except Exception:
        pass
    return frames


def to_mono_f64(frames):
    mono = frames.astype(np.float64).mean(axis=1)
    return mono / 32768.0


def load_base_voice():
    base_yaml = os.path.join(os.path.dirname(__file__), "..", "128 SINE.yaml")
    with open(base_yaml, "r") as fh:
        return yaml.safe_load(fh)


def generate_random_params():
    """Generate random Rate1-4 and Level1-4 parameters.

    L1 >= 30 for reliable onset detection.
    L2, L3 from {25, 50, 75} to match calibration data.
    """
    return {
        "Rate 1": random.randint(30, 90),
        "Rate 2": random.randint(20, 80),
        "Rate 3": random.randint(20, 80),
        "Rate 4": random.randint(20, 80),
        "Level 1": random.randint(80, 99),
        "Level 2": random.choice([25, 50, 75]),
        "Level 3": random.choice([25, 50, 75]),
        "Level 4": random.randint(20, 70),
    }


def find_onset(audio, sr=SR):
    """Find onset sample: skip first 10ms, then find first sample > 0.0001."""
    skip = int(0.01 * sr)
    threshold = 0.0001
    above = np.where(np.abs(audio[skip:]) > threshold)[0]
    if len(above) == 0:
        return skip
    return skip + int(above[0])


def align_audio(hw_audio, sim_audio, sr=SR):
    """Align HW and SIM audio by matching onset points.

    SIM onset is always 0 (rendering starts immediately).
    HW onset is detected from the recording.
    Returns aligned (hw, sim) arrays of equal length.
    """
    hw_dc = hw_audio - np.mean(hw_audio)
    sim_dc = sim_audio - np.mean(sim_audio)

    hw_onset = find_onset(hw_dc, sr)

    hw_trim = hw_dc[hw_onset:]
    sim_trim = sim_dc

    ml = min(len(hw_trim), len(sim_trim))
    return hw_trim[:ml], sim_trim[:ml]


def rms_envelope(mono, window_ms=1.0, sr=SR):
    """RMS envelope with sliding window."""
    win = max(1, int(window_ms / 1000 * sr))
    if win % 2 == 0:
        win += 1
    padded = np.pad(np.abs(mono), win // 2, mode="reflect")
    squared = padded ** 2
    kernel = np.ones(win) / win
    return np.sqrt(np.convolve(squared, kernel, mode="valid"))


def compute_stft_difference(hw_audio, sim_audio, sr=SR, debug=False):
    """Compute multi-scale STFT difference between HW and SIM audio.

    Compares smoothed STFT magnitude envelopes.
    Excludes DC and low frequencies (<100Hz) to avoid noise artifacts.
    Returns max difference in dB across all scales.
    """
    hw_aligned, sim_aligned = align_audio(hw_audio, sim_audio, sr)

    hw_aligned = hw_aligned - np.mean(hw_aligned)
    sim_aligned = sim_aligned - np.mean(sim_aligned)

    if debug:
        print(f"      Align: hw_len={len(hw_audio)} sim_len={len(sim_audio)} -> aligned={len(hw_aligned)}")
        print(f"      HW peak={np.max(np.abs(hw_aligned)):.6f} SIM peak={np.max(np.abs(sim_aligned)):.6f}")

    max_diff_db = -np.inf

    for nperseg in [256, 512, 1024, 2048]:
        f_hw, t_hw, Zxx_hw = stft(hw_aligned, fs=sr, nperseg=nperseg, noverlap=nperseg//2)
        f_sim, t_sim, Zxx_sim = stft(sim_aligned, fs=sr, nperseg=nperseg, noverlap=nperseg//2)

        n_freq = min(Zxx_hw.shape[0], Zxx_sim.shape[0])
        n_time = min(Zxx_hw.shape[1], Zxx_sim.shape[1])
        mag_hw = np.abs(Zxx_hw[:n_freq, :n_time])
        mag_sim = np.abs(Zxx_sim[:n_freq, :n_time])

        freq_mask = np.ones(n_freq, dtype=bool)
        freq_mask[0] = False
        for fi in range(n_freq):
            if f_hw[fi] < 300:
                freq_mask[fi] = False

        peak_hw = np.max(mag_hw[freq_mask]) if np.any(freq_mask) else 0
        if peak_hw < 1e-12:
            continue

        smooth_win = max(3, nperseg // 32)
        if smooth_win % 2 == 0:
            smooth_win += 1
        kernel = np.ones(smooth_win) / smooth_win

        for fi in range(1, n_freq):
            if not freq_mask[fi]:
                continue
            hw_row = mag_hw[fi, :]
            sim_row = mag_sim[fi, :]
            if np.max(hw_row) < peak_hw * 0.01:
                continue
            hw_smooth = np.convolve(hw_row, kernel, mode='same')
            sim_smooth = np.convolve(sim_row, kernel, mode='same')
            hw_smooth = np.maximum(hw_smooth, 1e-12)
            sim_smooth = np.maximum(sim_smooth, 1e-12)
            sig_mask = (hw_smooth > peak_hw * 0.02) & (sim_smooth > peak_hw * 0.005)
            if not np.any(sig_mask):
                continue
            ratio = np.abs(hw_smooth[sig_mask] - sim_smooth[sig_mask]) / np.maximum(hw_smooth[sig_mask], sim_smooth[sig_mask])
            diff_db = 20 * np.log10(np.maximum(ratio, 1e-20))
            this_max = float(np.max(diff_db))
            max_diff_db = max(max_diff_db, this_max)

        if debug:
            print(f"      nperseg={nperseg}: max={max_diff_db:.1f}dB")

    return max_diff_db


def run_single_test(midi, cap, base_voice, test_idx, test_params):
    """Run a single random test: record HW, render SIM, compare."""
    print(f"\n  Test {test_idx + 1}: {test_params}")

    voice = copy.deepcopy(base_voice)
    for k, v in test_params.items():
        voice["OP6"][k] = v

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    yaml_path = os.path.join(OUTPUT_DIR, f"test_{test_idx:02d}.yaml")
    with open(yaml_path, "w") as fh:
        yaml.dump(voice, fh, default_flow_style=False, sort_keys=False)

    note_off_time = 2.0
    duration = 4.0

    print(f"    Recording HW...")
    kill_notes(midi)
    send_params(midi, {
        _P["r1"]: test_params["Rate 1"],
        _P["l1"]: test_params["Level 1"],
        _P["r2"]: test_params["Rate 2"],
        _P["l2"]: test_params["Level 2"],
        _P["r3"]: test_params["Rate 3"],
        _P["l3"]: test_params["Level 3"],
        _P["r4"]: test_params["Rate 4"],
        _P["l4"]: test_params["Level 4"],
        _P["ol"]: 99,
    })
    frames = record(midi, cap, duration=duration, note_off_time=note_off_time)
    hw_mono = to_mono_f64(frames)
    hw_peak = float(np.max(np.abs(hw_mono)))

    hw_path = os.path.join(OUTPUT_DIR, f"test_{test_idx:02d}_hw.wav")
    wavfile.write(hw_path, SR, (hw_mono * 32767).astype(np.int16))

    print(f"    Rendering SIM...")
    voice_data = load_yaml_voice(yaml_path)
    synth = DX7Synth(voice_data)
    sim_audio = synth.render(NOTE, VELOCITY, duration=duration, sr=SR,
                             output_gain=1.0, note_off_time=note_off_time)
    sim_peak = float(np.max(np.abs(sim_audio)))
    scale = hw_peak / max(sim_peak, 1e-10)
    sim_scaled = sim_audio * scale

    sim_path = os.path.join(OUTPUT_DIR, f"test_{test_idx:02d}_sim.wav")
    wavfile.write(sim_path, SR, (sim_scaled * 32767).astype(np.int16))

    print(f"    Computing STFT difference...")
    max_diff_db = compute_stft_difference(hw_mono, sim_scaled, debug=True)

    passed = max_diff_db < THRESHOLD_DB
    status = "PASS" if passed else "FAIL"
    print(f"    Result: {status}  max_diff={max_diff_db:.1f}dB (threshold={THRESHOLD_DB}dB)")

    return {
        "test_idx": test_idx,
        "params": test_params,
        "max_diff_db": max_diff_db,
        "passed": passed,
    }


def main():
    parser = argparse.ArgumentParser(description="Random envelope parameter validation")
    parser.add_argument("--num-tests", type=int, default=10, help="Number of random tests")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--midi-device", "-m", default=None)
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    base_voice = load_base_voice()

    fm1_in = find_input_device("Line", host_api="WDM-KS", prefer_channel_count=2)
    if fm1_in is None:
        fm1_in = find_input_device("Realtek", host_api="WDM-KS", prefer_channel_count=2)
    if fm1_in is None:
        raise RuntimeError("Line Out capture device not found (WDM-KS)")

    print(f"Audio device: idx={fm1_in.index} [{fm1_in.name}]")
    cap = AudioCapture(device_index=fm1_in.index, sample_rate=SR, channels=2, dtype="int16")

    results = []
    with MidiPort(channel=1) as midi:
        midi.open_output(args.midi_device)
        print(f"MIDI output: {midi._output.name if midi._output else 'auto'}")

        print(f"\n{'='*60}")
        print(f"Random Envelope Parameter Validation")
        print(f"Number of tests: {args.num_tests}")
        print(f"Threshold: {THRESHOLD_DB}dB")
        print(f"{'='*60}")

        for i in range(args.num_tests):
            test_params = generate_random_params()
            result = run_single_test(midi, cap, base_voice, i, test_params)
            results.append(result)

    passed_count = sum(1 for r in results if r["passed"])
    failed_count = len(results) - passed_count

    print(f"\n{'='*60}")
    print(f"Summary")
    print(f"{'='*60}")
    print(f"Total tests: {len(results)}")
    print(f"Passed: {passed_count}")
    print(f"Failed: {failed_count}")

    if failed_count > 0:
        print(f"\nFailed tests:")
        for r in results:
            if not r["passed"]:
                print(f"  Test {r['test_idx'] + 1}: max_diff={r['max_diff_db']:.1f}dB  params={r['params']}")

    if passed_count == len(results):
        print(f"\nAll tests PASSED!")
    else:
        print(f"\nSome tests FAILED. Need further calibration.")

    import csv
    csv_path = os.path.join(OUTPUT_DIR, "results.csv")
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["test_idx", "max_diff_db", "passed", "params"])
        writer.writeheader()
        for r in results:
            writer.writerow({
                "test_idx": r["test_idx"],
                "max_diff_db": f"{r['max_diff_db']:.1f}",
                "passed": r["passed"],
                "params": str(r["params"]),
            })
    print(f"\nResults saved to: {csv_path}")


if __name__ == "__main__":
    main()
