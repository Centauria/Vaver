"""LFO AM Leakage Experiments — 2026-07-09.

Test hypothesis: FM-1 LFO leaks into amplitude despite AMD=0/PMD=0.

Experiments:
  A. Speed sweep (AM frequency should track LFO frequency)
  B. PMD test (AM depth should increase with PMD)
  C. Waveform test (AM shape should follow LFO wave)
  D. AMD test (positive control)

Usage:
    uv run python scripts/lfo_experiments.py --phase A|B|C|D|all
"""
import argparse
import csv
import os
import sys
import time
from typing import Optional

import numpy as np
from scipy.io import wavfile
from scipy.signal import hilbert

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from vaver.audio.capture import AudioCapture
from vaver.audio.device import find_fm1_audio
from vaver.midi.port import MidiPort

SR = 44100
OUTPUT_DIR = "results/eg_calibration"

# OP6 base and FM-1 per-OP param offsets
_OP6 = 105
_P = {"r1": 0, "r2": 1, "r3": 2, "r4": 3, "l1": 4, "l2": 5, "l3": 6, "l4": 7,
      "bp": 8, "ld": 9, "rd": 10, "lc": 11, "rc": 12, "rs": 13,
      "ams": 14, "kv": 15, "ol": 16, "fc": 18, "ff": 19, "dt": 20}

# LFO param numbers (DX7 standard, verified on FM-1)
_LFO_SPEED = 137
_LFO_PMD = 139
_LFO_AMD = 140
_LFO_WAVE = 142
_LFO_SYNC = 143

# LFO wave names
WAVE_NAMES = {0: "Triangle", 1: "SawDown", 2: "SawUp", 3: "Square", 4: "Sine", 5: "S&Hold"}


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


def sp(midi, op_base, off, val):
    _midi_retry(midi.send_dx7_param, op_base + off, val)
    time.sleep(0.5)


def send_lfo(midi, param, val):
    _midi_retry(midi.send_dx7_param, param, val)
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


def setup_voice(midi):
    """Setup OP6-only voice with instant envelope, 8kHz."""
    kill_notes(midi)
    for off, val in [(_P["r1"], 99), (_P["l1"], 99), (_P["r2"], 0), (_P["l2"], 99),
                     (_P["r3"], 0), (_P["l3"], 99), (_P["r4"], 0), (_P["l4"], 0),
                     (_P["ol"], 99), (_P["fc"], 26), (_P["ff"], 11)]:
        sp(midi, _OP6, off, val)


def configure_lfo(midi, speed=44, pmd=0, amd=0, wave=4, sync=1):
    """Configure LFO parameters."""
    send_lfo(midi, _LFO_SPEED, speed)
    send_lfo(midi, _LFO_PMD, pmd)
    send_lfo(midi, _LFO_AMD, amd)
    send_lfo(midi, _LFO_WAVE, wave)
    send_lfo(midi, _LFO_SYNC, sync)


def record_audio(midi, audio_dev, note=61, dur=10.0):
    cap = AudioCapture(device_index=audio_dev, sample_rate=SR, channels=2, dtype="int16")
    cap.start()
    time.sleep(0.5)
    cap.flush()
    _midi_retry(midi.send_note_on, note, 100)
    time.sleep(dur)
    frames = cap.stop()
    try:
        _midi_retry(midi.send_note_off, note)
    except Exception:
        pass
    if frames.ndim > 1:
        mono = frames.astype(np.float64).mean(axis=1) / 32768.0
    else:
        mono = frames.astype(np.float64) / 32768.0
    return mono


def measure_am(mono, sr=SR):
    n = len(mono)
    skip = max(int(sr * 0.1), int(sr * min(1.0, (n/sr) * 0.1)))
    skip_end = max(int(sr * 0.05), int(sr * min(0.5, (n/sr) * 0.05)))
    seg = mono[skip:n - skip_end] if skip_end > 0 else mono[skip:]
    if len(seg) < sr * 0.1:
        seg = mono

    env = np.abs(hilbert(seg))
    env_mean = np.mean(env)
    env_std = np.std(env)
    am_depth = env_std / env_mean if env_mean > 1e-10 else 0.0

    env_detrend = env - np.mean(env)
    env_fft = np.abs(np.fft.rfft(env_detrend))
    env_freqs = np.fft.rfftfreq(len(env_detrend), 1.0 / sr)
    env_fft[0] = 0
    env_fft[env_freqs < 1.0] = 0
    am_freq_idx = np.argmax(env_fft)
    am_freq = env_freqs[am_freq_idx]

    return {"am_depth": am_depth, "am_freq": am_freq, "env_mean": env_mean}


# ─────────────────────────────────────────────────────────────
# Experiment A: Speed Sweep
# ─────────────────────────────────────────────────────────────

def run_exp_a(midi, audio_dev):
    """Speed sweep: AM frequency should track LFO frequency."""
    print("\n" + "=" * 70)
    print("EXPERIMENT A: LFO Speed Sweep")
    print("Speed = 0, 20, 44, 60, 80, 99 | PMD=0, AMD=0, Wave=Sine, Sync=ON")
    print("=" * 70)

    speeds = [0, 20, 44, 60, 80, 99]
    n_reps = 2
    dur = 10.0

    # LFO rate table (from sysex_params.py)
    _LFO_RATE_HZ = [
        0.062541, 0.125031, 0.187504, 0.249977, 0.312393, 0.374859, 0.437379, 0.499955,
        0.562581, 0.625260, 0.687995, 0.750788, 0.813642, 0.876560, 0.939545, 1.002600,
        1.065728, 1.128933, 1.192218, 1.255587, 1.319043, 1.382590, 1.446232, 1.509971,
        1.573811, 1.637757, 1.701811, 1.765978, 1.830262, 1.894666, 1.959194, 2.023850,
        2.088638, 2.153561, 2.218624, 2.283830, 2.349184, 2.414689, 2.480351, 2.546172,
        2.612156, 2.678308, 2.744632, 2.811133, 2.877814, 3.044681, 3.112192, 3.179888,
        3.247775, 3.315856, 3.384136, 3.452619, 3.521310, 3.590212, 3.659331, 3.728670,
        3.798234, 3.868028, 3.938056, 4.008322, 4.078831, 4.149587, 4.220596, 4.291862,
        4.363389, 4.435183, 4.507248, 4.579588, 4.652209, 4.725115, 4.798310, 4.871801,
        5.018656, 5.092915, 5.167480, 5.242356, 5.317548, 5.393061, 5.468900, 5.545069,
        5.621575, 5.698422, 5.775616, 5.853162, 5.931065, 6.009330, 6.087963, 6.166968,
        6.246352, 6.326118, 6.406273, 6.486822, 6.567769, 6.649121, 6.730882, 6.813058,
        6.895655, 6.978677, 7.062130, 7.146018,
    ]

    csv_path = os.path.join(OUTPUT_DIR, "lfo_exp_a_speed.csv")
    rows = []

    total = len(speeds) * n_reps
    idx = 0
    for speed in speeds:
        for rep in range(n_reps):
            idx += 1
            # Predicted LFO freq with N=6 and N=7
            rate = _LFO_RATE_HZ[min(speed, 98)]
            f_n6 = rate * 4437500000 * 6 / 2**32
            f_n7 = rate * 4437500000 * 7 / 2**32

            print(f"\n[{idx}/{total}] Speed={speed}  rep={rep+1}  "
                  f"(pred N6={f_n6:.2f}Hz N7={f_n7:.2f}Hz)")

            setup_voice(midi)
            configure_lfo(midi, speed=speed, pmd=0, amd=0, wave=4, sync=1)
            mono = record_audio(midi, audio_dev, note=61, dur=dur)
            kill_notes(midi)

            wav_path = os.path.join(OUTPUT_DIR, f"lfo_exp_a_speed{speed}_rep{rep}.wav")
            wavfile.write(wav_path, SR, (mono * 32767).astype(np.int16))

            result = measure_am(mono)
            print(f"  AM={result['am_depth']*100:.3f}%  AM_freq={result['am_freq']:.2f}Hz")

            rows.append({
                "speed": speed, "repeat": rep,
                "pred_n6": f"{f_n6:.3f}", "pred_n7": f"{f_n7:.3f}",
                "am_depth": f"{result['am_depth']:.8f}",
                "am_freq": f"{result['am_freq']:.4f}",
                "env_mean": f"{result['env_mean']:.8f}",
            })

    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {len(rows)} rows to {csv_path}")

    print("\n--- Summary ---")
    print(f"{'Speed':>6} {'PredN6':>8} {'PredN7':>8} {'AM%':>8} {'AM_freq':>10}")
    for r in rows:
        print(f"{r['speed']:>6} {float(r['pred_n6']):>8.2f} {float(r['pred_n7']):>8.2f} "
              f"{float(r['am_depth'])*100:>7.3f}% {float(r['am_freq']):>10.2f}")


# ─────────────────────────────────────────────────────────────
# Experiment B: PMD Test
# ─────────────────────────────────────────────────────────────

def run_exp_b(midi, audio_dev):
    """PMD test: AM depth should increase if LFO leaks through pitch modulation."""
    print("\n" + "=" * 70)
    print("EXPERIMENT B: PMD Test")
    print("PMD = 0, 10, 25, 50, 75, 99 | Speed=44, AMD=0, Wave=Sine, Sync=ON")
    print("=" * 70)

    pmds = [0, 10, 25, 50, 75, 99]
    dur = 10.0

    csv_path = os.path.join(OUTPUT_DIR, "lfo_exp_b_pmd.csv")
    rows = []

    for idx, pmd in enumerate(pmds):
        print(f"\n[{idx+1}/{len(pmds)}] PMD={pmd}")

        setup_voice(midi)
        configure_lfo(midi, speed=44, pmd=pmd, amd=0, wave=4, sync=1)
        mono = record_audio(midi, audio_dev, note=61, dur=dur)
        kill_notes(midi)

        wav_path = os.path.join(OUTPUT_DIR, f"lfo_exp_b_pmd{pmd}.wav")
        wavfile.write(wav_path, SR, (mono * 32767).astype(np.int16))

        result = measure_am(mono)
        print(f"  AM={result['am_depth']*100:.3f}%  AM_freq={result['am_freq']:.2f}Hz")

        rows.append({
            "pmd": pmd,
            "am_depth": f"{result['am_depth']:.8f}",
            "am_freq": f"{result['am_freq']:.4f}",
            "env_mean": f"{result['env_mean']:.8f}",
        })

    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {len(rows)} rows to {csv_path}")

    print("\n--- Summary ---")
    for r in rows:
        print(f"  PMD={r['pmd']:>3}: AM={float(r['am_depth'])*100:.3f}%  "
              f"AM_freq={float(r['am_freq']):.2f}Hz")


# ─────────────────────────────────────────────────────────────
# Experiment C: Waveform Test
# ─────────────────────────────────────────────────────────────

def run_exp_c(midi, audio_dev):
    """Waveform test: AM shape should follow LFO wave."""
    print("\n" + "=" * 70)
    print("EXPERIMENT C: LFO Waveform Test")
    print("Wave = Triangle, SawDown, SawUp, Square, Sine, S&Hold")
    print("Speed=44, PMD=0, AMD=0, Sync=ON")
    print("=" * 70)

    waves = [0, 1, 2, 3, 4, 5]
    dur = 10.0

    csv_path = os.path.join(OUTPUT_DIR, "lfo_exp_c_wave.csv")
    rows = []

    for idx, wave in enumerate(waves):
        wname = WAVE_NAMES.get(wave, str(wave))
        print(f"\n[{idx+1}/{len(waves)}] Wave={wave} ({wname})")

        setup_voice(midi)
        configure_lfo(midi, speed=44, pmd=0, amd=0, wave=wave, sync=1)
        mono = record_audio(midi, audio_dev, note=61, dur=dur)
        kill_notes(midi)

        wav_path = os.path.join(OUTPUT_DIR, f"lfo_exp_c_wave{wave}_{wname}.wav")
        wavfile.write(wav_path, SR, (mono * 32767).astype(np.int16))

        result = measure_am(mono)
        print(f"  AM={result['am_depth']*100:.3f}%  AM_freq={result['am_freq']:.2f}Hz")

        rows.append({
            "wave": wave, "wave_name": wname,
            "am_depth": f"{result['am_depth']:.8f}",
            "am_freq": f"{result['am_freq']:.4f}",
            "env_mean": f"{result['env_mean']:.8f}",
        })

    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {len(rows)} rows to {csv_path}")

    print("\n--- Summary ---")
    for r in rows:
        print(f"  {r['wave_name']:>10}: AM={float(r['am_depth'])*100:.3f}%  "
              f"AM_freq={float(r['am_freq']):.2f}Hz")


# ─────────────────────────────────────────────────────────────
# Experiment D: AMD Positive Control
# ─────────────────────────────────────────────────────────────

def run_exp_d(midi, audio_dev):
    """AMD positive control: AM depth should increase with AMD."""
    print("\n" + "=" * 70)
    print("EXPERIMENT D: AMD Positive Control")
    print("AMD = 0, 25, 50, 75, 99 | Speed=44, PMD=0, Wave=Sine, Sync=ON")
    print("=" * 70)

    amds = [0, 25, 50, 75, 99]
    dur = 10.0

    csv_path = os.path.join(OUTPUT_DIR, "lfo_exp_d_amd.csv")
    rows = []

    for idx, amd in enumerate(amds):
        print(f"\n[{idx+1}/{len(amds)}] AMD={amd}")

        setup_voice(midi)
        configure_lfo(midi, speed=44, pmd=0, amd=amd, wave=4, sync=1)
        mono = record_audio(midi, audio_dev, note=61, dur=dur)
        kill_notes(midi)

        wav_path = os.path.join(OUTPUT_DIR, f"lfo_exp_d_amd{amd}.wav")
        wavfile.write(wav_path, SR, (mono * 32767).astype(np.int16))

        result = measure_am(mono)
        print(f"  AM={result['am_depth']*100:.3f}%  AM_freq={result['am_freq']:.2f}Hz")

        rows.append({
            "amd": amd,
            "am_depth": f"{result['am_depth']:.8f}",
            "am_freq": f"{result['am_freq']:.4f}",
            "env_mean": f"{result['env_mean']:.8f}",
        })

    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {len(rows)} rows to {csv_path}")

    print("\n--- Summary ---")
    for r in rows:
        print(f"  AMD={r['amd']:>3}: AM={float(r['am_depth'])*100:.3f}%  "
              f"AM_freq={float(r['am_freq']):.2f}Hz")


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="FM-1 LFO Experiments")
    parser.add_argument("--phase", choices=["A", "B", "C", "D", "all"], default="all")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    midi, audio_dev = setup_hw()

    try:
        if args.phase in ("A", "all"):
            run_exp_a(midi, audio_dev)
        if args.phase in ("B", "all"):
            run_exp_b(midi, audio_dev)
        if args.phase in ("C", "all"):
            run_exp_c(midi, audio_dev)
        if args.phase in ("D", "all"):
            run_exp_d(midi, audio_dev)
    finally:
        kill_notes(midi)
        midi.close()

    print("\n" + "=" * 70)
    print("ALL LFO EXPERIMENTS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
