"""FM-1 AM (Amplitude Modulation) Experiments — 2026-07-08.

Experiments:
  A. Enhanced frequency sweep (500-15kHz, 100Hz spacing, 3 repeats, 10s/point)
  B. Output level dependence (OL=20/50/99 @ 8kHz)
  C. OP dependence (Algorithm 32, OP1-5 individually)
  D. Time stability (30s continuous recording @ 8kHz)

Usage:
    uv run python scripts/am_experiments.py [--phase A|B|C|D|all]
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
from scipy.optimize import curve_fit

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from vaver.audio.capture import AudioCapture
from vaver.audio.device import find_fm1_audio
from vaver.midi.port import MidiPort

SR = 44100
OUTPUT_DIR = "results/eg_calibration"

# OP6 base param offsets (DX7 convention)
# FM-1 OP bases: FM-1 screen OP(N) = DX7 OP(7-N)
# Spacing is 21 params per OP, but FM-1 layout differs from DX7
_OP6 = 105   # FM-1 screen OP6 = DX7 OP1
_OP5 = 84    # FM-1 screen OP5 = DX7 OP2
_OP4 = 63    # FM-1 screen OP4 = DX7 OP3
_OP3 = 42    # FM-1 screen OP3 = DX7 OP4
_OP2 = 21    # FM-1 screen OP2 = DX7 OP5
_OP1 = 0     # FM-1 screen OP1 = DX7 OP6

# FM-1 per-OP param offsets (NOT DX7 standard!)
_P = {"r1": 0, "r2": 1, "r3": 2, "r4": 3, "l1": 4, "l2": 5, "l3": 6, "l4": 7,
      "bp": 8, "ld": 9, "rd": 10, "lc": 11, "rc": 12, "rs": 13,
      "ams": 14, "kv": 15, "ol": 16, "fc": 18, "ff": 19, "dt": 20}

# OP base offsets for Algorithm 32 (serial chain: 1->2->3->4->5->6)
OP_BASES = {"OP1": _OP1, "OP2": _OP2, "OP3": _OP3, "OP4": _OP4, "OP5": _OP5, "OP6": _OP6}


def midi_note_freq(note: int) -> float:
    """MIDI note to frequency (A4=440Hz, note=69)."""
    return 440.0 * (2.0 ** ((note - 69) / 12.0))


def freq_to_note_fc_ff(target_hz: float):
    """Find best (note, fc, ff) for a target frequency.

    FM-1 formula: freq = note_freq * fc * (100 + ff) / 100
    We search over notes 48-84 (C3-C6) and fc 1-31.
    """
    best = None
    best_err = 1e9

    for note in range(48, 85):
        base = midi_note_freq(note)
        for fc in range(1, 32):
            # ff range 0-99 gives ratio 1.00-1.99
            # target = base * fc * (100+ff)/100
            # (100+ff) = target / (base * fc) * 100
            ratio = target_hz / (base * fc)
            if ratio < 1.0 or ratio > 2.0:
                continue
            ff = int(round((ratio - 1.0) * 100))
            ff = max(0, min(99, ff))
            actual = base * fc * (100 + ff) / 100.0
            err = abs(actual - target_hz)
            if err < best_err:
                best_err = err
                best = (note, fc, ff, actual)

    return best


def setup_hw():
    """Initialize MIDI and audio hardware."""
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
    """Send a single DX7 param with retry."""
    _midi_retry(midi.send_dx7_param, op_base + off, val)
    time.sleep(0.5)


def kill_notes(midi):
    """Silence all notes."""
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


def setup_voice_single_op(midi, op_name: str, fc: int, ff: int, ol: int = 99):
    """Setup voice with only one OP active (Algorithm 32).

    Algorithm 32: 1->2->3->4->5->6 (serial chain)
    To isolate OP N, set all OPs to same freq, OP N OutLevel=99, others=0.
    """
    kill_notes(midi)

    # Configure all OPs with same freq and instant envelope
    for name, base in OP_BASES.items():
        for off, val in [(_P["r1"], 99), (_P["l1"], 99), (_P["r2"], 0), (_P["l2"], 99),
                         (_P["r3"], 0), (_P["l3"], 99), (_P["r4"], 0), (_P["l4"], 0),
                         (_P["fc"], fc), (_P["ff"], ff)]:
            sp(midi, base, off, val)
        # Set OutLevel: active OP = ol, others = 0
        active_ol = ol if name == op_name else 0
        sp(midi, base, _P["ol"], active_ol)


def setup_voice_fc_ff(midi, fc: int, ff: int, ol: int = 99):
    """Setup voice with OP6 only, given FreqCoarse/FreqFine."""
    kill_notes(midi)
    for off, val in [(_P["r1"], 99), (_P["l1"], 99), (_P["r2"], 0), (_P["l2"], 99),
                     (_P["r3"], 0), (_P["l3"], 99), (_P["r4"], 0), (_P["l4"], 0),
                     (_P["ol"], ol), (_P["fc"], fc), (_P["ff"], ff)]:
        sp(midi, _OP6, off, val)


def record_audio(midi, audio_dev: Optional[int], note: int, dur: float) -> np.ndarray:
    """Record audio while playing a note. Returns mono float64 array."""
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


def measure_am(mono: np.ndarray, sr: int = SR) -> dict:
    """Measure AM characteristics from a mono recording.

    Returns dict with: carrier_freq, am_depth, am_freq, env_mean, env_std
    """
    n = len(mono)
    dur = n / sr
    # Adaptive trimming: skip 10% from start, 5% from end (min 0.1s each)
    skip_start = max(int(sr * 0.1), int(sr * min(1.0, dur * 0.1)))
    skip_end = max(int(sr * 0.05), int(sr * min(0.5, dur * 0.05)))
    seg = mono[skip_start:n - skip_end] if skip_end > 0 else mono[skip_start:]

    if len(seg) < sr * 0.1:
        seg = mono  # too short to trim

    # Hilbert envelope
    env = np.abs(hilbert(seg))
    env_mean = np.mean(env)
    env_std = np.std(env)
    am_depth = env_std / env_mean if env_mean > 1e-10 else 0.0

    # Carrier frequency via FFT
    N = len(seg)
    fft_mag = np.abs(np.fft.rfft(seg))
    freqs = np.fft.rfftfreq(N, 1.0 / sr)
    ci = np.argmax(fft_mag[1:]) + 1
    carrier = freqs[ci]

    # AM frequency: find dominant frequency in envelope spectrum
    env_detrend = env - np.mean(env)
    env_fft = np.abs(np.fft.rfft(env_detrend))
    env_freqs = np.fft.rfftfreq(len(env_detrend), 1.0 / sr)
    # Ignore DC and very low freq
    env_fft[0] = 0
    env_fft[env_freqs < 1.0] = 0
    am_freq_idx = np.argmax(env_fft)
    am_freq = env_freqs[am_freq_idx]

    return {
        "carrier": carrier,
        "am_depth": am_depth,
        "am_freq": am_freq,
        "env_mean": env_mean,
        "env_std": env_std,
    }


def am_model(f, fs):
    """Theoretical AM depth model: m(f) = (1 - cos(pi*f/fs)) / 2."""
    return (1 - np.cos(np.pi * f / fs)) / 2


# ─────────────────────────────────────────────────────────────
# Experiment A: Enhanced Frequency Sweep
# ─────────────────────────────────────────────────────────────

def run_exp_a(midi, audio_dev: int):
    """Enhanced frequency sweep: 500-15kHz, 100Hz spacing, 3 repeats, 10s/point."""
    print("\n" + "=" * 70)
    print("EXPERIMENT A: Enhanced Frequency Sweep")
    print("500-15kHz, 100Hz spacing, 3 repeats, 10s per point")
    print("=" * 70)

    # Generate frequency targets: 500, 600, 700, ..., 15000
    targets = list(range(500, 15001, 100))
    n_repeats = 3
    dur_per_point = 10.0  # seconds

    csv_path = os.path.join(OUTPUT_DIR, "am_exp_a_freq_sweep.csv")
    rows = []

    total_points = len(targets) * n_repeats
    t_start = time.time()

    for rep in range(n_repeats):
        print(f"\n--- Repeat {rep + 1}/{n_repeats} ---")
        for idx, target in enumerate(targets):
            point_num = rep * len(targets) + idx + 1
            elapsed = time.time() - t_start
            eta = elapsed / max(point_num, 1) * (total_points - point_num) if point_num > 1 else 0

            # Find best note/fc/ff
            note, fc, ff, actual_freq = freq_to_note_fc_ff(target)
            err_hz = actual_freq - target

            print(f"[{point_num}/{total_points}] Target={target}Hz  "
                  f"note={note} FC={fc} FF={ff}  actual={actual_freq:.1f}Hz  "
                  f"err={err_hz:+.1f}Hz  (ETA {eta / 60:.1f}min)")

            setup_voice_fc_ff(midi, fc, ff, ol=99)
            mono = record_audio(midi, audio_dev, note, dur_per_point)
            kill_notes(midi)

            # Measure AM
            result = measure_am(mono)
            print(f"  carrier={result['carrier']:.1f}Hz  AM={result['am_depth'] * 100:.3f}%  "
                  f"AM_freq={result['am_freq']:.2f}Hz")

            rows.append({
                "repeat": rep,
                "target": target,
                "note": note,
                "fc": fc,
                "ff": ff,
                "actual_freq": f"{actual_freq:.2f}",
                "carrier": f"{result['carrier']:.2f}",
                "am_depth": f"{result['am_depth']:.8f}",
                "am_freq": f"{result['am_freq']:.4f}",
                "env_mean": f"{result['env_mean']:.8f}",
                "env_std": f"{result['env_std']:.8f}",
            })

            # Save incrementally
            with open(csv_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=rows[0].keys())
                w.writeheader()
                w.writerows(rows)

    print(f"\nSaved {len(rows)} rows to {csv_path}")

    # Fit model
    freqs_m = np.array([float(r["carrier"]) for r in rows])
    am_m = np.array([float(r["am_depth"]) for r in rows])

    try:
        popt, pcov = curve_fit(am_model, freqs_m, am_m, p0=[53310], bounds=(40000, 70000))
        fs = popt[0]
        fs_err = np.sqrt(pcov[0][0])
        am_pred = am_model(freqs_m, fs)
        ss_res = np.sum((am_m - am_pred) ** 2)
        ss_tot = np.sum((am_m - np.mean(am_m)) ** 2)
        r2 = 1 - ss_res / ss_tot

        print(f"\n{'=' * 60}")
        print(f"Fitted fs = {fs:.1f} +/- {fs_err:.1f} Hz")
        print(f"R^2 = {r2:.8f}")
        print(f"{'=' * 60}")
    except Exception as e:
        print(f"\nFit failed: {e}")


# ─────────────────────────────────────────────────────────────
# Experiment B: Output Level Dependence
# ─────────────────────────────────────────────────────────────

def run_exp_b(midi, audio_dev: int):
    """Output level dependence: OL=20/50/99 @ 8kHz."""
    print("\n" + "=" * 70)
    print("EXPERIMENT B: Output Level Dependence @ 8kHz")
    print("OL = 20, 50, 99  |  3 repeats each  |  10s per recording")
    print("=" * 70)

    # 8kHz: note=61, FC=26, FF=11 → ~7999.8 Hz
    note, fc, ff = 61, 26, 11
    ol_values = [20, 50, 99]
    n_repeats = 3
    dur = 10.0

    csv_path = os.path.join(OUTPUT_DIR, "am_exp_b_outlevel.csv")
    rows = []

    total = len(ol_values) * n_repeats
    t_start = time.time()

    for ol in ol_values:
        for rep in range(n_repeats):
            idx = ol_values.index(ol) * n_repeats + rep + 1
            elapsed = time.time() - t_start
            eta = elapsed / max(idx, 1) * (total - idx) if idx > 1 else 0

            print(f"\n[{idx}/{total}] OL={ol}  repeat={rep + 1}  (ETA {eta / 60:.1f}min)")

            setup_voice_fc_ff(midi, fc, ff, ol=ol)
            mono = record_audio(midi, audio_dev, note, dur)
            kill_notes(midi)

            # Save WAV for inspection
            wav_path = os.path.join(OUTPUT_DIR, f"am_exp_b_ol{ol}_rep{rep}.wav")
            wavfile.write(wav_path, SR, (mono * 32767).astype(np.int16))
            print(f"  Saved: {wav_path}")

            result = measure_am(mono)
            print(f"  carrier={result['carrier']:.1f}Hz  AM={result['am_depth'] * 100:.3f}%  "
                  f"AM_freq={result['am_freq']:.2f}Hz")

            rows.append({
                "ol": ol,
                "repeat": rep,
                "carrier": f"{result['carrier']:.2f}",
                "am_depth": f"{result['am_depth']:.8f}",
                "am_freq": f"{result['am_freq']:.4f}",
                "env_mean": f"{result['env_mean']:.8f}",
                "env_std": f"{result['env_std']:.8f}",
            })

    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    print(f"\nSaved {len(rows)} rows to {csv_path}")

    # Summary
    print("\n--- Summary ---")
    for ol in ol_values:
        ol_rows = [r for r in rows if r["ol"] == ol]
        ams = [float(r["am_depth"]) for r in ol_rows]
        print(f"  OL={ol}: AM depth = {np.mean(ams) * 100:.3f}% ± {np.std(ams) * 100:.3f}%")


# ─────────────────────────────────────────────────────────────
# Experiment C: OP Dependence
# ─────────────────────────────────────────────────────────────

def run_exp_c(midi, audio_dev: int):
    """OP dependence: Algorithm 32, OP1-5 individually, OP6 as baseline."""
    print("\n" + "=" * 70)
    print("EXPERIMENT C: OP Dependence (Algorithm 32)")
    print("OP1-6 individually @ 8kHz  |  3 repeats each  |  10s per recording")
    print("=" * 70)

    # 8kHz: FC=8, FF=0, note=73 (C5, 523.25Hz) → 523.25 * 8 * 1.00 = 4186 Hz... not 8kHz
    # Let's recalculate: 8000 Hz
    # With FC=8: base_freq = 8000 / 8 = 1000 Hz → note around 83 (B5=987Hz) or 84 (C6=1046Hz)
    # With FC=16: base_freq = 8000 / 16 = 500 Hz → note around 67 (G4=392Hz)... no
    # Actually: 8000 Hz = note_freq * FC * (100+FF)/100
    # Try FC=15, FF=0: base = 8000/15 = 533.3 Hz → note=71 (B4=493.9) or 72 (C5=523.3)
    # Try FC=10, FF=60: base * 10 * 1.6 = 8000 → base = 500 Hz → note=67 (G4=392Hz)... no
    # Let's just use the same params as 128 SINE: FC=8, FF=0, and pick note for 8kHz
    # 8000 / 8 = 1000 Hz → note=83 (B5=987.8Hz) or 84 (C6=1046.5Hz)
    # With FF: 1000 * (100+ff)/100 = 1000 → ff=0 for 1000Hz
    # But 987.8 * 8 = 7902.4 Hz (close to 8kHz)
    # 1046.5 * 8 = 8372 Hz (too high)
    # Let's use note=83 (B5), FC=8, FF=2 → 987.8 * 8 * 1.02 = 8060 Hz (close enough)

    # Actually, let's find exact params for 8kHz
    note, fc, ff, actual = freq_to_note_fc_ff(8000.0)
    print(f"8kHz params: note={note} FC={fc} FF={ff} actual={actual:.1f}Hz")

    op_names = ["OP1", "OP2", "OP3", "OP4", "OP5", "OP6"]
    n_repeats = 3
    dur = 10.0

    csv_path = os.path.join(OUTPUT_DIR, "am_exp_c_op_dependence.csv")
    rows = []

    total = len(op_names) * n_repeats
    t_start = time.time()

    for op_name in op_names:
        for rep in range(n_repeats):
            idx = op_names.index(op_name) * n_repeats + rep + 1
            elapsed = time.time() - t_start
            eta = elapsed / max(idx, 1) * (total - idx) if idx > 1 else 0

            print(f"\n[{idx}/{total}] {op_name}  repeat={rep + 1}  (ETA {eta / 60:.1f}min)")

            setup_voice_single_op(midi, op_name, fc, ff, ol=99)
            mono = record_audio(midi, audio_dev, note, dur)
            kill_notes(midi)

            result = measure_am(mono)
            print(f"  carrier={result['carrier']:.1f}Hz  AM={result['am_depth'] * 100:.3f}%  "
                  f"AM_freq={result['am_freq']:.2f}Hz")

            rows.append({
                "op": op_name,
                "repeat": rep,
                "carrier": f"{result['carrier']:.2f}",
                "am_depth": f"{result['am_depth']:.8f}",
                "am_freq": f"{result['am_freq']:.4f}",
                "env_mean": f"{result['env_mean']:.8f}",
                "env_std": f"{result['env_std']:.8f}",
            })

    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    print(f"\nSaved {len(rows)} rows to {csv_path}")

    # Summary
    print("\n--- Summary ---")
    for op_name in op_names:
        op_rows = [r for r in rows if r["op"] == op_name]
        ams = [float(r["am_depth"]) for r in op_rows]
        print(f"  {op_name}: AM depth = {np.mean(ams) * 100:.3f}% ± {np.std(ams) * 100:.3f}%")


# ─────────────────────────────────────────────────────────────
# Experiment D: Time Stability
# ─────────────────────────────────────────────────────────────

def run_exp_d(midi, audio_dev: int):
    """Time stability: 30s continuous recording @ 8kHz."""
    print("\n" + "=" * 70)
    print("EXPERIMENT D: Time Stability @ 8kHz")
    print("30s continuous recording, analyze AM in 1s windows")
    print("=" * 70)

    # 8kHz params
    note, fc, ff, actual = freq_to_note_fc_ff(8000.0)
    print(f"8kHz params: note={note} FC={fc} FF={ff} actual={actual:.1f}Hz")

    dur = 30.0
    window_sec = 1.0  # analyze in 1-second windows

    wav_path = os.path.join(OUTPUT_DIR, "am_exp_d_time_stability.wav")
    csv_path = os.path.join(OUTPUT_DIR, "am_exp_d_time_stability.csv")

    print(f"\nRecording {dur}s...")
    setup_voice_fc_ff(midi, fc, ff, ol=99)
    mono = record_audio(midi, audio_dev, note, dur)
    kill_notes(midi)

    # Save WAV
    wavfile.write(wav_path, SR, (mono * 32767).astype(np.int16))
    print(f"Saved WAV to {wav_path}")

    # Analyze in windows
    rows = []
    win_samples = int(SR * window_sec)
    n_windows = len(mono) // win_samples

    print(f"\nAnalyzing in {window_sec}s windows ({n_windows} windows):")
    print(f"{'Window':>8} {'Time(s)':>8} {'Carrier':>10} {'AM%':>8} {'AM_Freq':>10} {'Env_Mean':>10}")

    for i in range(n_windows):
        start = i * win_samples
        end = start + win_samples
        win = mono[start:end]

        result = measure_am(win)
        t_sec = (i + 0.5) * window_sec

        print(f"{i:>8} {t_sec:>8.1f} {result['carrier']:>10.1f} "
              f"{result['am_depth'] * 100:>7.3f}% {result['am_freq']:>10.2f} "
              f"{result['env_mean']:>10.6f}")

        rows.append({
            "window": i,
            "time_sec": f"{t_sec:.1f}",
            "carrier": f"{result['carrier']:.2f}",
            "am_depth": f"{result['am_depth']:.8f}",
            "am_freq": f"{result['am_freq']:.4f}",
            "env_mean": f"{result['env_mean']:.8f}",
            "env_std": f"{result['env_std']:.8f}",
        })

    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    print(f"\nSaved {len(rows)} rows to {csv_path}")

    # Summary
    ams = [float(r["am_depth"]) for r in rows]
    print(f"\n--- Summary ---")
    print(f"  AM depth: mean={np.mean(ams) * 100:.3f}%, std={np.std(ams) * 100:.3f}%")
    print(f"  AM depth: min={np.min(ams) * 100:.3f}%, max={np.max(ams) * 100:.3f}%")
    print(f"  Coefficient of variation: {np.std(ams) / np.mean(ams) * 100:.1f}%")


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="FM-1 AM Experiments")
    parser.add_argument("--phase", choices=["A", "B", "C", "D", "all"], default="all",
                        help="Which experiment to run (default: all)")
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
    print("ALL EXPERIMENTS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
