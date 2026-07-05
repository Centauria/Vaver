"""FM-1 Envelope Generator calibration — hardware measurement.

Measures OP6 envelope parameters on FM-1 hardware with proper methodology.

Phases:
  outlevel  — OutLevel amplitude mapping (OL=0-99)
  r1        — R1 attack time (10-90% rise time, ms)
  l1        — L1 attack peak amplitude
  l2        — L2 decay1 target amplitude
  l3        — L3 decay2 target amplitude
  l4        — L4 release target amplitude
  r2        — R2 decay1 time to 50% target
  r3        — R3 decay2 time to 50% target
  r4        — R4 release time to 10% reference
  update    — Generate envelope_data.py from CSV data (with curve fitting)
  validate  — Cross-check fitted model vs hardware recordings
  all       — Run all measurement phases (outlevel → r4)

Usage:
  uv run python scripts/calibrate_eg.py --phase outlevel
  uv run python scripts/calibrate_eg.py --phase all
  uv run python scripts/calibrate_eg.py --phase update
  uv run python scripts/calibrate_eg.py --phase validate
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

# Lazy imports — only loaded when hardware is needed
_AudioCapture = None
_find_fm1_audio = None
_MidiPort = None


def _init_hardware():
    global _AudioCapture, _find_fm1_audio, _MidiPort
    if _AudioCapture is None:
        from vaver.audio.capture import AudioCapture as AC
        from vaver.audio.device import find_fm1_audio as ffa
        from vaver.midi.port import MidiPort as MP

        _AudioCapture = AC
        _find_fm1_audio = ffa
        _MidiPort = MP


# ── Constants ───────────────────────────────────────────────────────────────

# OP6 = screen OP6 = DX7 OP1, base=105
_OP6 = 105
_P = {  # param offsets relative to _OP6
    "r1": 0, "r2": 1, "r3": 2, "r4": 3,
    "l1": 4, "l2": 5, "l3": 6, "l4": 7,
    "ol": 16,
}

SR = 44100
NOTE = 60       # C4
VELOCITY = 100
OUTPUT_DIR = "results/eg_calibration"

# ── CLI ─────────────────────────────────────────────────────────────────────

PHASES = [
    "outlevel", "r1", "levels", "r2", "r3", "r4",
    "update", "validate", "all",
]


def parse_args():
    p = argparse.ArgumentParser(description="FM-1 EG calibration")
    p.add_argument(
        "--phase", required=True, choices=PHASES,
        help="Which phase to run (or 'all' for measurement phases)",
    )
    p.add_argument("--midi-device", "-m", default=None)
    p.add_argument("--audio-device", "-a", default=None, type=int)
    p.add_argument("--dry-run", action="store_true",
                   help="Print sweep plan without recording")
    return p.parse_args()


# ── Shared utilities ────────────────────────────────────────────────────────


def _midi_retry(fn, *args, retries=3, **kwargs):
    """Retry MIDI call on Windows MMSystem error."""
    for attempt in range(retries):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            if "MidiOut" in str(e) or "sendMessage" in str(e):
                if attempt < retries - 1:
                    time.sleep(0.5)
                    continue
            raise


def sp(midi, param_offset, value, delay=0.30):
    """Send one DX7 param for OP6."""
    _midi_retry(midi.send_dx7_param, _OP6 + param_offset, value)
    time.sleep(delay)


def kill_notes(midi):
    """Kill hanging notes via preset switch."""
    _midi_retry(midi.send_pc, 0)
    time.sleep(0.8)
    _midi_retry(midi.send_pc, 127)
    time.sleep(2.5)


def send_params(midi, params, delay=0.30):
    """Send a dict of {offset: value} for OP6."""
    for offset, value in params.items():
        sp(midi, offset, value, delay)


def record(midi, cap, duration, note_off_time=None):
    """Record audio. Returns frames (int16 ndarray)."""
    cap.start()
    time.sleep(0.05)
    _midi_retry(midi.send_note_on, NOTE, VELOCITY)

    if note_off_time is not None:
        time.sleep(note_off_time)
        _midi_retry(midi.send_note_off, NOTE)
        time.sleep(max(0, duration - note_off_time - 0.05))
    else:
        time.sleep(duration - 0.05)

    time.sleep(0.1)
    frames = cap.stop()
    # Ensure note-off after capture stops (avoids MIDI contention)
    try:
        _midi_retry(midi.send_note_off, NOTE)
    except Exception:
        pass  # best-effort cleanup
    return frames


def to_mono_f64(frames):
    """Convert int16 stereo frames to mono float64 in [-1, 1]."""
    mono = frames.astype(np.float64).mean(axis=1)
    return mono / 32768.0


def smooth_envelope(mono, win_samples=256):
    """Rectify + moving-average smooth."""
    env = np.abs(mono)
    if win_samples > 1:
        kernel = np.ones(win_samples) / win_samples
        env = np.convolve(env, kernel, mode="same")
    return env


def rms_window(frames, t_start, t_end):
    """RMS of mono float64 in time window [t_start, t_end] seconds."""
    mono = to_mono_f64(frames)
    a = max(0, int(SR * t_start))
    b = min(len(mono), int(SR * t_end))
    if b <= a:
        return 0.0
    return float(np.sqrt(np.mean(mono[a:b] ** 2)))


def peak_amplitude(frames):
    mono = to_mono_f64(frames)
    return float(np.max(np.abs(mono)))


def save_wav(cap, frames, filename):
    path = os.path.join(OUTPUT_DIR, filename)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    cap.save(path=path, frames=frames)
    return path


def write_csv(filename, fieldnames, rows):
    path = os.path.join(OUTPUT_DIR, filename)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"  Saved: {path}")


# ── Envelope analysis helpers ───────────────────────────────────────────────


def find_peak(mono_smooth, max_time_s=0.2):
    """Find peak value and position in the first max_time_s seconds."""
    end = min(int(SR * max_time_s), len(mono_smooth))
    if end == 0:
        return 0.0, 0
    peak_idx = int(np.argmax(mono_smooth[:end]))
    return float(mono_smooth[peak_idx]), peak_idx


def find_rise_time_10_90(frames, max_time_s=1.0):
    """Find 10%-90% rise time in seconds. Returns (rise_s, peak_val)."""
    mono = to_mono_f64(frames)
    env = smooth_envelope(mono, win_samples=128)
    end = min(int(SR * max_time_s), len(env))
    peak_val = float(np.max(env[:end]))
    if peak_val < 1e-5:
        return None, peak_val
    ten = peak_val * 0.1
    ninety = peak_val * 0.9
    above_ten = np.where(env[:end] > ten)[0]
    above_ninety = np.where(env[:end] > ninety)[0]
    if len(above_ten) == 0 or len(above_ninety) == 0:
        return None, peak_val
    rise_samples = above_ninety[0] - above_ten[0]
    return rise_samples / SR, peak_val


def find_time_to_ratio(frames, target_ratio, peak_max_time=0.3,
                       search_max_time=None, note_off_time=None):
    """Find time from peak (or note-off) until envelope drops below
    target_ratio * reference. Returns time in seconds, or None."""
    mono = to_mono_f64(frames)
    env = smooth_envelope(mono, win_samples=128)

    if note_off_time is not None:
        # Release: reference = mean envelope just before note-off
        noff_idx = int(SR * (0.05 + note_off_time))
        ref_start = max(0, noff_idx - 200)
        ref_val = float(np.mean(env[ref_start:noff_idx]))
        search_start = noff_idx + 64  # skip transition artifact
        search_end = (len(env) if search_max_time is None
                      else min(len(env), noff_idx + int(SR * search_max_time)))
    else:
        # Decay: reference = peak
        end = min(int(SR * peak_max_time), len(env))
        peak_idx = int(np.argmax(env[:end]))
        ref_val = float(env[peak_idx])
        search_start = peak_idx
        search_end = (len(env) if search_max_time is None
                      else min(len(env), peak_idx + int(SR * search_max_time)))

    if ref_val < 1e-6:
        return None

    target = ref_val * target_ratio
    segment = env[search_start:search_end]
    below = np.where(segment < target)[0]
    if len(below) == 0:
        return None
    return below[0] / SR


# ── Phase 1: OutLevel ──────────────────────────────────────────────────────


def phase_outlevel(midi, cap, dry_run=False):
    """Measure peak amplitude vs OutLevel (0-99) with L1=99 sustain."""
    ol_values = list(range(0, 100, 5)) + [99]
    ol_values = sorted(set(ol_values))

    if dry_run:
        print(f"Phase outlevel: {len(ol_values)} values: {ol_values}")
        print(f"  Config: R1=99 L1=99 R2=0 L2=99 (sustain at L1)")
        return

    results = []
    total = len(ol_values)
    for i, ol in enumerate(ol_values):
        kill_notes(midi)
        send_params(midi, {
            _P["r1"]: 99, _P["l1"]: 99,
            _P["r2"]: 0,  _P["l2"]: 99,  # R2=0 → very slow decay (sustain)
            _P["ol"]: ol,
        })
        frames = record(midi, cap, duration=2.0, note_off_time=1.5)
        rms = rms_window(frames, 0.5, 1.2)
        peak = peak_amplitude(frames)
        save_wav(cap, frames, f"ol_{ol:02d}.wav")
        results.append({"ol": ol, "rms": f"{rms:.8f}", "peak": f"{peak:.8f}"})
        print(f"  [{i+1}/{total}] OL={ol:2d}  RMS={rms:.6f}  peak={peak:.4f}")

    write_csv("outlevel.csv", ["ol", "rms", "peak"], results)


# ── Phase 2: R1 Attack Time ────────────────────────────────────────────────


def phase_r1(midi, cap, dry_run=False):
    """Measure R1 10-90% rise time (ms) for R1=10-99.

    Uses R2=0, L2=99 so envelope sustains after attack — avoids peak clipping
    from instant decay that would truncate the attack before it peaks.
    """
    r1_values = list(range(10, 100, 5)) + [99]
    r1_values = sorted(set(r1_values))

    if dry_run:
        print(f"Phase r1: {len(r1_values)} values: {r1_values}")
        print(f"  Config: R1=X L1=99 R2=0 L2=99 (sustain after attack, no clipping)")
        return

    results = []
    total = len(r1_values)
    for i, r1 in enumerate(r1_values):
        kill_notes(midi)
        send_params(midi, {
            _P["r1"]: r1,  _P["l1"]: 99,
            _P["r2"]: 0,   _P["l2"]: 99,  # R2=0, L2=99 → sustain, no clipping
            _P["r3"]: 0,   _P["l3"]: 99,
            _P["r4"]: 0,   _P["l4"]: 0,
            _P["ol"]: 99,
        })
        # Long recording for slow R1 values
        duration = 6.0 if r1 <= 30 else 2.0
        frames = record(midi, cap, duration=duration, note_off_time=duration - 0.5)
        rise, peak = find_rise_time_10_90(frames, max_time_s=duration - 1.0)
        rise_ms = rise * 1000 if rise is not None else 9999.0
        save_wav(cap, frames, f"r1_{r1:02d}.wav")
        results.append({"r1": r1, "rise_ms": f"{rise_ms:.2f}", "peak": f"{peak:.6f}"})
        print(f"  [{i+1}/{total}] R1={r1:2d}  rise={rise_ms:.1f}ms  peak={peak:.4f}")

    write_csv("r1.csv", ["r1", "rise_ms", "peak"], results)


# ── Phase 3: Unified Level → Amplitude ────────────────────────────────────


def phase_levels(midi, cap, dry_run=False):
    """Measure unified level→amplitude mapping.

    All four DX7 level parameters (L1-L4) share the same 0-99→amplitude scale.
    Config: L1=L2=L3=X, R1=99, R2=R3=R4=0, L4=0, OL=99
    Attack to X instantly, then hold forever (R2/R3/R4=0 = no movement).
    """
    level_vals = list(range(0, 100, 5)) + [99]
    level_vals = sorted(set(level_vals))

    if dry_run:
        print(f"Phase levels: {len(level_vals)} values: {level_vals}")
        print(f"  Config: L1=L2=L3=X, R1=99, R2=R3=R4=0, OL=99")
        print(f"  Measure: RMS at 0.10-0.50s (sustained at level X)")
        return

    results = []
    total = len(level_vals)
    for i, lv in enumerate(level_vals):
        kill_notes(midi)
        send_params(midi, {
            _P["r1"]: 99, _P["l1"]: lv,
            _P["r2"]: 0,  _P["l2"]: lv,
            _P["r3"]: 0,  _P["l3"]: lv,
            _P["r4"]: 0,  _P["l4"]: 0,
            _P["ol"]: 99,
        })
        frames = record(midi, cap, duration=1.5, note_off_time=1.0)
        val = rms_window(frames, 0.10, 0.50)
        save_wav(cap, frames, f"level_{lv:02d}.wav")
        results.append({"level": lv, "amplitude": f"{val:.8f}"})
        print(f"  [{i+1}/{total}] L={lv:2d}  amp={val:.6f}")

    write_csv("levels.csv", ["level", "amplitude"], results)


# ── Phase 7: R2 Decay1 Time ────────────────────────────────────────────────


def phase_r2(midi, cap, dry_run=False):
    """Measure time for envelope to decay from L1 peak to 50% of peak.

    Config: R1=99 L1=99 R2=X L2=50 OL=99
    R2=X controls decay speed. Target = 50% of L1 peak.
    """
    r2_values = list(range(0, 100, 5)) + [99]
    r2_values = sorted(set(r2_values))

    if dry_run:
        print(f"Phase r2: {len(r2_values)} values: {r2_values}")
        print(f"  Config: R1=99 L1=99 L2=50 OL=99")
        print(f"  Measure: time from peak to 50% of peak")
        return

    results = []
    total = len(r2_values)
    for i, r2 in enumerate(r2_values):
        kill_notes(midi)
        send_params(midi, {
            _P["r1"]: 99, _P["l1"]: 99,
            _P["r2"]: r2,  _P["l2"]: 50,
            _P["r3"]: 99,  _P["l3"]: 0,
            _P["r4"]: 99,  _P["l4"]: 0,
            _P["ol"]: 99,
        })
        duration = 6.0 if r2 <= 30 else 2.5
        frames = record(midi, cap, duration=duration,
                        note_off_time=duration - 0.5)
        t = find_time_to_ratio(frames, 0.5, peak_max_time=0.3,
                               search_max_time=duration - 1.0)
        t_ms = t * 1000 if t is not None else 9999.0
        save_wav(cap, frames, f"r2_{r2:02d}.wav")
        results.append({"r2": r2, "t_to_half_ms": f"{t_ms:.2f}"})
        print(f"  [{i+1}/{total}] R2={r2:2d}  t_to_50%={t_ms:.1f}ms")

    write_csv("r2.csv", ["r2", "t_to_half_ms"], results)


# ── Phase 8: R3 Decay2 Time ────────────────────────────────────────────────


def phase_r3(midi, cap, dry_run=False):
    """Measure time for envelope to decay from L2 to 50% of peak.

    Config: R1=99 L1=99 R2=99 L2=99 R3=X L3=50 OL=99
    R2=99 → instant decay to L2=99 (same as L1).
    R3=X controls decay2 speed. Target = 50% of peak.
    """
    r3_values = list(range(0, 100, 5)) + [99]
    r3_values = sorted(set(r3_values))

    if dry_run:
        print(f"Phase r3: {len(r3_values)} values: {r3_values}")
        print(f"  Config: R1=99 L1=99 R2=99 L2=99 L3=50 OL=99")
        print(f"  Measure: time from peak to 50% of peak")
        return

    results = []
    total = len(r3_values)
    for i, r3 in enumerate(r3_values):
        kill_notes(midi)
        send_params(midi, {
            _P["r1"]: 99, _P["l1"]: 99,
            _P["r2"]: 99, _P["l2"]: 99,
            _P["r3"]: r3,  _P["l3"]: 50,
            _P["r4"]: 99,  _P["l4"]: 0,
            _P["ol"]: 99,
        })
        duration = 6.0 if r3 <= 30 else 2.5
        frames = record(midi, cap, duration=duration,
                        note_off_time=duration - 0.5)
        t = find_time_to_ratio(frames, 0.5, peak_max_time=0.3,
                               search_max_time=duration - 1.0)
        t_ms = t * 1000 if t is not None else 9999.0
        save_wav(cap, frames, f"r3_{r3:02d}.wav")
        results.append({"r3": r3, "t_to_half_ms": f"{t_ms:.2f}"})
        print(f"  [{i+1}/{total}] R3={r3:2d}  t_to_50%={t_ms:.1f}ms")

    write_csv("r3.csv", ["r3", "t_to_half_ms"], results)


# ── Phase 9: R4 Release Time ───────────────────────────────────────────────


def phase_r4(midi, cap, dry_run=False):
    """Measure R4 release time (time from note-off to 10% of sustain level).

    Config: R1=99 L1=99 R2=0 L2=99 R4=X OL=99
    R2=0 → very slow decay (effectively sustain at L1).
    After note-off, R4 controls release speed.
    """
    r4_values = list(range(0, 100, 5)) + [99]
    r4_values = sorted(set(r4_values))

    if dry_run:
        print(f"Phase r4: {len(r4_values)} values: {r4_values}")
        print(f"  Config: R1=99 L1=99 R2=0 L2=99 OL=99")
        print(f"  Measure: time from note-off to 10% of sustain")
        return

    results = []
    total = len(r4_values)
    for i, r4 in enumerate(r4_values):
        kill_notes(midi)
        send_params(midi, {
            _P["r1"]: 99, _P["l1"]: 99,
            _P["r2"]: 0,  _P["l2"]: 99,  # sustain at L1
            _P["r4"]: r4,
            _P["ol"]: 99,
        })
        note_off_t = 1.5
        release_window = 5.0 if r4 <= 30 else 2.0
        total_dur = note_off_t + release_window
        frames = record(midi, cap, duration=total_dur, note_off_time=note_off_t)
        t = find_time_to_ratio(frames, 0.1, note_off_time=note_off_t,
                               search_max_time=release_window)
        t_s = t if t is not None else 999.0
        save_wav(cap, frames, f"r4_{r4:02d}.wav")
        results.append({"r4": r4, "t_to_10pct_s": f"{t_s:.4f}"})
        print(f"  [{i+1}/{total}] R4={r4:2d}  t_to_10%={t_s:.3f}s")

    write_csv("r4.csv", ["r4", "t_to_10pct_s"], results)


# ── Phase 10: Update envelope_data.py ──────────────────────────────────────


def _fit_level_curve(data_points):
    """Fit level → amplitude mapping using dB-linear model.

    Model: amp = amp_ref * 10^((L - 99) * slope)
    where amp_ref = amplitude at L=99, slope = dB per level step / 20.

    Returns (amp_ref, slope) coefficients.
    """
    xs = np.array([d[0] for d in data_points], dtype=np.float64)
    ys = np.array([d[1] for d in data_points], dtype=np.float64)

    # Filter: require L >= 20 and amp > 0.001 to avoid noise floor
    mask = (xs >= 20) & (ys > 0.001)
    xs_f, ys_f = xs[mask], ys[mask]
    if len(xs_f) < 3:
        # Fallback: use max amplitude as reference
        return float(np.max(ys)), 0.037

    # Fit: log10(amp) = log10(amp_ref) + (L - 99) * slope
    # Let c = log10(amp_ref) - 99 * slope
    # Then: log10(amp) = c + slope * L
    log_ys = np.log10(np.maximum(ys_f, 1e-10))
    coeffs = np.polyfit(xs_f, log_ys, 1)
    slope = coeffs[0]          # dB/20 per level
    c = coeffs[1]
    amp_ref = 10 ** (c + 99 * slope)
    return amp_ref, slope


def _fit_rate_exp(data_points):
    """Fit rate → time mapping: time_ms = a * exp(-b * R) + c.

    Returns (a, b, c) coefficients.
    """
    xs = np.array([d[0] for d in data_points], dtype=np.float64)
    ys = np.array([d[1] for d in data_points], dtype=np.float64)

    # Filter out 9999 sentinel values
    mask = ys < 9000
    xs, ys = xs[mask], ys[mask]
    if len(xs) < 4:
        return 5000.0, 0.05, 2.0  # fallback

    # Use log-linear fit: log(time - c) = log(a) - b * R
    # Estimate c as the minimum observed time
    c_est = max(0.5, np.min(ys) * 0.5)
    adj = np.maximum(ys - c_est, 0.1)
    log_adj = np.log(adj)
    coeffs = np.polyfit(xs, log_adj, 1)
    b = -coeffs[0]
    a = np.exp(coeffs[1])
    return a, b, c_est


def _enforce_monotonic_decreasing(values):
    """Enforce monotonically decreasing behavior (for rate data)."""
    result = list(values)
    for i in range(1, len(result)):
        if result[i] > result[i - 1]:
            result[i] = result[i - 1]
    return result


def phase_update(dry_run=False):
    """Read calibration CSVs, fit curves, and rewrite envelope_data.py."""
    if dry_run:
        print("Phase update: Read CSVs → fit curves → rewrite envelope_data.py")
        return

    # Try new CSVs first, fall back to old envelope_calibration.csv
    data = {}
    for name in ["outlevel", "levels", "r1", "r2", "r3", "r4"]:
        path = os.path.join(OUTPUT_DIR, f"{name}.csv")
        if os.path.exists(path):
            with open(path, "r") as fh:
                rows = list(csv.DictReader(fh))
            data[name] = rows
            print(f"  Loaded {name}.csv: {len(rows)} rows")
        else:
            print(f"  SKIP {name}.csv: not found")

    # Also try loading old envelope_calibration.csv as fallback
    old_csv = os.path.join(OUTPUT_DIR, "..", "envelope_calibration.csv")
    old_csv = os.path.normpath(old_csv)
    old_data = {}
    if os.path.exists(old_csv):
        with open(old_csv, "r") as fh:
            for row in csv.DictReader(fh):
                param = row["param"]
                if param not in old_data:
                    old_data[param] = []
                old_data[param].append(row)
        print(f"  Loaded old envelope_calibration.csv: {len(old_data)} params")

    # ── Build fitted tables ──

    lines = [
        '"""Hardware calibration data for DX7 envelope parameters.',
        "",
        "Measured from FM-1 hardware (preset 128 SINE, OP6) with:",
        "  scripts/calibrate_eg.py --phase all",
        "",
        "Models:",
        "  Level: amp = amp_ref * 10^((L-99) * slope)  (dB-linear)",
        "  Rate:  time_ms = a * exp(-b * R) + c  (exponential decay)",
        '"""',
        "import math",
        "",
        "",
    ]

    # ── OutLevel ──
    if "outlevel" in data:
        lines.append("# ---- OutLevel amplitude mapping ----")
        lines.append("# OL value → peak amplitude (float, normalized to [-1,1])")
        lines.append("OUTLEVEL_TABLE = [")
        for r in data["outlevel"]:
            lines.append(f"    ({r['ol']}, {float(r['peak']):.8f}),")
        lines.append("]")
        lines.append("")

    # ── R1 Attack ──
    r1_data = None
    if "r1" in data and len(data["r1"]) >= 3:
        r1_data = [(int(r["r1"]), float(r["rise_ms"])) for r in data["r1"]]
    elif "R1" in old_data:
        r1_data = [(int(r["value"]), float(r["time_or_amplitude"]))
                    for r in old_data["R1"]
                    if float(r["time_or_amplitude"]) < 9000]

    if r1_data:
        r1_data.sort(key=lambda x: x[0])
        # Enforce monotonic decreasing (higher R → faster attack → shorter time)
        vals = _enforce_monotonic_decreasing([d[1] for d in r1_data])
        r1_data = [(r1_data[i][0], vals[i]) for i in range(len(r1_data))]

        a, b, c = _fit_rate_exp(r1_data)
        lines.extend([
            "# ---- R1 Attack time ----",
            f"# Fitted: time_ms = {a:.2f} * exp(-{b:.5f} * R) + {c:.2f}",
            f"# R1_ATTACK_A = {a:.4f}",
            f"# R1_ATTACK_B = {b:.6f}",
            f"# R1_ATTACK_C = {c:.4f}",
            "R1_ATTACK_TABLE = [",
        ])
        for r, t in r1_data:
            lines.append(f"    ({r}, {t:.2f}),")
        lines.append("]")
        lines.append("")

    # ── Unified Level Table ──
    # L1-L4 all share the same 0-99→amplitude mapping
    l_data = None
    if "levels" in data and len(data["levels"]) >= 3:
        l_data = [(int(r["level"]), float(r["amplitude"]))
                   for r in data["levels"]]
    elif "L1" in old_data:  # fallback: use old L1 data
        l_data = [(int(r["value"]), float(r["time_or_amplitude"]))
                   for r in old_data["L1"]]

    if l_data:
        l_data.sort(key=lambda x: x[0])
        amp_ref, slope = _fit_level_curve(l_data)
        dB_per_step = slope * 20.0
        lines.extend([
            "# ---- Unified Level -> Amplitude ----",
            "# All four L1-L4 parameters use the same mapping.",
            f"# Fitted: amp = {amp_ref:.6f} * 10^((L-99) * {slope:.5f})",
            f"# = {dB_per_step:.2f} dB per level step",
            f"# LEVEL_AMP_REF = {amp_ref:.6f}",
            f"# LEVEL_AMP_SLOPE = {slope:.5f}",
            "LEVEL_TABLE = [",
        ])
        for lv, amp in l_data:
            lines.append(f"    ({lv}, {amp:.8f}),")
        lines.append("]")
        lines.append("")
        # Backward compat aliases
        lines.extend([
            "L1_TABLE = LEVEL_TABLE",
            "L2_TABLE = LEVEL_TABLE",
            "L3_TABLE = LEVEL_TABLE",
            "L4_TABLE = LEVEL_TABLE",
            "",
        ])

    # ── R2 Decay1 ──
    r2_data = None
    if "r2" in data and len(data["r2"]) >= 3:
        key = "t_to_half_ms" if "t_to_half_ms" in data["r2"][0] else "t_to_l2_ms"
        r2_data = [(int(r["r2"]), float(r[key])) for r in data["r2"]]
    elif "R2" in old_data:
        r2_data = [(int(r["value"]), float(r["time_or_amplitude"]) * 1000)
                    for r in old_data["R2"]
                    if float(r["time_or_amplitude"]) < 900]

    if r2_data:
        r2_data.sort(key=lambda x: x[0])
        vals = _enforce_monotonic_decreasing([d[1] for d in r2_data])
        r2_data = [(r2_data[i][0], vals[i]) for i in range(len(r2_data))]

        a, b, c = _fit_rate_exp(r2_data)
        lines.extend([
            "# ---- R2 Decay1 time ----",
            f"# Fitted: time_ms = {a:.2f} * exp(-{b:.5f} * R) + {c:.2f}",
            f"# R2_DECAY_A = {a:.4f}",
            f"# R2_DECAY_B = {b:.6f}",
            f"# R2_DECAY_C = {c:.4f}",
            "R2_TIME_TABLE = [",
        ])
        for r, t in r2_data:
            lines.append(f"    ({r}, {t:.2f}),")
        lines.append("]")
        lines.append("")

    # ── R3 Decay2 ──
    r3_data = None
    if "r3" in data and len(data["r3"]) >= 3:
        key = "t_to_half_ms" if "t_to_half_ms" in data["r3"][0] else "t_to_l3_ms"
        r3_data = [(int(r["r3"]), float(r[key])) for r in data["r3"]]
    elif "R3" in old_data:
        r3_data = [(int(r["value"]), float(r["time_or_amplitude"]) * 1000)
                    for r in old_data["R3"]
                    if float(r["time_or_amplitude"]) < 900]

    if r3_data:
        r3_data.sort(key=lambda x: x[0])
        vals = _enforce_monotonic_decreasing([d[1] for d in r3_data])
        r3_data = [(r3_data[i][0], vals[i]) for i in range(len(r3_data))]

        a, b, c = _fit_rate_exp(r3_data)
        lines.extend([
            "# ---- R3 Decay2 time ----",
            f"# Fitted: time_ms = {a:.2f} * exp(-{b:.5f} * R) + {c:.2f}",
            f"# R3_DECAY_A = {a:.4f}",
            f"# R3_DECAY_B = {b:.6f}",
            f"# R3_DECAY_C = {c:.4f}",
            "R3_TIME_TABLE = [",
        ])
        for r, t in r3_data:
            lines.append(f"    ({r}, {t:.2f}),")
        lines.append("]")
        lines.append("")

    # ── R4 Release ──
    r4_data = None
    if "r4" in data and len(data["r4"]) >= 3:
        cols = set(data["r4"][0].keys())
        if "t_to_10pct_s" in cols:
            r4_data = [(int(r["r4"]), float(r["t_to_10pct_s"]) * 1000)
                        for r in data["r4"]]
        elif "t_to_l4_ms" in cols:
            r4_data = [(int(r["r4"]), float(r["t_to_l4_ms"]))
                        for r in data["r4"]]
        elif "hold_ms" in cols:
            # Old format: hold_ms + decay_tau_ms → approximate total release time
            r4_data = [(int(r["r4"]),
                        float(r["hold_ms"]) + float(r["decay_tau_ms"]) * 3.0)
                        for r in data["r4"]]
    elif "R4" in old_data:
        r4_data = [(int(r["value"]),
                     float(r["time_or_amplitude"]) * 1000
                     if float(r["time_or_amplitude"]) < 900 else 9999.0)
                    for r in old_data["R4"]]

    if r4_data:
        r4_data.sort(key=lambda x: x[0])
        vals = _enforce_monotonic_decreasing([d[1] for d in r4_data])
        r4_data = [(r4_data[i][0], vals[i]) for i in range(len(r4_data))]

        # Filter out 9999 sentinels for fitting
        fit_data = [(r, t) for r, t in r4_data if t < 9000]
        if len(fit_data) >= 4:
            a, b, c = _fit_rate_exp(fit_data)
        else:
            a, b, c = 5000.0, 0.05, 2.0

        lines.extend([
            "# ---- R4 Release time ----",
            f"# Fitted: time_ms = {a:.2f} * exp(-{b:.5f} * R) + {c:.2f}",
            f"# R4_RELEASE_A = {a:.4f}",
            f"# R4_RELEASE_B = {b:.6f}",
            f"# R4_RELEASE_C = {c:.4f}",
            "R4_TIME_TABLE = [",
        ])
        for r, t in r4_data:
            lines.append(f"    ({r}, {t:.2f}),")
        lines.append("]")
        lines.append("")

    # ── Interpolation helper + curve-fit accessors ──
    lines.extend([
        "",
        "def interpolate_table(x: int, table: list[tuple[int, float]]) -> float:",
        '    """Linear interpolation from a table of (x, y) pairs."""',
        "    if x <= table[0][0]:",
        "        return table[0][1]",
        "    if x >= table[-1][0]:",
        "        return table[-1][1]",
        "    for i in range(len(table) - 1):",
        "        x0, y0 = table[i]",
        "        x1, y1 = table[i + 1]",
        "        if x0 <= x <= x1:",
        "            if x1 == x0:",
        "                return y0",
        "            t = (x - x0) / (x1 - x0)",
        "            return y0 + t * (y1 - y0)",
        "    return table[-1][1]",
        "",
        "",
        "# ── Curve-fit accessor functions ──",
        "",
    ])

    # Generate unified level accessor
    l_data_acc = None
    if "levels" in data and len(data["levels"]) >= 3:
        l_data_acc = [(int(r["level"]), float(r["amplitude"]))
                       for r in data["levels"]]
    elif "L1" in old_data:
        l_data_acc = [(int(r["value"]), float(r["time_or_amplitude"]))
                       for r in old_data["L1"]]
    if l_data_acc:
        l_data_acc.sort(key=lambda x: x[0])
        amp_ref, slope = _fit_level_curve(l_data_acc)
        lines.extend([
            f"def get_level_amplitude(level: int) -> float:",
            f'    """Level to amplitude via dB-linear fit.',
            f"    amp = {amp_ref:.6f} * 10^((level-99) * {slope:.5f})",
            f'    """',
            f"    return {amp_ref:.6f} * (10.0 ** ((level - 99) * {slope:.5f}))",
            "",
        ])

    # Generate rate accessor functions
    for r_name, unit in [("r1", "ms"), ("r2", "ms"), ("r3", "ms"), ("r4", "ms")]:
        r_data = None
        if r_name in data and len(data[r_name]) >= 3:
            cols = set(data[r_name][0].keys())
            if "rise_ms" in cols:
                r_data = [(int(r[r_name]), float(r["rise_ms"])) for r in data[r_name]]
            elif "t_to_half_ms" in cols:
                r_data = [(int(r[r_name]), float(r["t_to_half_ms"])) for r in data[r_name]]
            elif "t_to_10pct_s" in cols:
                r_data = [(int(r[r_name]), float(r["t_to_10pct_s"]) * 1000) for r in data[r_name]]
        elif r_name.upper() in old_data:
            r_data = [(int(r["value"]), float(r["time_or_amplitude"]))
                       for r in old_data[r_name.upper()]
                       if float(r["time_or_amplitude"]) < 9000]
            if r_data and r_name != "r1":
                r_data = [(r, t * 1000) for r, t in r_data]

        if r_data and len(r_data) >= 4:
            r_data.sort(key=lambda x: x[0])
            vals = _enforce_monotonic_decreasing([d[1] for d in r_data])
            r_data = [(r_data[i][0], vals[i]) for i in range(len(r_data))]
            fit_data = [(r, t) for r, t in r_data if t < 9000]
            if len(fit_data) >= 4:
                a, b, c = _fit_rate_exp(fit_data)
                func_name = f"get_{r_name}_time_{unit}"
                lines.extend([
                    f"def {func_name}(rate: int) -> float:",
                    f'    """{r_name.upper()} time via exponential fit.',
                    f"    time = {a:.2f} * exp(-{b:.5f} * rate) + {c:.2f}",
                    f'    """',
                    f"    return {a:.4f} * math.exp(-{b:.6f} * rate) + {c:.4f}",
                    "",
                ])

    # Backward-compatible wrappers
    lines.extend([
        "",
        "def get_r1_attack_samples(r1: int) -> int:",
        '    """Get attack duration in samples for given R1."""',
        "    return max(1, int(interpolate_table(r1, R1_ATTACK_TABLE) * 44100 / 1000))",
        "",
        "",
        "def get_r2_sustain(r2: int) -> float:",
        '    """Get sustain level (0-1) for given R2 at L1=99, L2=0.',
        "    DEPRECATED: use get_r2_time_ms() instead.",
        '    """',
        "    return interpolate_table(r2, R2_SUSTAIN_TABLE) if 'R2_SUSTAIN_TABLE' in dir() else 0.0",
        "",
        "",
        "def get_r3_sustain(r3: int) -> float:",
        '    """Get sustain level (0-1) for given R3 at L1=99, L2=99, L3=0.',
        "    DEPRECATED: use get_r3_time_ms() instead.",
        '    """',
        "    return interpolate_table(r3, R3_SUSTAIN_TABLE) if 'R3_SUSTAIN_TABLE' in dir() else 0.0",
        "",
        "",
        "def get_r4_release_params(r4: int) -> tuple[int, float]:",
        '    """Get (hold_samples, decay_factor) for given R4.',
        "    Uses time-based model: hold=0, decay_factor computed from release time.",
        '    """',
        "    t_ms = interpolate_table(r4, R4_TIME_TABLE)",
        "    # Convert release time (to 10%) to exponential decay factor",
        "    # 10% = factor^samples → factor = 0.1^(1/samples)",
        "    samples = max(1, int(t_ms * 44100 / 1000))",
        "    decay_factor = 0.1 ** (1.0 / samples) if samples > 0 else 0.99",
        "    return 0, decay_factor",
        "",
    ])

    # ── Write file ──
    out_path = os.path.join(
        os.path.dirname(__file__), "..", "src", "vaver", "test", "envelope_data.py"
    )
    out_path = os.path.normpath(out_path)
    with open(out_path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"\n  Written: {out_path}")


# ── Phase 11: Validate ─────────────────────────────────────────────────────


def phase_validate(midi, cap, dry_run=False):
    """Cross-check fitted model vs hardware at a few test points."""
    test_configs = [
        # (name, params, duration, note_off, measure_fn)
        ("L1=99,R1=99", {_P["r1"]: 99, _P["l1"]: 99, _P["r2"]: 99, _P["l2"]: 0,
                          _P["ol"]: 99}, 0.6, 0.3, "peak_20ms"),
        ("L1=50,R1=99", {_P["r1"]: 99, _P["l1"]: 50, _P["r2"]: 99, _P["l2"]: 0,
                          _P["ol"]: 99}, 0.6, 0.3, "peak_20ms"),
        ("R2=50,L2=50", {_P["r1"]: 99, _P["l1"]: 99, _P["r2"]: 50, _P["l2"]: 50,
                          _P["r3"]: 99, _P["l3"]: 0, _P["ol"]: 99},
         2.0, 1.5, "time_to_50pct"),
        ("R4=50,release", {_P["r1"]: 99, _P["l1"]: 99, _P["r2"]: 0, _P["l2"]: 99,
                            _P["r4"]: 50, _P["ol"]: 99},
         3.0, 1.5, "release_to_10pct"),
    ]

    if dry_run:
        print(f"Phase validate: {len(test_configs)} test configurations")
        return

    from vaver.test.envelope_data import (
        interpolate_table, R1_ATTACK_TABLE, R2_TIME_TABLE, R4_TIME_TABLE,
        L1_TABLE, L2_TABLE, OUTLEVEL_TABLE,
    )

    print("  Comparing hardware measurements vs fitted model predictions:\n")
    for name, params, dur, noff, method in test_configs:
        kill_notes(midi)
        send_params(midi, params)
        frames = record(midi, cap, duration=dur, note_off_time=noff)

        if method == "peak_20ms":
            mono = to_mono_f64(frames)
            env = smooth_envelope(mono, win_samples=64)
            end = min(int(SR * 0.02), len(env))
            hw_val = float(np.max(env[:end]))
            print(f"  {name}: HW peak={hw_val:.6f}")
        elif method == "time_to_50pct":
            t = find_time_to_ratio(frames, 0.5, peak_max_time=0.3,
                                   search_max_time=dur - 1.0)
            hw_ms = t * 1000 if t is not None else 9999
            pred_ms = interpolate_table(50, R2_TIME_TABLE)
            print(f"  {name}: HW={hw_ms:.1f}ms  Model={pred_ms:.1f}ms  "
                  f"err={abs(hw_ms - pred_ms):.1f}ms")
        elif method == "release_to_10pct":
            t = find_time_to_ratio(frames, 0.1, note_off_time=noff,
                                   search_max_time=dur - noff)
            hw_ms = t * 1000 if t is not None else 9999
            pred_ms = interpolate_table(50, R4_TIME_TABLE)
            print(f"  {name}: HW={hw_ms:.1f}ms  Model={pred_ms:.1f}ms  "
                  f"err={abs(hw_ms - pred_ms):.1f}ms")

    print("\n  Validation complete.")


# ── Main ────────────────────────────────────────────────────────────────────

ALL_MEASUREMENT_PHASES = [
    "outlevel", "r1", "levels", "r2", "r3", "r4",
]

PHASE_DISPATCH = {
    "outlevel": phase_outlevel,
    "r1": phase_r1,
    "levels": phase_levels,
    "r2": phase_r2,
    "r3": phase_r3,
    "r4": phase_r4,
    "update": phase_update,
    "validate": phase_validate,
}


def main():
    args = parse_args()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if args.phase == "update":
        phase_update(dry_run=args.dry_run)
        return

    if args.dry_run:
        phases = ALL_MEASUREMENT_PHASES if args.phase == "all" else [args.phase]
        for ph in phases:
            print(f"\n{'='*60}")
            print(f"PHASE: {ph}")
            print(f"{'='*60}")
            PHASE_DISPATCH[ph](None, None, dry_run=True)
        return

    # Hardware setup
    _init_hardware()
    audio_dev = args.audio_device
    if audio_dev is None:
        fm1_in, _ = _find_fm1_audio()
        if fm1_in:
            audio_dev = fm1_in.index
            print(f"Auto-detected FM1 audio input: idx={audio_dev}")
        else:
            print("WARNING: No FM1 audio found, using default device")

    cap = _AudioCapture(
        device_index=audio_dev, sample_rate=SR, channels=2, dtype="int16"
    )

    with _MidiPort(channel=1) as midi:
        midi.open_output(args.midi_device)

        phases = ALL_MEASUREMENT_PHASES if args.phase == "all" else [args.phase]

        for ph in phases:
            print(f"\n{'='*60}")
            print(f"PHASE: {ph}")
            print(f"{'='*60}")
            PHASE_DISPATCH[ph](midi, cap)

    print("\nDone. CSV files in results/eg_calibration/")
    print("Next: uv run python scripts/calibrate_eg.py --phase update")


if __name__ == "__main__":
    main()
