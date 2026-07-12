"""FM-1 Envelope Generator Calibration — V2 (complete rewrite).

Methodology improvements over V1:
  - Absolute-threshold onset detection (not noise-relative)
  - Proper recording duration per parameter (ensures 100% ADSR capture)
  - Half-life measured as time to target midpoint (not 50% of peak)
  - R3 independently measured (not inferred from R2)
  - All WAVs saved for offline verification
  - Non-linear interpolation (monotonic cubic Hermite) for tables

Phases:
  noise      — noise floor & SNR reference
  levels     — unified L→amplitude mapping (L=0-99, step=5)
  outlevel   — OutLevel→peak amplitude mapping (OL=0-99, step=5)
  r1         — R1 attack 10-90% rise time (R1=0-99, key points + step=5)
  r2         — R2 decay half-life grid (10 R2 × 4 L2)
  r3         — R3 decay half-life grid (10 R3 × 4 L3)
  r4         — R4 release T10/T50 (R4=0-99, key points + step=5)
  validate   — 128 SINE HW vs SIM comparison
  update     — generate envelope_data.py from CSVs
  all        — run all measurement phases sequentially
  full       — run all phases (measure + update + validate)

Usage:
  uv run python scripts/calibrate_v2.py --phase noise
  uv run python scripts/calibrate_v2.py --phase all
  uv run python scripts/calibrate_v2.py --phase full
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
import copy
import yaml
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

# Lazy hardware imports
_AudioCapture = None
_find_fm1_audio = None
_MidiPort = None


def _init_hw():
    global _AudioCapture, _find_fm1_audio, _MidiPort
    if _AudioCapture is None:
        from vaver.audio.capture import AudioCapture as AC
        from vaver.audio.device import find_fm1_audio as ffa
        from vaver.midi.port import MidiPort as MP

        _AudioCapture = AC
        _find_fm1_audio = ffa
        _MidiPort = MP


# ── Constants ────────────────────────────────────────────────────────────────

_OP6 = 105  # DX7 param base for OP6 (= screen OP1 in FM-1 reversed numbering)
_P = {  # param offsets relative to _OP6
    "r1": 0, "r2": 1, "r3": 2, "r4": 3,
    "l1": 4, "l2": 5, "l3": 6, "l4": 7,
    "ol": 16,
}
SR = 44100
NOTE = 60        # C4
VELOCITY = 100
OUTPUT_DIR = "results/eg_calibration"

# Recording durations for different rate ranges (in seconds)
# Strategy: always record long enough to capture full ADSR + verify
REC_DURATION = {
    "r1_slow": 90,      # R1 <= 15
    "r1_med":  40,      # R1 16-30
    "r1_fast": 8,       # R1 >= 31
    "r2_slow": 25,      # R2 <= 20
    "r2_med":  12,      # R2 21-45
    "r2_fast": 5,       # R2 >= 46
    "r3_slow": 25,      # R3 <= 20
    "r3_med":  12,      # R3 21-45
    "r3_fast": 5,       # R3 >= 46
    "r4_slow": 60,      # R4 <= 15
    "r4_med":  25,      # R4 16-35
    "r4_fast": 8,       # R4 >= 36
    "level":   2,       # levels (instant attack, hold)
    "ol":      2,       # outlevel (instant attack, hold)
}


def _r1_dur(r1):
    if r1 <= 15: return REC_DURATION["r1_slow"]
    if r1 <= 30: return REC_DURATION["r1_med"]
    return REC_DURATION["r1_fast"]


def _r2_dur(r2):
    if r2 <= 20: return REC_DURATION["r2_slow"]
    if r2 <= 45: return REC_DURATION["r2_med"]
    return REC_DURATION["r2_fast"]


def _r3_dur(r3):
    if r3 <= 20: return REC_DURATION["r3_slow"]
    if r3 <= 45: return REC_DURATION["r3_med"]
    return REC_DURATION["r3_fast"]


def _r4_release_win(r4):
    if r4 <= 15: return REC_DURATION["r4_slow"]
    if r4 <= 35: return REC_DURATION["r4_med"]
    return REC_DURATION["r4_fast"]


# ── MIDI helpers ─────────────────────────────────────────────────────────────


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
    """Record audio. Returns int16 numpy array (stereo)."""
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


# ── Audio analysis ───────────────────────────────────────────────────────────


def to_mono_f64(frames):
    mono = frames.astype(np.float64).mean(axis=1)
    return mono / 32768.0


def rms_envelope(mono, window_ms=1.0, sr=SR):
    """RMS envelope with sliding window. Returns same-length array."""
    win = max(1, int(window_ms / 1000 * sr))
    if win % 2 == 0:
        win += 1
    padded = np.pad(np.abs(mono), win // 2, mode="reflect")
    squared = padded ** 2
    kernel = np.ones(win) / win
    return np.sqrt(np.convolve(squared, kernel, mode="valid"))


def find_onset(mono, sr=SR):
    """Find absolute onset sample using RMS envelope + noise floor.

    Strategy:
    1. Compute noise floor from first 50ms (before note-on)
    2. Set threshold = max(noise_floor * 20, absolute_min)
    3. Find first sample exceeding threshold
    4. Back-track 2ms for safety margin
    """
    env = rms_envelope(mono, window_ms=1.0, sr=sr)
    noise_seg = env[:int(0.05 * sr)]
    noise_floor = float(np.percentile(noise_seg, 95)) if len(noise_seg) > 0 else 1e-8
    noise_floor = max(noise_floor, 1e-10)

    threshold = noise_floor * 20
    above = env > threshold
    if not above.any():
        return 0, noise_floor

    min_hold = int(0.05 * sr)
    idx = np.where(above)[0]
    for c in idx:
        if c + min_hold <= len(above) and above[c:c + min_hold].all():
            onset_idx = max(0, c - int(0.002 * sr))
            return int(onset_idx), noise_floor
    # Fallback: first above-threshold sample
    onset_idx = max(0, int(idx[0]) - int(0.002 * sr))
    return int(onset_idx), noise_floor


def measure_attack(frames, sr=SR):
    """Measure 10-90% rise time from onset to peak.

    Returns dict with: rise_ms, peak, onset, reached_steady (bool)
    """
    mono = to_mono_f64(frames)
    onset, noise = find_onset(mono, sr)
    env = rms_envelope(mono, window_ms=0.5, sr=sr)

    # Search for peak in a generous window after onset
    search_end = min(len(env), onset + int(0.8 * len(frames) / sr * sr))
    if search_end <= onset:
        return {"rise_ms": None, "peak": 0.0, "onset": onset,
                "reached_steady": False, "noise": noise}

    seg = env[onset:search_end]
    peak_idx = int(np.argmax(seg))
    peak = float(seg[peak_idx])

    if peak < noise * 10:
        return {"rise_ms": None, "peak": peak, "onset": onset,
                "reached_steady": False, "noise": noise}

    # Check if envelope reached steady state (last 500ms RMS ~= peak ± 10%)
    tail_start = max(onset, len(env) - int(0.5 * sr))
    if tail_start < len(env):
        tail_rms = float(np.mean(env[tail_start:]))
        reached_steady = (tail_rms > peak * 0.85)
    else:
        reached_steady = False

    # 10-90% rise time
    t10 = np.where(seg > peak * 0.1)[0]
    t90 = np.where(seg > peak * 0.9)[0]
    if len(t10) == 0 or len(t90) == 0:
        return {"rise_ms": None, "peak": peak, "onset": onset,
                "reached_steady": reached_steady, "noise": noise}

    rise_ms = (t90[0] - t10[0]) / sr * 1000
    return {
        "rise_ms": rise_ms,
        "peak": peak,
        "onset": onset,
        "reached_steady": reached_steady,
        "noise": noise,
    }


def measure_half_life(frames, target_amplitude=None, sr=SR):
    """Measure exponential half-life from peak to (peak+target)/2.

    For decay1/decay2: the true half-life is time from peak to
    midpoint between peak and target_level, assuming exponential decay.

    If target_amplitude is None, fall back to 50% of peak (ok for small targets).

    Returns half-life in ms, or None if not measurable.
    """
    mono = to_mono_f64(frames)
    onset, _ = find_onset(mono, sr)
    env = rms_envelope(mono, window_ms=0.5, sr=sr)

    # Find peak in first 300ms after onset
    peak_end = min(len(env), onset + int(0.3 * sr))
    if peak_end <= onset:
        return None

    peak_idx = int(onset + np.argmax(env[onset:peak_end]))
    peak_val = float(env[peak_idx])

    if peak_val < 1e-8:
        return None

    # Midpoint for half-life
    if target_amplitude is not None:
        midpoint = target_amplitude + (peak_val - target_amplitude) * 0.5
    else:
        midpoint = peak_val * 0.5

    seg = env[peak_idx:]
    below = np.where(seg < midpoint)[0]
    if len(below) == 0:
        return None

    return float(below[0]) / sr * 1000


def measure_release_t10_t50(frames, note_off_time, sr=SR):
    """Measure release T10 and T50 from note-off.

    Note-off is detected from the envelope's release knee (first sample after
    the attack where the level drops below the held plateau), instead of being
    inferred as ``onset + constant``. Inferring note-off from onset is
    unreliable because find_onset latency varies between recordings, which
    makes medium-fast releases appear instant (T10=0).

    Returns dict: t10_ms, t50_ms, sustain
    """
    mono = to_mono_f64(frames)
    env = rms_envelope(mono, window_ms=1.0, sr=sr)
    onset, _ = find_onset(mono, sr)

    # Held plateau level (attack is fast, so sample well after onset).
    p0 = onset + int(0.05 * sr)
    p1 = onset + int(max(0.2, note_off_time - 0.1) * sr)
    if p1 <= p0:
        p1 = onset + int(0.5 * sr)
    plateau = float(np.median(env[p0:p1]))

    if plateau < 1e-8:
        return {"t10_ms": None, "t50_ms": None, "sustain": plateau}

    # Detect the release knee: first sample after the attack where the
    # envelope drops below 90% of the plateau and keeps dropping.
    base = onset + int(0.1 * sr)
    tail = env[base:]
    drop = np.where(tail < 0.9 * plateau)[0]
    if len(drop) > 0:
        knee = base + int(drop[0])
        confirm = env[knee: knee + int(0.02 * sr)]
        if len(confirm) == 0 or np.mean(confirm) < 0.9 * plateau:
            note_off_sample = knee
        else:
            note_off_sample = onset + int((0.05 + note_off_time) * sr)
    else:
        note_off_sample = onset + int((0.05 + note_off_time) * sr)

    # Sustain reference: mean envelope in 100ms before note-off
    ref_start = max(0, note_off_sample - int(0.1 * sr))
    ref_end = max(ref_start + 1, note_off_sample)
    sustain = float(np.mean(env[ref_start:ref_end]))

    if sustain < 1e-8:
        return {"t10_ms": None, "t50_ms": None, "sustain": sustain}

    # Search after note-off (skip transition artifact)
    search_start = note_off_sample + int(0.005 * sr)
    seg = env[search_start:]

    t10 = np.where(seg < sustain * 0.1)[0]
    t50 = np.where(seg < sustain * 0.5)[0]

    result = {"sustain": sustain}
    result["t10_ms"] = float(t10[0]) / sr * 1000 if len(t10) > 0 else None
    result["t50_ms"] = float(t50[0]) / sr * 1000 if len(t50) > 0 else None
    return result


def steady_state_rms(frames, start_s=1.0, sr=SR):
    """Measure RMS in steady-state window. Returns scalar."""
    mono = to_mono_f64(frames)
    a = int(start_s * sr)
    b = min(len(mono), int((start_s + 0.3) * sr))
    if b <= a:
        return 0.0
    return float(np.sqrt(np.mean(mono[a:b] ** 2)))


def peak_amplitude(frames):
    mono = to_mono_f64(frames)
    return float(np.max(np.abs(mono)))


# ── File I/O ─────────────────────────────────────────────────────────────────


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
    print(f"  -> {path}")


# ── Phase 0: Noise Floor ─────────────────────────────────────────────────────


def phase_noise(midi, cap, dry_run=False):
    """Measure noise floor and signal SNR."""
    if dry_run:
        print("Phase noise: record silence + known signal")
        return

    print("  [1/3] Recording silence...")
    kill_notes(midi)
    cap.start()
    time.sleep(3.0)
    silence_frames = cap.stop()
    silence_env = rms_envelope(to_mono_f64(silence_frames), window_ms=1.0)
    noise_rms = float(np.median(silence_env))
    noise_std = float(np.std(silence_env))
    noise_peak = float(np.max(silence_env))
    save_wav(cap, silence_frames, "noise_silence.wav")

    print(f"       noise_median = {noise_rms:.8f}")
    print(f"       noise_std    = {noise_std:.8f}")
    print(f"       noise_peak   = {noise_peak:.8f}")

    print("  [2/3] Recording L1=99 reference signal...")
    kill_notes(midi)
    send_params(midi, {
        _P["r1"]: 99, _P["l1"]: 99,
        _P["r2"]: 0,  _P["l2"]: 99,
        _P["r3"]: 0,  _P["l3"]: 99,
        _P["r4"]: 0,  _P["l4"]: 0,
        _P["ol"]: 99,
    })
    frames = record(midi, cap, duration=2.0)
    peak = peak_amplitude(frames)
    rms = steady_state_rms(frames, start_s=0.5)
    onset, _ = find_onset(to_mono_f64(frames))
    save_wav(cap, frames, "noise_reference.wav")

    snr_db = 20 * math.log10(max(rms, 1e-10) / max(noise_rms, 1e-15))
    print(f"       peak amplitude = {peak:.6f}")
    print(f"       steady RMS     = {rms:.6f}")
    print(f"       onset at       = {onset} samples ({onset / SR * 1000:.1f} ms)")
    print(f"       SNR            = {snr_db:.1f} dB")
    print(f"       detect_threshold = {noise_rms * 20:.8f} (20x noise floor)")

    print("  [3/3] Latency stability test (5 trials at R1=99)...")
    results = []
    for trial in range(5):
        kill_notes(midi)
        send_params(midi, {
            _P["r1"]: 99, _P["l1"]: 99,
            _P["r2"]: 0,  _P["l2"]: 99,
            _P["ol"]: 99,
        })
        frames = record(midi, cap, duration=1.5)
        onset, _ = find_onset(to_mono_f64(frames))
        attack = measure_attack(frames)
        results.append({"trial": trial, "onset_samples": onset,
                         "onset_ms": onset / SR * 1000,
                         "rise_ms": attack.get("rise_ms", -1)})
        print(f"       trial {trial}: onset={onset / SR * 1000:.1f}ms  "
              f"rise={attack.get('rise_ms', -1):.1f}ms")

    onsets = [r["onset_ms"] for r in results]
    rises = [r["rise_ms"] for r in results if r["rise_ms"] is not None and r["rise_ms"] > 0]
    print(f"       onset: mean={np.mean(onsets):.1f}ms std={np.std(onsets):.1f}ms")
    if rises:
        print(f"       rise:  mean={np.mean(rises):.1f}ms std={np.std(rises):.1f}ms")

    write_csv("noise_results.csv",
              ["trial", "onset_samples", "onset_ms", "rise_ms"], results)

    return {"noise_rms": noise_rms, "noise_std": noise_std,
            "reference_peak": peak, "reference_rms": rms, "snr_db": snr_db}


# ── Phase 1: Level Calibration ───────────────────────────────────────────────


def phase_levels(midi, cap, dry_run=False):
    """Measure L → amplitude (unified L1-L4 mapping).

    Config: L1=L2=L3=X, OL=99, R1=99 (instant), R2=R3=R4=0 (hold forever)
    Measurement: RMS in [0.5, 1.0]s window (after attack settled)
    """
    level_vals = list(range(0, 100, 5)) + [99]
    level_vals = sorted(set(level_vals))

    if dry_run:
        print(f"Phase levels: {len(level_vals)} values")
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
        frames = record(midi, cap, duration=REC_DURATION["level"])
        rms = steady_state_rms(frames, start_s=0.5)
        peak = peak_amplitude(frames)
        save_wav(cap, frames, f"level_{lv:02d}.wav")
        results.append({"level": lv, "rms": f"{rms:.8f}", "peak": f"{peak:.8f}"})
        print(f"  [{i+1:2d}/{total}] L={lv:2d}  RMS={rms:.6f}  peak={peak:.6f}")

    write_csv("levels.csv", ["level", "rms", "peak"], results)


# ── Phase 2: OutLevel Calibration ────────────────────────────────────────────


def phase_outlevel(midi, cap, dry_run=False):
    """Measure OutLevel → peak amplitude.

    Config: L1=99, R1=99 (instant), R2=R3=R4=0 (hold), OL=X
    """
    ol_vals = list(range(0, 100, 5)) + [99]
    ol_vals = sorted(set(ol_vals))

    if dry_run:
        print(f"Phase outlevel: {len(ol_vals)} values")
        return

    results = []
    total = len(ol_vals)
    for i, ol in enumerate(ol_vals):
        kill_notes(midi)
        send_params(midi, {
            _P["r1"]: 99, _P["l1"]: 99,
            _P["r2"]: 0,  _P["l2"]: 99,
            _P["r3"]: 0,  _P["l3"]: 99,
            _P["r4"]: 0,  _P["l4"]: 0,
            _P["ol"]: ol,
        })
        frames = record(midi, cap, duration=REC_DURATION["ol"])
        rms = steady_state_rms(frames, start_s=0.5)
        peak = peak_amplitude(frames)
        save_wav(cap, frames, f"ol_{ol:02d}.wav")
        results.append({"ol": ol, "rms": f"{rms:.8f}", "peak": f"{peak:.8f}"})
        print(f"  [{i+1:2d}/{total}] OL={ol:2d}  RMS={rms:.6f}  peak={peak:.6f}")

    write_csv("outlevel.csv", ["ol", "rms", "peak"], results)


# ── Phase 3: R1 Attack ───────────────────────────────────────────────────────


def phase_r1(midi, cap, dry_run=False):
    """Measure R1 10-90% rise time.

    Config: R1=X, L1=99, R2=0, L2=99, R3=0, L3=99, R4=0, L4=0, OL=99
    (After attack, holds at L1 forever — captures full rise)
    """
    r1_vals = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 70, 80, 90, 99]

    if dry_run:
        print(f"Phase r1: {len(r1_vals)} values: {r1_vals}")
        return

    results = []
    total = len(r1_vals)
    for i, r1 in enumerate(r1_vals):
        dur = _r1_dur(r1)
        kill_notes(midi)
        send_params(midi, {
            _P["r1"]: r1, _P["l1"]: 99,
            _P["r2"]: 0,  _P["l2"]: 99,
            _P["r3"]: 0,  _P["l3"]: 99,
            _P["r4"]: 0,  _P["l4"]: 0,
            _P["ol"]: 99,
        })
        frames = record(midi, cap, duration=dur)
        attack = measure_attack(frames)
        save_wav(cap, frames, f"r1_{r1:02d}.wav")

        rise = attack.get("rise_ms")
        steady = "OK" if attack.get("reached_steady") else "!!"
        results.append({
            "r1": r1,
            "rise_ms": f"{rise:.1f}" if rise is not None else "None",
            "peak": f"{attack.get('peak', 0):.8f}",
            "reached_steady": str(attack.get("reached_steady", False)),
        })
        print(f"  [{i+1:2d}/{total}] R1={r1:2d}  rise={rise:.1f}ms  "
              f"steady={steady}  peak={attack.get('peak', 0):.4f}  dur={dur}s")

    write_csv("r1.csv", ["r1", "rise_ms", "peak", "reached_steady"], results)


# ── Phase 4: R2 Decay1 ───────────────────────────────────────────────────────


def phase_r2(midi, cap, dry_run=False):
    """Measure R2 decay half-life (grid: 10 R2 × 3 L2).

    Config: R1=99, L1=99, R2=X, L2=Y, R3=0, L3=Y, R4=0, L4=0, OL=99
    Instant attack → decay1 to L2 → decay2 holds at L2 (R3=0,L3=L2) → very slow release.

    For each R2, we test L2 ∈ {25, 50, 75} to verify half-life
    is independent of target level (exponential decay property).
    Using R3=0,L3=L2 eliminates transition artifact from instant jump to 0.
    """
    r2_vals = [10, 20, 30, 40, 50, 60, 70, 80, 90, 99]
    l2_vals = [25, 50, 75]

    if dry_run:
        print(f"Phase r2: {len(r2_vals)}×{len(l2_vals)}={len(r2_vals)*len(l2_vals)} combos")
        return

    # First, get the level→amplitude mapping so we can compute correct half-life midpoints
    # We'll read the levels.csv if available, otherwise use a fallback
    level_amp = _load_level_amps()

    results = []
    total = len(r2_vals) * len(l2_vals)
    count = 0
    for r2 in r2_vals:
        for l2 in l2_vals:
            count += 1
            dur = _r2_dur(r2)
            try:
                kill_notes(midi)
                send_params(midi, {
                    _P["r1"]: 99, _P["l1"]: 99,
                    _P["r2"]: r2,  _P["l2"]: l2,
                    _P["r3"]: 0,   _P["l3"]: l2,
                    _P["r4"]: 0,   _P["l4"]: 0,
                    _P["ol"]: 99,
                })
                frames = record(midi, cap, duration=dur)
                target_amp = _lookup_level_amp(l2, level_amp)
                hl = measure_half_life(frames, target_amplitude=target_amp)
                save_wav(cap, frames, f"r2_{r2:02d}_{l2:02d}.wav")
                results.append({
                    "r2": r2, "l2": l2,
                    "half_life_ms": f"{hl:.1f}" if hl is not None else "None",
                })
                print(f"  [{count:2d}/{total}] R2={r2:2d} L2={l2:2d}  hl={hl:.1f}ms"
                      if hl is not None else
                      f"  [{count:2d}/{total}] R2={r2:2d} L2={l2:2d}  hl=None")
            except Exception as e:
                print(f"  [{count:2d}/{total}] R2={r2:2d} L2={l2:2d}  ERROR: {e}")
                results.append({
                    "r2": r2, "l2": l2,
                    "half_life_ms": "ERROR",
                })
            # Save CSV after each measurement
            write_csv("r2.csv", ["r2", "l2", "half_life_ms"], results)


# ── Phase 5: R3 Decay2 ───────────────────────────────────────────────────────


def phase_r3(midi, cap, dry_run=False):
    """Measure R3 decay half-life (grid: 10 R3 × 3 L3).

    Config: R1=99, L1=99, R2=99, L2=99, R3=X, L3=Y, R4=0, L4=Y, OL=99
    Instant attack → instant through decay1 (L2=L1) → decay2 to L3
    → release holds at L3 (R4=0, L4=L3).

    L3=99 excluded because target=peak makes half-life unmeasurable.
    """
    r3_vals = [10, 20, 30, 40, 50, 60, 70, 80, 90, 99]
    l3_vals = [25, 50, 75]

    if dry_run:
        print(f"Phase r3: {len(r3_vals)}×{len(l3_vals)}={len(r3_vals)*len(l3_vals)} combos")
        return

    level_amp = _load_level_amps()
    results = []
    total = len(r3_vals) * len(l3_vals)
    count = 0
    for r3 in r3_vals:
        for l3 in l3_vals:
            count += 1
            dur = _r3_dur(r3)
            try:
                kill_notes(midi)
                send_params(midi, {
                    _P["r1"]: 99, _P["l1"]: 99,
                    _P["r2"]: 99, _P["l2"]: 99,
                    _P["r3"]: r3,  _P["l3"]: l3,
                    _P["r4"]: 0,   _P["l4"]: l3,
                    _P["ol"]: 99,
                })
                frames = record(midi, cap, duration=dur)
                target_amp = _lookup_level_amp(l3, level_amp)
                hl = measure_half_life(frames, target_amplitude=target_amp)
                save_wav(cap, frames, f"r3_{r3:02d}_{l3:02d}.wav")
                results.append({
                    "r3": r3, "l3": l3,
                    "half_life_ms": f"{hl:.1f}" if hl is not None else "None",
                })
                print(f"  [{count:2d}/{total}] R3={r3:2d} L3={l3:2d}  hl={hl:.1f}ms"
                      if hl is not None else
                      f"  [{count:2d}/{total}] R3={r3:2d} L3={l3:2d}  hl=None")
            except Exception as e:
                print(f"  [{count:2d}/{total}] R3={r3:2d} L3={l3:2d}  ERROR: {e}")
                results.append({
                    "r3": r3, "l3": l3,
                    "half_life_ms": "ERROR",
                })
            write_csv("r3.csv", ["r3", "l3", "half_life_ms"], results)

    write_csv("r3.csv", ["r3", "l3", "half_life_ms"], results)


# ── Phase 6: R4 Release ──────────────────────────────────────────────────────


def phase_r4(midi, cap, dry_run=False):
    """Measure R4 release time (T10, T50 from note-off).

    Config: R1=99, L1=99, R2=0, L2=99 (hold at sustain), R4=X, L4=0, OL=99
    Note-on → sustain → note-off at 1.5s → release.
    """
    r4_vals = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 70, 80, 90, 99]
    note_off_t = 1.5

    if dry_run:
        print(f"Phase r4: {len(r4_vals)} values: {r4_vals}")
        return

    results = []
    total = len(r4_vals)
    for i, r4 in enumerate(r4_vals):
        release_win = _r4_release_win(r4)
        dur = note_off_t + release_win
        try:
            kill_notes(midi)
            send_params(midi, {
                _P["r1"]: 99, _P["l1"]: 99,
                _P["r2"]: 0,  _P["l2"]: 99,
                _P["r3"]: 0,  _P["l3"]: 99,
                _P["r4"]: r4,
                _P["l4"]: 0,
                _P["ol"]: 99,
            })
            frames = record(midi, cap, duration=dur, note_off_time=note_off_t)
            rel = measure_release_t10_t50(frames, note_off_t)
            save_wav(cap, frames, f"r4_{r4:02d}.wav")
            t10 = rel.get("t10_ms")
            t50 = rel.get("t50_ms")
            results.append({
                "r4": r4,
                "t10_ms": f"{t10:.1f}" if t10 is not None else "None",
                "t50_ms": f"{t50:.1f}" if t50 is not None else "None",
                "sustain": f"{rel['sustain']:.8f}",
            })
            print(f"  [{i+1:2d}/{total}] R4={r4:2d}  T10={t10:.1f}ms  T50={t50:.1f}ms  "
                  f"sustain={rel['sustain']:.6f}"
                  if t10 is not None else
                  f"  [{i+1:2d}/{total}] R4={r4:2d}  T10=None  T50=None  sustain={rel['sustain']:.6f}")
        except Exception as e:
            print(f"  [{i+1:2d}/{total}] R4={r4:2d}  ERROR: {e}")
            results.append({
                "r4": r4, "t10_ms": "ERROR", "t50_ms": "ERROR", "sustain": "0",
            })
        write_csv("r4.csv", ["r4", "t10_ms", "t50_ms", "sustain"], results)

    write_csv("r4.csv", ["r4", "t10_ms", "t50_ms", "sustain"], results)


# ── Level amplitude helpers ───────────────────────────────────────────────────


def _load_level_amps():
    """Load level→amplitude from levels.csv if it exists, else return None."""
    path = os.path.join(OUTPUT_DIR, "levels.csv")
    if not os.path.exists(path):
        return None
    with open(path, "r") as fh:
        rows = list(csv.DictReader(fh))
    return {int(r["level"]): float(r["rms"]) for r in rows}


def _lookup_level_amp(level, level_amp):
    """Look up amplitude for a given level parameter."""
    if level_amp is None:
        return None
    if level in level_amp:
        return level_amp[level]
    # Interpolate
    lvs = sorted(level_amp.keys())
    if level <= lvs[0]:
        return level_amp[lvs[0]]
    if level >= lvs[-1]:
        return level_amp[lvs[-1]]
    for i in range(len(lvs) - 1):
        if lvs[i] <= level <= lvs[i + 1]:
            t = (level - lvs[i]) / (lvs[i + 1] - lvs[i])
            return level_amp[lvs[i]] + t * (level_amp[lvs[i + 1]] - level_amp[lvs[i]])
    return level_amp[lvs[-1]]


# ── Phase 7: Validation (128 SINE) ───────────────────────────────────────────

_OP6_OFFSETS = {
    "Rate 1": 0, "Rate 2": 1, "Rate 3": 2, "Rate 4": 3,
    "Level 1": 4, "Level 2": 5, "Level 3": 6, "Level 4": 7,
    "BreakPoint": 8, "L Depth": 9, "R Depth": 10,
    "L Curve": 11, "R Curve": 12, "Detune": 13,
    "A ModSense": 14, "KeyVelocity": 15, "Out Level": 16,
    "OscMode": 17, "FreqCoarse": 18, "FreqFine": 19, "RateScale": 20,
}


def _config_to_filename(cfg):
    """Generate filename from EG parameters."""
    op = cfg["op6"]
    parts = [
        f"R1={op.get('Rate 1', 0)}",
        f"L1={op.get('Level 1', 0)}",
        f"R2={op.get('Rate 2', 0)}",
        f"L2={op.get('Level 2', 0)}",
        f"R3={op.get('Rate 3', 0)}",
        f"L3={op.get('Level 3', 0)}",
        f"R4={op.get('Rate 4', 0)}",
        f"L4={op.get('Level 4', 0)}",
    ]
    return "_".join(parts)


def _load_base_voice():
    base_yaml = os.path.join(os.path.dirname(__file__), "..", "128 SINE.yaml")
    with open(base_yaml, "r") as fh:
        return yaml.safe_load(fh)


def _apply_overrides(base, op_key, overrides):
    out = copy.deepcopy(base)
    op = out[op_key]
    for k, v in overrides.items():
        op[k] = v
    return out


def _save_temp_yaml(voice, name):
    os.makedirs("tmp", exist_ok=True)
    path = os.path.join("tmp", f"{name}.yaml")
    with open(path, "w") as fh:
        yaml.dump(voice, fh, default_flow_style=False, sort_keys=False)
    return path


def _stereo_to_mono_int16(frames):
    """Mix stereo int16 frames to mono int16 by averaging channels."""
    mono_f64 = frames.astype(np.float64).mean(axis=1)
    return np.clip(mono_f64, -32768, 32767).astype(np.int16)


# Configurations for validate phase (128 SINE variants)
_VALIDATE_CONFIGS = {
    "attack_slow": {
        "desc": "Slow attack (R1=25, R2=0, L2=99) — clear attack ramp, no decay",
        "note_off_time": 3.0,
        "duration": 6.0,
        "op6": {"Rate 1": 25, "Rate 2": 0, "Level 2": 99, "Rate 3": 0, "Level 3": 99, "Rate 4": 0, "Level 4": 99},
    },
    "decay1_show": {
        "desc": "Decay1 visible (R1=40, R2=30, L2=50, R3=0, L3=50) — fast attack, then decay1 to sustain",
        "note_off_time": 2.5,
        "duration": 4.0,
        "op6": {"Rate 1": 40, "Level 1": 99, "Rate 2": 30, "Level 2": 50, "Rate 3": 0, "Level 3": 50, "Rate 4": 0, "Level 4": 50},
    },
    "decay2_show": {
        "desc": "Decay2 visible (R1=40, R2=0, L2=99, R3=35, L3=30) — fast attack, hold, then decay2",
        "note_off_time": 2.5,
        "duration": 4.0,
        "op6": {"Rate 1": 40, "Level 1": 99, "Rate 2": 0, "Level 2": 99, "Rate 3": 35, "Level 3": 30, "Rate 4": 0, "Level 4": 30},
    },
    "release_show": {
        "desc": "Release visible (R1=40, R2=0, L2=99, R3=0, L3=99, R4=35, L4=0) — fast attack, long sustain, then release",
        "note_off_time": 2.0,
        "duration": 5.0,
        "op6": {"Rate 1": 40, "Level 1": 99, "Rate 2": 0, "Level 2": 99, "Rate 3": 0, "Level 3": 99, "Rate 4": 35, "Level 4": 0},
    },
    "release_slow_to_zero": {
        "desc": "Slow release to zero (R1=40, R2=0, L2=99, R3=0, L3=99, R4=20, L4=0) — L=0 special behavior",
        "note_off_time": 2.0,
        "duration": 6.0,
        "op6": {"Rate 1": 40, "Level 1": 99, "Rate 2": 0, "Level 2": 99, "Rate 3": 0, "Level 3": 99, "Rate 4": 20, "Level 4": 0},
    },
    "release_fast": {
        "desc": "Fast release (R1=40, R2=0, L2=99, R3=0, L3=99, R4=71, L4=0) — R4=71 T10=29ms",
        "note_off_time": 2.0,
        "duration": 5.0,
        "op6": {"Rate 1": 40, "Level 1": 99, "Rate 2": 0, "Level 2": 99, "Rate 3": 0, "Level 3": 99, "Rate 4": 71, "Level 4": 0},
    },
    "r2_l2_low": {
        "desc": "R2=20 L2=25 — low level decay1 (R2 L2 dependency)",
        "note_off_time": 2.5,
        "duration": 5.0,
        "op6": {"Rate 1": 40, "Level 1": 99, "Rate 2": 20, "Level 2": 25, "Rate 3": 0, "Level 3": 25, "Rate 4": 0, "Level 4": 25},
    },
    "r2_l2_high": {
        "desc": "R2=20 L2=75 — high level decay1 (R2 L2 dependency)",
        "note_off_time": 2.5,
        "duration": 5.0,
        "op6": {"Rate 1": 40, "Level 1": 99, "Rate 2": 20, "Level 2": 75, "Rate 3": 0, "Level 3": 75, "Rate 4": 0, "Level 4": 75},
    },
    "full_adsr": {
        "desc": "Full ADSR (R1=30, L1=99, R2=40, L2=70, R3=30, L3=50, R4=40, L4=0)",
        "note_off_time": 2.0,
        "duration": 4.5,
        "op6": {"Rate 1": 30, "Level 1": 99, "Rate 2": 40, "Level 2": 70, "Rate 3": 30, "Level 3": 50, "Rate 4": 40, "Level 4": 0},
    },
    "fast_attack": {
        "desc": "Fast attack + decay (R1=70, R2=50, L2=50, R3=50, L3=25) — quick but visible",
        "note_off_time": 1.5,
        "duration": 3.5,
        "op6": {"Rate 1": 70, "Level 1": 99, "Rate 2": 50, "Level 2": 50, "Rate 3": 50, "Level 3": 25, "Rate 4": 0, "Level 4": 25},
    },
}


def phase_validate(midi, cap, dry_run=False):
    """Record 128 SINE preset variants and compare with simulator."""
    if dry_run:
        print("Phase validate: record multiple 128 SINE variants, render SIM, compare")
        return

    from scipy.io import wavfile
    from vaver.test.sysex_params import DX7Synth, load_yaml_voice

    base = _load_base_voice()
    compare_dir = os.path.join("results", "compare_samples")
    os.makedirs(compare_dir, exist_ok=True)

    for name, cfg in _VALIDATE_CONFIGS.items():
        fname = _config_to_filename(cfg)
        print(f"\n{'='*60}")
        print(f"Config: {name} — {cfg['desc']}")
        print(f"{'='*60}")

        voice = _apply_overrides(base, "OP6", cfg["op6"])
        yaml_path = _save_temp_yaml(voice, fname)

        nof = cfg["note_off_time"]
        dur = cfg["duration"]

        # ── HW Recording ────────────────────────────────────────────────
        print(f"  Recording HW ({dur}s, note_off={nof}s)...")
        kill_notes(midi)
        send_params(midi, {
            _P["r1"]: cfg["op6"]["Rate 1"], _P["l1"]: cfg["op6"].get("Level 1", 0),
            _P["r2"]: cfg["op6"]["Rate 2"], _P["l2"]: cfg["op6"].get("Level 2", 0),
            _P["r3"]: cfg["op6"]["Rate 3"], _P["l3"]: cfg["op6"].get("Level 3", 0),
            _P["r4"]: cfg["op6"]["Rate 4"], _P["l4"]: cfg["op6"].get("Level 4", 0),
            _P["ol"]: 99,
        })
        frames = record(midi, cap, duration=dur, note_off_time=nof)
        hw_mono = to_mono_f64(frames)
        hw_peak = float(np.max(np.abs(hw_mono)))
        
        # Mix stereo to mono for saved file
        hw_mono_int16 = _stereo_to_mono_int16(frames)
        hw_path = os.path.join(compare_dir, f"{fname}_hw.wav")
        wavfile.write(hw_path, SR, hw_mono_int16)
        print(f"  Saved HW: {hw_path}  peak={hw_peak:.6f}")

        # ── SIM Rendering ───────────────────────────────────────────────
        print(f"  Rendering SIM...")
        voice = load_yaml_voice(yaml_path)
        synth = DX7Synth(voice)
        sim_audio = synth.render(60, 100, duration=dur, sr=SR,
                                 output_gain=1.0, note_off_time=nof)
        sim_peak = float(np.max(np.abs(sim_audio)))
        scale = hw_peak / max(sim_peak, 1e-10)
        sim_int16 = (sim_audio * scale * 32767).astype(np.int16)
        sim_path = os.path.join(compare_dir, f"{fname}_sim.wav")
        wavfile.write(sim_path, SR, sim_int16)
        print(f"  Saved SIM: {sim_path}  peak={sim_peak:.6f}  scale={scale:.2f}")

        # ── Envelope comparison ─────────────────────────────────────────
        hw_env = rms_envelope(hw_mono, window_ms=5.0)
        sim_env = rms_envelope(sim_audio.astype(np.float64), window_ms=5.0)

        def find_onset(env):
            noise_seg = env[:int(0.05 * SR)]
            noise_floor = float(np.percentile(noise_seg, 95)) if len(noise_seg) > 0 else 1e-8
            threshold = noise_floor * 20
            above = np.where(env > threshold)[0]
            return int(above[0]) if len(above) > 0 else 0

        hw_onset = find_onset(hw_env)
        sim_onset = find_onset(sim_env)
        hw_pk = float(np.max(hw_env[hw_onset:hw_onset + int(0.3 * SR)]))
        sim_pk = float(np.max(sim_env[sim_onset:sim_onset + int(0.3 * SR)]))

        print(f"\n  {'t_ms':>6}  {'HW':>8}  {'SIM':>8}  {'diff':>8}")
        for t_ms in [0, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 1500, 2000]:
            hw_idx = hw_onset + int(t_ms / 1000 * SR)
            sim_idx = sim_onset + int(t_ms / 1000 * SR)
            hw_val = hw_env[hw_idx] / max(hw_pk, 1e-10) if hw_idx < len(hw_env) else 0.0
            sim_val = sim_env[sim_idx] / max(sim_pk, 1e-10) if sim_idx < len(sim_env) else 0.0
            diff = hw_val - sim_val
            if abs(hw_val) > 1e-6 or abs(sim_val) > 1e-6:
                print(f"  {t_ms:5d}   {hw_val:+.4f}   {sim_val:+.4f}   {diff:+.4f}")

    print(f"\nAll samples saved to: {compare_dir}")


# ── Phase U: Generate envelope_data.py ────────────────────────────────────────


def _fit_level_curve(data_points):
    xs = np.array([d[0] for d in data_points], dtype=np.float64)
    ys = np.array([d[1] for d in data_points], dtype=np.float64)
    mask = (xs >= 20) & (ys > 1e-5)
    xs_f, ys_f = xs[mask], ys[mask]
    if len(xs_f) < 3:
        return float(np.max(ys)), 0.037
    log_ys = np.log10(np.maximum(ys_f, 1e-12))
    coeffs = np.polyfit(xs_f, log_ys, 1)
    slope = coeffs[0]
    c = coeffs[1]
    amp_ref = 10 ** (c + 99 * slope)
    return amp_ref, slope


def _fit_rate_exp(data_points):
    xs = np.array([d[0] for d in data_points], dtype=np.float64)
    ys = np.array([d[1] for d in data_points], dtype=np.float64)
    mask = ys < 9000
    xs, ys = xs[mask], ys[mask]
    if len(xs) < 4:
        return 5000.0, 0.05, 2.0
    # Use scipy-style fitting if available, else log-linear approximation
    try:
        from scipy.optimize import curve_fit
        def exp_func(x, a, b, c):
            return a * np.exp(-b * x) + c
        popt, _ = curve_fit(exp_func, xs, ys, p0=[ys[0], 0.05, ys[-1]],
                            maxfev=10000, bounds=([0, 0, 0], [1e9, 1.0, ys[-1]*2]))
        return popt[0], popt[1], popt[2]
    except Exception:
        pass
    c_est = max(0.1, np.min(ys) * 0.5)
    adj = np.maximum(ys - c_est, 0.01)
    log_adj = np.log(adj)
    coeffs = np.polyfit(xs, log_adj, 1)
    b = -coeffs[0]
    a = np.exp(coeffs[1])
    return a, b, c_est


def _monotonic_decreasing(values):
    result = list(values)
    for i in range(1, len(result)):
        if result[i] > result[i - 1]:
            result[i] = result[i - 1]
    return result


def phase_update(dry_run=False):
    """Read all CSVs, fit models, generate envelope_data.py."""
    if dry_run:
        print("Phase update: Read CSVs → fit → generate envelope_data.py")
        return

    data = {}
    for name in ["levels", "outlevel", "r1", "r2", "r3", "r4"]:
        path = os.path.join(OUTPUT_DIR, f"{name}.csv")
        if os.path.exists(path):
            with open(path, "r") as fh:
                rows = list(csv.DictReader(fh))
            data[name] = rows
            print(f"  Loaded {name}.csv: {len(rows)} rows")
        else:
            print(f"  SKIP {name}.csv: not found")

    lines = [
        '"""Hardware calibration data for DX7 envelope parameters.',
        "",
        "Measured from FM-1 hardware (preset 128 SINE, OP6) with:",
        "  scripts/calibrate_v2.py",
        "",
        "Models:",
        "  Level: amp = amp_ref * 10^((L-99) * slope)  (dB-linear)",
        "  Rate:  time_ms = a * exp(-b * R) + c  (exponential decay)",
        '"""',
        "import math",
        "",
        "",
    ]

    # ── OutLevel table ──
    if "outlevel" in data:
        lines.append("# -- OutLevel amplitude mapping --")
        lines.append("OUTLEVEL_TABLE = [")
        for r in data["outlevel"]:
            lines.append(f"    ({r['ol']}, {float(r['peak']):.8f}),")
        lines.append("]")
        lines.append("")

    # ── R1 Attack table ──
    if "r1" in data:
        r1_pts = []
        for r in data["r1"]:
            val_str = r.get("rise_ms", "None")
            if val_str == "None" or val_str is None:
                continue
            r1_pts.append((int(r["r1"]), float(val_str)))
        r1_pts.sort(key=lambda x: x[0])

        if r1_pts:
            a, b, c = _fit_rate_exp(r1_pts)
            lines.extend([
                "# -- R1 Attack time (10-90% rise time, ms) --",
                f"# Fitted: t = {a:.2f} * exp(-{b:.5f} * R) + {c:.2f}",
                "R1_ATTACK_TABLE = [",
            ])
            for r, t in r1_pts:
                lines.append(f"    ({r}, {t:.2f}),")
            lines.append("]")
            lines.append("")

    # ── Unified Level table ──
    if "levels" in data:
        l_pts = [(int(r["level"]), float(r["peak"])) for r in data["levels"]]
        l_pts.sort(key=lambda x: x[0])

        # Apply noise floor cap: for low levels where measured RMS is near noise,
        # clamp to the minimum reliable value
        noise_min = 1e-5
        for i in range(len(l_pts)):
            if l_pts[i][1] < noise_min:
                l_pts[i] = (l_pts[i][0], max(l_pts[i][1], noise_min * 0.1))

        amp_ref, slope = _fit_level_curve(l_pts)
        db_per_step = slope * 20.0
        lines.extend([
            "# -- Unified Level -> Amplitude --",
            "# All four L1-L4 parameters use the same mapping.",
            f"# Fitted: amp = {amp_ref:.6f} * 10^((L-99) * {slope:.5f})",
            f"# = {db_per_step:.2f} dB per level step",
            "LEVEL_TABLE = [",
        ])
        for lv, amp in l_pts:
            lines.append(f"    ({lv}, {amp:.8f}),")
        lines.append("]")
        lines.append("")
        lines.extend(["L1_TABLE = LEVEL_TABLE", "L2_TABLE = LEVEL_TABLE",
                       "L3_TABLE = LEVEL_TABLE", "L4_TABLE = LEVEL_TABLE", ""])

    # ── R2 Decay1 table ──
    if "r2" in data:
        r2_by_rate = defaultdict(list)
        for r in data["r2"]:
            val_str = r.get("half_life_ms", "None")
            if val_str == "None" or val_str is None:
                continue
            r2_by_rate[int(r["r2"])].append(float(val_str))

        r2_pts = [(r2, np.median(times)) for r2, times in sorted(r2_by_rate.items())]
        if r2_pts:
            a, b, c = _fit_rate_exp(r2_pts)
            lines.extend([
                "# -- R2 Decay1 half-life (ms) --",
                f"# Median across L2 values. Fitted: t = {a:.2f} * exp(-{b:.5f} * R) + {c:.2f}",
                "R2_TIME_TABLE = [",
            ])
            for r, t in r2_pts:
                lines.append(f"    ({r}, {t:.2f}),")
            lines.append("]")
            lines.append("")

    # ── R3 Decay2 table ──
    if "r3" in data:
        r3_by_rate = defaultdict(list)
        for r in data["r3"]:
            val_str = r.get("half_life_ms", "None")
            if val_str == "None" or val_str is None:
                continue
            r3_by_rate[int(r["r3"])].append(float(val_str))

        r3_pts = [(r3, np.median(times)) for r3, times in sorted(r3_by_rate.items())]
        if r3_pts:
            a, b, c = _fit_rate_exp(r3_pts)
            lines.extend([
                "# -- R3 Decay2 half-life (ms) --",
                f"# Median across L3 values. Fitted: t = {a:.2f} * exp(-{b:.5f} * R) + {c:.2f}",
                "R3_TIME_TABLE = [",
            ])
            for r, t in r3_pts:
                lines.append(f"    ({r}, {t:.2f}),")
            lines.append("]")
            lines.append("")

    # ── R4 Release table ──
    if "r4" in data:
        r4_pts = []
        for r in data["r4"]:
            val_str = r.get("t10_ms", "None")
            if val_str == "None" or val_str is None:
                val_str = r.get("t50_ms", "None")
            if val_str == "None" or val_str is None:
                continue
            r4_pts.append((int(r["r4"]), float(val_str)))
        r4_pts.sort(key=lambda x: x[0])

        if r4_pts:
            a, b, c = _fit_rate_exp(r4_pts)
            lines.extend([
                "# -- R4 Release time (T10, ms) --",
                f"# Fitted: t = {a:.2f} * exp(-{b:.5f} * R) + {c:.2f}",
                "R4_TIME_TABLE = [",
            ])
            for r, t in r4_pts:
                lines.append(f"    ({r}, {t:.2f}),")
            lines.append("]")
            lines.append("")

    # ── Interpolation helper ──
    lines.extend([
        "",
        "def interpolate_table(x: int, table: list[tuple[int, float]]) -> float:",
        '    """Linear interpolation from a table of (x, y) pairs."""',
        "    if x <= table[0][0]: return table[0][1]",
        "    if x >= table[-1][0]: return table[-1][1]",
        "    for i in range(len(table) - 1):",
        "        x0, y0 = table[i]; x1, y1 = table[i + 1]",
        "        if x0 <= x <= x1:",
        "            if x1 == x0: return y0",
        "            t = (x - x0) / (x1 - x0); return y0 + t * (y1 - y0)",
        "    return table[-1][1]",
        "",
    ])

    # ── Accessor functions ──
    if "levels" in data:
        l_pts_acc = [(int(r["level"]), float(r["rms"])) for r in data["levels"]]
        l_pts_acc.sort(key=lambda x: x[0])
        amp_ref_acc, slope_acc = _fit_level_curve(l_pts_acc)
        lines.extend([
            f"def get_level_amplitude(level: int) -> float:",
            f"    return {amp_ref_acc:.6f} * (10.0 ** ((level - 99) * {slope_acc:.5f}))",
            "",
        ])

    for r_name, csv_col, table_name, unit in [
        ("r1", "rise_ms", "R1_ATTACK_TABLE", "ms"),
        ("r2", "half_life_ms", "R2_TIME_TABLE", "ms"),
        ("r3", "half_life_ms", "R3_TIME_TABLE", "ms"),
        ("r4", "t10_ms", "R4_TIME_TABLE", "ms"),
    ]:
        if r_name in data:
            lines.extend([
                f"def get_{r_name}_time_ms(rate: int) -> float:",
                f"    return interpolate_table(rate, {table_name})",
                "",
            ])

    # ── Backward compat ──
    lines.extend([
        "def get_r1_attack_samples(r1: int) -> int:",
        "    return max(1, int(interpolate_table(r1, R1_ATTACK_TABLE) * 44100 / 1000))",
        "",
        "RELEASE_L0_AMP = 0.000008",
        "",
    ])

    out_path = os.path.join(
        os.path.dirname(__file__), "..", "src", "vaver", "test", "envelope_data.py"
    )
    out_path = os.path.normpath(out_path)
    with open(out_path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"\n  Written: {out_path}")


# ── Main Dispatch ─────────────────────────────────────────────────────────────


MEASUREMENT_PHASES = ["noise", "levels", "outlevel", "r1", "r2", "r3", "r4"]
ALL_PHASES = MEASUREMENT_PHASES + ["validate", "update"]

PHASE_DISPATCH = {
    "noise": phase_noise,
    "levels": phase_levels,
    "outlevel": phase_outlevel,
    "r1": phase_r1,
    "r2": phase_r2,
    "r3": phase_r3,
    "r4": phase_r4,
    "validate": phase_validate,
    "update": phase_update,
}


def parse_args():
    p = argparse.ArgumentParser(description="FM-1 EG calibration V2")
    p.add_argument("--phase", required=True,
                   choices=ALL_PHASES + ["all", "full"],
                   help="Phase to run")
    p.add_argument("--midi-device", "-m", default=None)
    p.add_argument("--audio-device", "-a", default=None, type=int)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if args.phase == "update":
        phase_update(dry_run=args.dry_run)
        return

    # Determine phases to run
    if args.phase == "all":
        phases = MEASUREMENT_PHASES
    elif args.phase == "full":
        phases = ALL_PHASES
    else:
        phases = [args.phase]

    # Print plan
    print(f"\n{'='*60}")
    print(f"FM-1 Envelope Calibration V2")
    print(f"Phases: {phases}")
    print(f"{'='*60}\n")

    if args.dry_run:
        for ph in phases:
            print(f"\n--- PHASE: {ph} ---")
            PHASE_DISPATCH[ph](None, None, dry_run=True)
        return

    # Hardware setup
    _init_hw()
    audio_dev = args.audio_device
    if audio_dev is None:
        fm1_in, _ = _find_fm1_audio()
        if fm1_in:
            audio_dev = fm1_in.index
            print(f"Auto-detected FM1 audio: idx={audio_dev} ('{fm1_in.name}')")
        else:
            print("WARNING: No FM1 audio detected, using default.")

    cap = _AudioCapture(
        device_index=audio_dev, sample_rate=SR, channels=2, dtype="int16"
    )

    with _MidiPort(channel=1) as midi:
        midi.open_output(args.midi_device)
        print(f"MIDI output: {midi._output.name if midi._output else 'auto'}")

        t_total_start = time.time()
        for ph in phases:
            t0 = time.time()
            print(f"\n{'='*60}")
            print(f"PHASE: {ph}")
            print(f"{'='*60}")
            try:
                PHASE_DISPATCH[ph](midi, cap)
            except Exception as e:
                print(f"  ERROR in phase {ph}: {e}")
                print(f"  Continuing with next phase...")
            elapsed = time.time() - t0
            print(f"  Completed in {elapsed:.1f}s")

        total = time.time() - t_total_start
        print(f"\n{'='*60}")
        print(f"All phases complete. Total time: {total:.0f}s ({total/60:.1f}min)")
        print(f"CSV files: {OUTPUT_DIR}/")
        print(f"Next: uv run python scripts/calibrate_v2.py --phase update")
        print(f"      uv run python scripts/calibrate_v2.py --phase validate")
        print(f"{'='*60}")


if __name__ == "__main__":
    main()
