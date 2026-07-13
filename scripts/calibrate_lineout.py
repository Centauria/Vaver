"""FM-1 Envelope Generator Calibration via Line Out (analog path).

This script reuses the core calibration logic from calibrate_v2.py but
records via FM-1 Line Out → Realtek Line In (analog path) instead of
FM-1 USB digital output. This avoids the USB transport AM artifacts
(~5%@8kHz, f^2.33 power law) that contaminate USB recordings.

Purpose:
  - Validate existing USB calibration data against clean analog path
  - Re-calibrate if USB data shows systematic偏差 >5%

Phases:
  phase0     — Quick validation: 3 representative configs (fast/slow attack, mid ADSR)
  levels     — Unified L→amplitude mapping (L=0-99, step=5)
  r1         — R1 attack 10-90% rise time
  r2         — R2 decay half-life grid (10 R2 × 3 L2)
  r3         — R3 decay half-life grid (10 R3 × 3 L3)
  r4         — R4 release T10/T50
  all        — Run all measurement phases sequentially
  compare    — Compare Line Out results with USB calibration data

Usage:
  uv run python scripts/calibrate_lineout.py --phase phase0
  uv run python scripts/calibrate_lineout.py --phase all
  uv run python scripts/calibrate_lineout.py --phase compare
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
_find_input_device = None
_MidiPort = None


def _init_hw():
    global _AudioCapture, _find_input_device, _MidiPort
    if _AudioCapture is None:
        from vaver.audio.capture import AudioCapture as AC
        from vaver.audio.device import find_input_device as fid
        from vaver.midi.port import MidiPort as MP

        _AudioCapture = AC
        _find_input_device = fid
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
OUTPUT_DIR = "results/lineout_calibration"

# Recording durations (same as calibrate_v2.py)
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
    # Flush driver-level buffer residual from previous recording
    time.sleep(0.05)
    cap.flush()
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

    The first above-threshold sample is ignored unless it leads to a sustained
    signal (a hold of >= 50 ms). This prevents a short pre-note noise blip from
    being mistaken for note onset, which otherwise places the attack/decay
    measurement at the wrong point and makes fast settings look broken.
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

    Uses Hilbert envelope of bandpass-filtered signal instead of the old
    RMS envelope. The RMS window (0.5 ms) smears fast attacks and biases
    slow-attack measurements by including noise-floor transitions.
    """
    mono = to_mono_f64(frames)
    onset, noise = find_onset(mono, sr)

    # Hilbert envelope via bandpass filtering (carrier = 2093 Hz for 128 SINE)
    from scipy.signal import hilbert, butter, sosfilt
    NYQ = sr / 2.0
    SOS = butter(4, [max(1.0, 2093-1000)/NYQ, min(NYQ-1.0, 2093+1000)/NYQ],
                 btype='band', output='sos')
    env = np.abs(hilbert(sosfilt(SOS, mono)))

    if onset >= len(env):
        return {"rise_ms": None, "peak": 0.0, "onset": onset,
                "reached_steady": False, "noise": noise}

    # Find first significant peak in the attack region (not the hold).
    # For slow attacks (long recordings), restrict to early portion to avoid
    # picking noise spikes in the sustained hold phase.
    search_end = min(len(env), max(onset + int(0.5 * sr), int(0.3 * len(env))))
    peak = float(env[onset:search_end].max())
    peak_idx = int(np.argmax(env[onset:search_end])) + onset

    if peak < noise * 10:
        return {"rise_ms": None, "peak": peak, "onset": onset,
                "reached_steady": False, "noise": noise}

    # Check steady state: tail RMS
    tail_start = max(onset, len(env) - int(0.5 * sr))
    if tail_start < len(env):
        tail_rms = float(np.mean(env[tail_start:]))
        reached_steady = (tail_rms > peak * 0.85)
    else:
        reached_steady = False

    # Find 10% and 90% of peak in the Hilbert envelope
    seg = env[onset:]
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
    """Measure pure-exponential half-life: time from peak to peak*0.5.

    Uses Hilbert envelope of bandpass-filtered signal for consistency
    with random_test.py comparison method.

    The half-life is defined as the time for the envelope to decay from
    its peak to 50% of peak (pure exponential toward 0). This is independent
    of the target level and the audio capture path gain.
    """
    from scipy.signal import hilbert, butter, sosfilt
    mono = to_mono_f64(frames)
    NYQ = sr / 2.0
    SOS = butter(4, [max(1.0, 2093-1000)/NYQ, min(NYQ-1.0, 2093+1000)/NYQ],
                 btype='band', output='sos')
    env_hilbert = np.abs(hilbert(sosfilt(SOS, mono)))
    onset, _ = find_onset(mono, sr)
    env = env_hilbert

    peak_end = min(len(env), onset + int(0.3 * sr))
    if peak_end <= onset:
        return None

    peak_idx = int(onset + np.argmax(env[onset:peak_end]))
    peak_val = float(env[peak_idx])

    if peak_val < 1e-8:
        return None

    # Pure exponential: half-life = time from peak to peak*0.5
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
    unreliable because find_onset latency varies between recordings, which makes
    medium-fast releases appear instant (T10=0) on the new PC.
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

    sustain = plateau
    search_start = note_off_sample
    seg = env[search_start:]

    t10 = np.where(seg < sustain * 0.1)[0]
    t50 = np.where(seg < sustain * 0.5)[0]

    result = {"sustain": sustain}
    result["t10_ms"] = float(t10[0]) / sr * 1000 if len(t10) > 0 else None
    result["t50_ms"] = float(t50[0]) / sr * 1000 if len(t50) > 0 else None
    return result


def steady_state_hilbert(frames, start_s=1.0, sr=SR):
    """Measure Hilbert envelope median in steady-state window."""
    from scipy.signal import hilbert, butter, sosfilt
    mono = to_mono_f64(frames)
    NYQ = sr / 2.0
    SOS = butter(4, [max(1.0, 2093-1000)/NYQ, min(NYQ-1.0, 2093+1000)/NYQ],
                 btype='band', output='sos')
    env = np.abs(hilbert(sosfilt(SOS, mono)))
    a = int(start_s * sr)
    b = min(len(env), int((start_s + 0.5) * sr))
    if b <= a:
        return 0.0
    return float(np.median(env[a:b]))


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


# ── Phase 0: Quick Validation ────────────────────────────────────────────────

# Three representative configurations from HANDOFF.md
PHASE0_CONFIGS = {
    "A_fast_attack": {
        "desc": "Fast attack (R1=99, L1=99) — 0.6ms rise time",
        "params": {
            _P["r1"]: 99, _P["l1"]: 99,
            _P["r2"]: 0,  _P["l2"]: 99,
            _P["r3"]: 0,  _P["l3"]: 99,
            _P["r4"]: 0,  _P["l4"]: 0,
            _P["ol"]: 99,
        },
        "duration": 8,
        "note_off_time": None,
        "measure": "attack",
    },
    "B_slow_attack": {
        "desc": "Slow attack (R1=0, L1=99) — 25.4s rise time",
        "params": {
            _P["r1"]: 0,  _P["l1"]: 99,
            _P["r2"]: 0,  _P["l2"]: 99,
            _P["r3"]: 0,  _P["l3"]: 99,
            _P["r4"]: 0,  _P["l4"]: 0,
            _P["ol"]: 99,
        },
        "duration": 90,
        "note_off_time": None,
        "measure": "attack",
    },
    "C_mid_adsr": {
        "desc": "Mid ADSR (R1=50, L1=50, R2=30, L2=50, R3=0, L3=50, R4=30, L4=0)",
        "params": {
            _P["r1"]: 50, _P["l1"]: 50,
            _P["r2"]: 30, _P["l2"]: 50,
            _P["r3"]: 0,  _P["l3"]: 50,
            _P["r4"]: 30, _P["l4"]: 0,
            _P["ol"]: 99,
        },
        "duration": 15,
        "note_off_time": 5.0,
        "measure": "full_adsr",
    },
}


def phase0_validate(midi, cap, dry_run=False):
    """Quick validation: 3 representative configs, compare with USB data.

    Returns dict of results for comparison.
    """
    if dry_run:
        print("Phase 0: Quick validation with 3 representative configs")
        for name, cfg in PHASE0_CONFIGS.items():
            print(f"  {name}: {cfg['desc']}")
        return

    results = {}
    for name, cfg in PHASE0_CONFIGS.items():
        print(f"\n  Config: {name}")
        print(f"  {cfg['desc']}")

        kill_notes(midi)
        send_params(midi, cfg["params"])

        frames = record(midi, cap, duration=cfg["duration"],
                        note_off_time=cfg.get("note_off_time"))
        save_wav(cap, frames, f"phase0_{name}.wav")

        if cfg["measure"] == "attack":
            attack = measure_attack(frames)
            results[name] = {
                "rise_ms": attack.get("rise_ms"),
                "peak": attack.get("peak"),
                "reached_steady": attack.get("reached_steady"),
            }
            rise_ms = attack.get('rise_ms')
            print(f"  rise_ms={rise_ms:.1f}" if rise_ms is not None else "  rise_ms=None")
            print(f"  peak={attack.get('peak'):.6f}")
            print(f"  steady={attack.get('reached_steady')}")
        elif cfg["measure"] == "full_adsr":
            attack = measure_attack(frames)
            note_off_t = cfg.get("note_off_time", 5.0)
            release = measure_release_t10_t50(frames, note_off_t)
            results[name] = {
                "rise_ms": attack.get("rise_ms"),
                "peak": attack.get("peak"),
                "t10_ms": release.get("t10_ms"),
                "sustain": release.get("sustain"),
            }
            rise_ms = attack.get('rise_ms')
            t10_ms = release.get('t10_ms')
            print(f"  rise_ms={rise_ms:.1f}" if rise_ms is not None else "  rise_ms=None")
            print(f"  peak={attack.get('peak'):.6f}")
            print(f"  t10_ms={t10_ms:.1f}" if t10_ms is not None else "  t10_ms=None")
            print(f"  sustain={release.get('sustain'):.6f}")

    write_csv("phase0_validate.csv",
              ["config", "rise_ms", "peak", "t10_ms", "sustain", "reached_steady"],
              [{"config": name,
                "rise_ms": f"{r.get('rise_ms', 'None')}" if r.get('rise_ms') is not None else "None",
                "peak": f"{r.get('peak', 0):.8f}",
                "t10_ms": f"{r.get('t10_ms', 'None')}" if r.get('t10_ms') is not None else "None",
                "sustain": f"{r.get('sustain', 0):.8f}",
                "reached_steady": str(r.get('reached_steady', ''))}
               for name, r in results.items()])

    return results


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
        rms = steady_state_hilbert(frames, start_s=0.5)
        peak = peak_amplitude(frames)
        save_wav(cap, frames, f"level_{lv:02d}.wav")
        results.append({"level": lv, "rms": f"{rms:.8f}", "peak": f"{peak:.8f}"})
        print(f"  [{i+1:2d}/{total}] L={lv:2d}  RMS={rms:.6f}  peak={peak:.6f}")

    write_csv("levels.csv", ["level", "rms", "peak"], results)


# ── Phase 2: R1 Attack ───────────────────────────────────────────────────────


def phase_r1(midi, cap, dry_run=False):
    """Measure R1 10-90% rise time.

    Config: R1=X, L1=99, R2=0, L2=99, R3=0, L3=99, R4=0, L4=0, OL=99
    """
    r1_vals = [0,5,10,15,20,25,30,32,34,36,38,40,42,45,48,50,52,55,58,60,65,67,70,75,77,80,85,90,99]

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


# ── Phase 3: R2 Decay1 ───────────────────────────────────────────────────────


def phase_r2(midi, cap, dry_run=False):
    """Measure R2 decay half-life (grid: 10 R2 × 3 L2).

    Config: R1=99, L1=99, R2=X, L2=Y, R3=0, L3=Y, R4=0, L4=0, OL=99
    """
    r2_vals = [10, 20, 30, 40, 50, 60, 70, 80, 90, 99]
    l2_vals = [25, 50, 75]

    if dry_run:
        print(f"Phase r2: {len(r2_vals)}×{len(l2_vals)}={len(r2_vals)*len(l2_vals)} combos")
        return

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
            write_csv("r2.csv", ["r2", "l2", "half_life_ms"], results)


# ── Phase 4: R3 Decay2 ───────────────────────────────────────────────────────


def phase_r3(midi, cap, dry_run=False):
    """Measure R3 decay half-life (grid: 10 R3 × 3 L3).

    Config: R1=99, L1=99, R2=99, L2=99, R3=X, L3=Y, R4=0, L4=Y, OL=99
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


# ── Phase 5: R4 Release ──────────────────────────────────────────────────────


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


# ── Compare with USB data ────────────────────────────────────────────────────


def phase_compare(dry_run=False):
    """Compare Line Out calibration results with USB calibration data.

    Reads from both results/lineout_calibration/ and results/eg_calibration/.
    """
    if dry_run:
        print("Phase compare: Compare Line Out vs USB calibration data")
        return

    usb_dir = "results/eg_calibration"
    lo_dir = OUTPUT_DIR

    comparisons = []

    # Compare levels
    usb_levels = os.path.join(usb_dir, "levels.csv")
    lo_levels = os.path.join(lo_dir, "levels.csv")
    if os.path.exists(usb_levels) and os.path.exists(lo_levels):
        with open(usb_levels) as f:
            usb_rows = {int(r["level"]): float(r["rms"]) for r in csv.DictReader(f)}
        with open(lo_levels) as f:
            lo_rows = {int(r["level"]): float(r["rms"]) for r in csv.DictReader(f)}

        print("\n  Level comparison (USB vs Line Out):")
        print(f"  {'L':>4}  {'USB':>10}  {'LineOut':>10}  {'Diff%':>8}")
        for lv in sorted(set(usb_rows.keys()) & set(lo_rows.keys())):
            usb_val = usb_rows[lv]
            lo_val = lo_rows[lv]
            if usb_val > 1e-8:
                diff_pct = (lo_val - usb_val) / usb_val * 100
            else:
                diff_pct = 0.0
            comparisons.append({"param": "level", "value": lv,
                                "usb": usb_val, "lineout": lo_val,
                                "diff_pct": diff_pct})
            if lv % 20 == 0 or lv == 99:
                print(f"  {lv:4d}  {usb_val:10.6f}  {lo_val:10.6f}  {diff_pct:+8.2f}%")

    # Compare R1
    usb_r1 = os.path.join(usb_dir, "r1.csv")
    lo_r1 = os.path.join(lo_dir, "r1.csv")
    if os.path.exists(usb_r1) and os.path.exists(lo_r1):
        with open(usb_r1) as f:
            usb_rows = {int(r["r1"]): r for r in csv.DictReader(f)}
        with open(lo_r1) as f:
            lo_rows = {int(r["r1"]): r for r in csv.DictReader(f)}

        print("\n  R1 Attack comparison (USB vs Line Out):")
        print(f"  {'R1':>4}  {'USB_ms':>10}  {'LO_ms':>10}  {'Diff%':>8}")
        for r1 in sorted(set(usb_rows.keys()) & set(lo_rows.keys())):
            usb_ms = usb_rows[r1].get("rise_ms", "None")
            lo_ms = lo_rows[r1].get("rise_ms", "None")
            if usb_ms != "None" and lo_ms != "None":
                usb_val = float(usb_ms)
                lo_val = float(lo_ms)
                if usb_val > 0.1:
                    diff_pct = (lo_val - usb_val) / usb_val * 100
                else:
                    diff_pct = 0.0
                comparisons.append({"param": "r1", "value": r1,
                                    "usb": usb_val, "lineout": lo_val,
                                    "diff_pct": diff_pct})
                if r1 in [0, 10, 20, 30, 50, 70, 99]:
                    print(f"  {r1:4d}  {usb_val:10.1f}  {lo_val:10.1f}  {diff_pct:+8.2f}%")

    # Compare R2
    usb_r2 = os.path.join(usb_dir, "r2.csv")
    lo_r2 = os.path.join(lo_dir, "r2.csv")
    if os.path.exists(usb_r2) and os.path.exists(lo_r2):
        with open(usb_r2) as f:
            usb_rows = {(int(r["r2"]), int(r["l2"])): r for r in csv.DictReader(f)}
        with open(lo_r2) as f:
            lo_rows = {(int(r["r2"]), int(r["l2"])): r for r in csv.DictReader(f)}

        print("\n  R2 Decay1 comparison (USB vs Line Out):")
        print(f"  {'R2':>4}  {'L2':>4}  {'USB_ms':>10}  {'LO_ms':>10}  {'Diff%':>8}")
        for key in sorted(set(usb_rows.keys()) & set(lo_rows.keys())):
            r2, l2 = key
            usb_ms = usb_rows[key].get("half_life_ms", "None")
            lo_ms = lo_rows[key].get("half_life_ms", "None")
            if usb_ms != "None" and lo_ms != "None":
                usb_val = float(usb_ms)
                lo_val = float(lo_ms)
                if usb_val > 0.1:
                    diff_pct = (lo_val - usb_val) / usb_val * 100
                else:
                    diff_pct = 0.0
                comparisons.append({"param": "r2", "value": f"{r2}_{l2}",
                                    "usb": usb_val, "lineout": lo_val,
                                    "diff_pct": diff_pct})
                if r2 in [10, 30, 50, 70, 99] and l2 == 50:
                    print(f"  {r2:4d}  {l2:4d}  {usb_val:10.1f}  {lo_val:10.1f}  {diff_pct:+8.2f}%")

    # Compare R4
    usb_r4 = os.path.join(usb_dir, "r4.csv")
    lo_r4 = os.path.join(lo_dir, "r4.csv")
    if os.path.exists(usb_r4) and os.path.exists(lo_r4):
        with open(usb_r4) as f:
            usb_rows = {int(r["r4"]): r for r in csv.DictReader(f)}
        with open(lo_r4) as f:
            lo_rows = {int(r["r4"]): r for r in csv.DictReader(f)}

        print("\n  R4 Release comparison (USB vs Line Out):")
        print(f"  {'R4':>4}  {'USB_ms':>10}  {'LO_ms':>10}  {'Diff%':>8}")
        for r4 in sorted(set(usb_rows.keys()) & set(lo_rows.keys())):
            usb_ms = usb_rows[r4].get("t10_ms", "None")
            lo_ms = lo_rows[r4].get("t10_ms", "None")
            if usb_ms != "None" and lo_ms != "None":
                usb_val = float(usb_ms)
                lo_val = float(lo_ms)
                if usb_val > 0.1:
                    diff_pct = (lo_val - usb_val) / usb_val * 100
                else:
                    diff_pct = 0.0
                comparisons.append({"param": "r4", "value": r4,
                                    "usb": usb_val, "lineout": lo_val,
                                    "diff_pct": diff_pct})
                if r4 in [0, 10, 20, 30, 50, 70, 99]:
                    print(f"  {r4:4d}  {usb_val:10.1f}  {lo_val:10.1f}  {diff_pct:+8.2f}%")

    # Summary
    if comparisons:
        diffs = [abs(c["diff_pct"]) for c in comparisons]
        print(f"\n  Summary:")
        print(f"  Total comparisons: {len(comparisons)}")
        print(f"  Mean |diff|: {np.mean(diffs):.2f}%")
        print(f"  Max |diff|: {np.max(diffs):.2f}%")
        print(f"  Median |diff|: {np.median(diffs):.2f}%")

        threshold = 5.0
        outliers = [c for c in comparisons if abs(c["diff_pct"]) > threshold]
        if outliers:
            print(f"\n  Outliers (>{threshold}%):")
            for c in outliers[:10]:
                print(f"    {c['param']}={c['value']}: {c['diff_pct']:+.2f}%")
        else:
            print(f"\n  All differences within {threshold}% — USB data is valid.")

    write_csv("compare_usb_vs_lineout.csv",
              ["param", "value", "usb", "lineout", "diff_pct"],
              comparisons)


# ── Phase U: Generate envelope_data.py from Line Out data ────────────────────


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


def phase_update(midi=None, cap=None, dry_run=False):
    """Read all CSVs from Line Out calibration, fit models, generate envelope_data.py."""
    if dry_run:
        print("Phase update: Read Line Out CSVs → fit → generate envelope_data.py")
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
        "  scripts/calibrate_lineout.py (Line Out analog path)",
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
        l_pts = [(int(r["level"]), float(r["rms"])) for r in data["levels"]]
        l_pts.sort(key=lambda x: x[0])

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
        from collections import defaultdict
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
        from collections import defaultdict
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


MEASUREMENT_PHASES = ["phase0", "levels", "r1", "r2", "r3", "r4"]
ALL_PHASES = MEASUREMENT_PHASES + ["compare", "update"]

PHASE_DISPATCH = {
    "phase0": phase0_validate,
    "levels": phase_levels,
    "r1": phase_r1,
    "r2": phase_r2,
    "r3": phase_r3,
    "r4": phase_r4,
    "compare": phase_compare,
    "update": phase_update,
}


def parse_args():
    p = argparse.ArgumentParser(description="FM-1 EG calibration via Line Out")
    p.add_argument("--phase", required=True,
                   choices=ALL_PHASES + ["all"],
                   help="Phase to run")
    p.add_argument("--midi-device", "-m", default=None)
    p.add_argument("--audio-device", "-a", default="Rubix",
                   help="Audio input device name pattern (default: Rubix)")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def detect_lineout_device(audio_pattern: str = "Rubix"):
    """Find the audio input device for FM-1 capture.

    Uses name-based matching. Tries the given pattern, then fallbacks.
    """
    _init_hw()
    dev = _find_input_device(audio_pattern)
    if dev is None:
        dev = _find_input_device("Rubix")
    if dev is None:
        dev = _find_input_device("FM-1")
    if dev is None:
        dev = _find_input_device("Realtek")
    if dev is None:
        raise RuntimeError(
            f"Audio input matching '{audio_pattern}' not found.\n"
            "Use --audio-device to specify an alternative pattern."
        )
    print(f"Audio input: idx={dev.index} [{dev.name}]")
    return dev.index


def main():
    args = parse_args()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Determine phases to run
    if args.phase == "all":
        phases = MEASUREMENT_PHASES
    else:
        phases = [args.phase]

    # Print plan
    print(f"\n{'='*60}")
    print(f"FM-1 Envelope Calibration via Line Out")
    print(f"Phases: {phases}")
    print(f"Output: {OUTPUT_DIR}/")
    print(f"{'='*60}\n")

    if args.dry_run:
        for ph in phases:
            print(f"\n--- PHASE: {ph} ---")
            if ph == "compare":
                PHASE_DISPATCH[ph](dry_run=True)
            else:
                PHASE_DISPATCH[ph](None, None, dry_run=True)
        return

    # Hardware setup
    _init_hw()
    audio_dev = detect_lineout_device(args.audio_device)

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
                if ph == "compare":
                    PHASE_DISPATCH[ph]()
                else:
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
        print(f"Next: uv run python scripts/calibrate_lineout.py --phase compare")
        print(f"{'='*60}")


if __name__ == "__main__":
    main()
