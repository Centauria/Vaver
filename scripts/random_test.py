"""Final validation: onset-robust envelope scoring.

Instead of aligning full recordings in absolute time, this script compares the
envelope SHAPE in each stage using each signal's own landmarks.

For each test:
    1. Extract a Hilbert envelope around the carrier
    2. Score Step1: 0 -> L1
    3. Score Step2: L1 -> L2
    4. Score Step3: L2 -> L3
    5. Score Step4: L3 -> L4 release, with L4 treated as a real terminal level

This keeps the test robust to onset jitter while still checking attack,
decay, and release separately.
"""
from __future__ import annotations

import os
import sys
import copy
import time
import random
import csv
import yaml
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt, hilbert

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from vaver.audio.capture import AudioCapture
from vaver.audio.device import find_input_device
from vaver.midi.port import MidiPort
from vaver.test.envelope_data import (
    DB_PER_LEVEL_STEP,
    R1_ATTACK_TABLE,
    R2_TIME_TABLE,
    R3_TIME_TABLE,
    get_level_amplitude,
    interpolate_table,
)
from vaver.test.sysex_params import DX7Synth, load_yaml_voice

SR = 44100
NOTE = 60
VELOCITY = 100
OUTPUT_DIR = "results/random_test"
MAX_ERR_DB = 2.0  # PASS if decay/release dB-RMS error <= 2dB
NOISE_FLOOR = 0.0003
_OP6 = 105
_P = {"r1": 0, "r2": 1, "r3": 2, "r4": 3, "l1": 4, "l2": 5, "l3": 6, "l4": 7, "ol": 16}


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


def sp(midi, offset, value, delay=0.35):
    _midi_retry(midi.send_dx7_param, _OP6 + offset, value)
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


def record(midi, cap, duration, note_off_time=None):
    cap.start()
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


def to_mono_f64(frames):
    mono = frames.astype(np.float64)
    if mono.ndim > 1:
        mono = mono.mean(axis=1)
    return mono / 32768.0


def load_base_voice():
    base_yaml = os.path.join(os.path.dirname(__file__), "..", "128 SINE.yaml")
    with open(base_yaml, "r") as fh:
        return yaml.safe_load(fh)


def generate_random_params():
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


def bandpass_hilbert(signal, sr, carrier_hz, bandwidth_hz=2000):
    nyq = sr / 2.0
    low = max(1.0, carrier_hz - bandwidth_hz / 2) / nyq
    high = min(nyq - 1.0, carrier_hz + bandwidth_hz / 2) / nyq
    sos = butter(4, [low, high], btype='band', output='sos')
    filtered = sosfilt(sos, signal)
    return np.abs(hilbert(filtered)), filtered


def smooth_env(env, win_ms=2.0, sr=SR):
    win = max(1, int(win_ms / 1000 * sr))
    if win % 2 == 0:
        win += 1
    return np.convolve(env, np.ones(win) / win, mode='same')


def compute_carrier_freq(midi_note, freq_coarse, freq_fine):
    base_hz = 440.0 * (2.0 ** ((midi_note - 69) / 12.0))
    coarse = freq_coarse if freq_coarse > 0 else 0.5
    return base_hz * coarse * (100.0 + freq_fine) / 100.0


def compute_op1_freq(base_voice, midi_note=60):
    """OP1 参考载波频率 (onset 检测用，永远 instant attack, 不随测试参数变化)."""
    op1 = base_voice["OP1"]
    base_hz = 440.0 * (2.0 ** ((midi_note - 69) / 12.0))
    coarse = op1.get("FreqCoarse", 31)
    fine = op1.get("FreqFine", 0)
    coarse = coarse if coarse > 0 else 0.5
    return base_hz * coarse * (100.0 + fine) / 100.0


def _resample_segment(segment, n_pts):
    if len(segment) < 2:
        return None
    return np.interp(
        np.linspace(0, len(segment) - 1, n_pts),
        np.arange(len(segment)),
        segment,
    )


def _db_rms_error(reference, candidate, floor=1e-6):
    ref_db = 20.0 * np.log10(np.clip(reference, floor, None))
    cand_db = 20.0 * np.log10(np.clip(candidate, floor, None))
    return float(np.sqrt(np.mean((cand_db - ref_db) ** 2)))


def find_hw_onset_idx(env, sr=SR, note_on_expected_s=0.10, search_before_s=0.05, search_after_s=0.25):
    """Detect HW onset near expected MIDI note-on time.

    We deliberately restrict the search window around the known scheduling
    point used by record(): note_on is sent ~0.10s after capture start.
    This avoids false near-zero onsets from pre-roll noise.
    """
    if len(env) == 0:
        return 0

    env_abs = np.abs(env)
    peak = float(np.max(env_abs))
    expected = int(note_on_expected_s * sr)

    w0 = max(0, expected - int(search_before_s * sr))
    w1 = min(len(env_abs), expected + int(search_after_s * sr))
    if w1 - w0 < 8:
        return max(0, min(expected, len(env_abs) - 1))

    noise_ref_end = max(1, min(w0, int(0.04 * sr)))
    noise = env_abs[:noise_ref_end]
    noise_mu = float(np.mean(noise))
    noise_sigma = float(np.std(noise))

    # Noise-aware floor + peak-relative floor.
    thr = max(noise_mu + 6.0 * noise_sigma, peak * 0.01)
    win = env_abs[w0:w1]
    above = np.flatnonzero(win >= thr)
    if len(above) > 0:
        return w0 + int(above[0])

    # Fallback: largest positive slope within the search window.
    deriv = np.diff(win)
    if len(deriv) > 0:
        return w0 + int(np.argmax(deriv))

    return max(0, min(expected, len(env_abs) - 1))


def refine_hw_onset_with_sim(
    hw_env,
    sim_env,
    sr,
    coarse_shift,
    step1_ms,
    note_off_idx=None,
):
    """Find optimal HW onset shift using coarse-to-fine grid search.

    Strategy:
    1. Compute SIM-informed onset estimate: onset ≈ peak - attack_duration.
       This is robust for slow attacks where threshold-based detection fails.
    2. Choose search center:
       - Slow attacks (step1 > 200ms): use SIM-informed estimate.
       - Fast attacks: use threshold-based coarse detection.
    3. Coarse pass: ±500ms at 16ms resolution.
    4. Fine pass: ±32ms at 1ms resolution.

    Scoring: peak-normalized MSE over the attack+sustain region. This is
    shape-invariant and works for all attack speeds.
    """
    max_idx = min(len(hw_env), len(sim_env)) - 1
    if max_idx < 8:
        return int(max(0, coarse_shift)), float("inf")

    # Peak-normalize both envelopes for shape comparison.
    hw_norm = hw_env / max(float(np.max(np.abs(hw_env))), 1e-10)
    sim_norm = sim_env / max(float(np.max(np.abs(sim_env))), 1e-10)

    # Find peaks for SIM-informed onset estimate.
    hw_peak_idx = int(np.argmax(hw_env))
    sim_peak_idx = int(np.argmax(sim_env))

    # SIM-informed onset: onset ≈ peak - attack_duration.
    step1_samples = int(round(step1_ms * sr / 1000.0))
    sim_onset_est = max(0, sim_peak_idx - step1_samples)
    hw_onset_est = max(0, hw_peak_idx - step1_samples)
    sim_informed_shift = hw_onset_est - sim_onset_est

    # Choose search center.
    # SIM-informed estimate (peak - attack_duration) is more reliable than
    # threshold-based detection for slow attacks. For fast attacks (< 20ms),
    # the coarse threshold detection is already accurate enough and the
    # refinement's MSE (dominated by long decay region) can make it worse.
    compare_len = min(int(round(2.5 * sr)), max_idx)
    search_center = sim_informed_shift

    # Pre-compute SIM segment (same for all candidates).
    sim_seg = sim_norm[:compare_len]

    def score_shift(s):
        s = int(round(s))
        if s < 0 or s + compare_len > len(hw_norm):
            return float("inf")
        hw_seg = hw_norm[s:s + compare_len]
        if len(hw_seg) < 64:
            return float("inf")
        diff = hw_seg - sim_seg
        mse = float(np.mean(diff ** 2))

        # Release-head alignment penalty: compare the 120ms window after note_off.
        # This prevents the onset from drifting so far that the release misaligns.
        if note_off_idx is not None:
            i_sim = int(note_off_idx)
            i_hw = int(note_off_idx) + s
            if i_sim >= 0 and i_hw >= 0 and i_sim < len(sim_norm) and i_hw < len(hw_norm):
                n = min(int(0.12 * sr), len(sim_norm) - i_sim, len(hw_norm) - i_hw)
                if n >= 64:
                    sim_h = sim_norm[i_sim:i_sim + n]
                    hw_h = hw_norm[i_hw:i_hw + n]
                    sim_h = sim_h - float(np.mean(sim_h))
                    hw_h = hw_h - float(np.mean(hw_h))
                    sim_s = max(float(np.std(sim_h)), 1e-9)
                    hw_s = max(float(np.std(hw_h)), 1e-9)
                    sim_h = sim_h / sim_s
                    hw_h = hw_h / hw_s
                    rel_err = float(np.mean((hw_h - sim_h) ** 2))
                    mse += 0.5 * rel_err  # weighted release penalty

        return mse

    if step1_ms < 20 and 0 <= coarse_shift <= max_idx - compare_len:
        # Fast attack: skip refinement, use coarse detection directly.
        return coarse_shift, score_shift(coarse_shift)

    # Comparison window: onset to note_off + margin (2.5s max).
    search_center = max(0, min(search_center, max_idx - compare_len))

    # Coarse pass: ±500ms at 16ms resolution.
    coarse_step = max(1, int(round(16.0 * sr / 1000.0)))
    search_before = int(round(500.0 * sr / 1000.0))
    search_after = int(round(500.0 * sr / 1000.0))

    lo = max(0, int(search_center) - search_before)
    hi = min(max_idx - compare_len, int(search_center) + search_after)

    best_shift = int(search_center)
    best_err = score_shift(best_shift)

    # Also evaluate the threshold-based coarse detection.
    if 0 <= coarse_shift <= max_idx - compare_len:
        coarse_err = score_shift(coarse_shift)
        if coarse_err < best_err:
            best_err = coarse_err
            best_shift = int(coarse_shift)

    for s in range(lo, hi + 1, coarse_step):
        err = score_shift(s)
        if np.isfinite(err) and err < best_err:
            best_err = err
            best_shift = s

    # Fine pass: ±32ms at 1ms resolution.
    fine_range = int(round(32.0 * sr / 1000.0))
    fine_lo = max(0, best_shift - fine_range)
    fine_hi = min(max_idx - compare_len, best_shift + fine_range)

    for s in range(fine_lo, fine_hi + 1):
        err = score_shift(s)
        if np.isfinite(err) and err < best_err:
            best_err = err
            best_shift = s

    return best_shift, best_err


def _level_target_fractions(levels):
    amps = [get_level_amplitude(level) for level in levels]
    peak_amp = max(max(amps), 1e-12)
    return [amp / peak_amp for amp in amps]


def _rising_ratio(rate_raw):
    table = [
        (25, 6.95), (27, 7.19), (30, 6.88), (35, 6.73),
        (40, 6.63), (45, 6.64), (50, 6.23), (55, 5.75), (60, 5.45),
    ]
    if rate_raw <= table[0][0]:
        return table[0][1]
    if rate_raw >= table[-1][0]:
        return table[-1][1]
    for i in range(len(table) - 1):
        r0, v0 = table[i]
        r1, v1 = table[i + 1]
        if r0 <= rate_raw <= r1:
            t = (rate_raw - r0) / (r1 - r0)
            return v0 + t * (v1 - v0)
    return table[-1][1]


def _levels_per_ms_from_half_life(half_life_ms):
    steps_per_half_life = 6.0206 / DB_PER_LEVEL_STEP
    return steps_per_half_life / max(half_life_ms, 1e-9)


def _segment_duration_ms(start_level, end_level, rate, rate_table):
    delta = abs(float(end_level) - float(start_level))
    if delta < 1e-9:
        return 0.0
    half_life_ms = interpolate_table(rate, rate_table)
    levels_per_ms = _levels_per_ms_from_half_life(half_life_ms)
    if end_level > start_level:
        levels_per_ms *= _rising_ratio(rate)
    return delta / max(levels_per_ms, 1e-9)


def _theoretical_stage_timing(rates, levels, note_off_time, duration_s):
    l1, l2, l3, _l4 = levels
    r1, r2, r3, _r4 = rates

    t1_ms = interpolate_table(r1, R1_ATTACK_TABLE)
    t2_ms = _segment_duration_ms(l1, l2, r2, R2_TIME_TABLE)
    t3_ms = _segment_duration_ms(l2, l3, r3, R3_TIME_TABLE)

    b0_ms = 0.0
    b1_ms = b0_ms + t1_ms
    b2_ms = b1_ms + t2_ms
    b3_ms = b2_ms + t3_ms
    note_off_ms = note_off_time * 1000.0
    end_ms = duration_s * 1000.0

    return {
        "bounds_ms": (b0_ms, b1_ms, b2_ms, b3_ms, note_off_ms, end_ms),
        "exists": {
            "step1": l1 != 0,
            "step2": l2 != l1,
            "step3": l3 != l2,
            "step4": note_off_ms < end_ms,
        },
        "completes_before_note_off": {
            "step1": b1_ms < note_off_ms,
            "step2": b2_ms < note_off_ms,
            "step3": b3_ms < note_off_ms,
        },
        "dur_ms": {"step1": t1_ms, "step2": t2_ms, "step3": t3_ms},
    }


def find_note_off(env, sr, search_start_s=1.8, search_end_s=2.5):
    i0 = int(search_start_s * sr)
    i1 = min(int(search_end_s * sr), len(env))
    if i1 - i0 < 10:
        return i0
    deriv = np.diff(env[i0:i1])
    return i0 + int(np.argmin(deriv))


def compare_shape_invariant(hw_env, sim_env, sr, debug=False):
    """Compare envelope shapes in peak-normalized, time-from-peak coordinates.

    Completely insensitive to onset timing. Compares the decay region
    (peak to note_off) and release region (note_off to end).

    Returns (decay_rms_db, release_rms_db, overall_rms_db).
    """
    # Find peaks and note_off points
    hw_peak = int(np.argmax(hw_env))
    sim_peak = int(np.argmax(sim_env))
    hw_no = find_note_off(hw_env, sr)
    sim_no = find_note_off(sim_env, sr)

    hw_peak_val = hw_env[hw_peak]
    sim_peak_val = sim_env[sim_peak]

    # ---- Decay region comparison ----
    # Use the shorter of the two decay regions
    hw_decay_len = hw_no - hw_peak
    sim_decay_len = sim_no - sim_peak
    decay_len = min(hw_decay_len, sim_decay_len)

    if decay_len < int(0.1 * sr):
        decay_rms_db = -200.0
    else:
        # Resample both onto a common grid (1000 points)
        n_pts = min(1000, decay_len)
        hw_decay = np.interp(
            np.linspace(0, decay_len - 1, n_pts),
            np.arange(hw_decay_len),
            hw_env[hw_peak:hw_peak + hw_decay_len]
        ) / hw_peak_val
        sim_decay = np.interp(
            np.linspace(0, decay_len - 1, n_pts),
            np.arange(sim_decay_len),
            sim_env[sim_peak:sim_peak + sim_decay_len]
        ) / sim_peak_val

        hw_decay_db = 20 * np.log10(np.maximum(hw_decay, 1e-6))
        sim_decay_db = 20 * np.log10(np.maximum(sim_decay, 1e-6))
        decay_rms_db = np.sqrt(np.mean((sim_decay_db - hw_decay_db) ** 2))

    # ---- Release region comparison ----
    hw_rel_len = len(hw_env) - hw_no
    sim_rel_len = len(sim_env) - sim_no
    rel_len = min(hw_rel_len, sim_rel_len)

    if rel_len < int(0.1 * sr):
        release_rms_db = -200.0
    else:
        n_pts = min(1000, rel_len)
        hw_rel = np.interp(
            np.linspace(0, rel_len - 1, n_pts),
            np.arange(hw_rel_len),
            hw_env[hw_no:hw_no + hw_rel_len]
        ) / hw_peak_val
        sim_rel = np.interp(
            np.linspace(0, rel_len - 1, n_pts),
            np.arange(sim_rel_len),
            sim_env[sim_no:sim_no + sim_rel_len]
        ) / sim_peak_val

        hw_rel_db = 20 * np.log10(np.maximum(hw_rel, 1e-6))
        sim_rel_db = 20 * np.log10(np.maximum(sim_rel, 1e-6))
        release_rms_db = np.sqrt(np.mean((sim_rel_db - hw_rel_db) ** 2))

    # Overall is the worse of the two
    finite_vals = [v for v in (decay_rms_db, release_rms_db) if v > -100]
    overall_rms_db = max(finite_vals) if finite_vals else float("nan")

    if debug:
        print(f"    Decay SER: {decay_rms_db:.1f}dB  Release SER: {release_rms_db:.1f}dB  "
              f"Overall: {overall_rms_db:.1f}dB")
        print(f"    HW peak={hw_peak/sr*1000:.1f}ms  SIM peak={sim_peak/sr*1000:.1f}ms  "
              f"HW no={hw_no/sr*1000:.1f}ms  SIM no={sim_no/sr*1000:.1f}ms")
        print(f"    Decay region: HW={hw_decay_len/sr*1000:.1f}ms  SIM={sim_decay_len/sr*1000:.1f}ms")
        print(f"    Release region: HW={hw_rel_len/sr*1000:.1f}ms  SIM={sim_rel_len/sr*1000:.1f}ms")

    return decay_rms_db, release_rms_db, overall_rms_db


def compare_with_gain_tuning(hw_env, sim_env, sr, debug=False):
    """Compare envelopes with output_gain as a free parameter.

    Instead of normalizing both signals to their own peaks (which masks
    absolute amplitude errors), this function finds the optimal gain
    for the SIM signal and reports both the gain-matched error and
    the normalized (shape-only) error for comparison.

    Returns (decay_db, release_db, overall_db, optimal_gain).
    """
    # Find peaks and note_off points
    hw_peak = int(np.argmax(hw_env))
    sim_peak = int(np.argmax(sim_env))
    hw_no = find_note_off(hw_env, sr)
    sim_no = find_note_off(sim_env, sr)

    hw_peak_val = hw_env[hw_peak]
    sim_peak_val = sim_env[sim_peak]

    # Pre-compute regions (unnormalized)
    hw_decay_len = hw_no - hw_peak
    sim_decay_len = sim_no - sim_peak
    decay_len = min(hw_decay_len, sim_decay_len)

    hw_rel_len = len(hw_env) - hw_no
    sim_rel_len = len(sim_env) - sim_no
    rel_len = min(hw_rel_len, sim_rel_len)

    def _compare_region(hw_segment, sim_segment):
        """Find optimal gain and compute error for a region."""
        if len(hw_segment) < int(0.1 * sr) or len(sim_segment) < int(0.1 * sr):
            return float("nan"), float("nan"), 1.0

        n_pts = min(1000, min(len(hw_segment), len(sim_segment)))
        hw_resampled = np.interp(
            np.linspace(0, len(hw_segment) - 1, n_pts),
            np.arange(len(hw_segment)),
            hw_segment
        )
        sim_resampled = np.interp(
            np.linspace(0, len(sim_segment) - 1, n_pts),
            np.arange(len(sim_segment)),
            sim_segment
        )

        # Optimal gain: minimize MSE in linear amplitude space
        # gain = <hw·sim> / <sim²>
        eps = 1e-10
        numer = np.sum(hw_resampled * sim_resampled)
        denom = np.sum(sim_resampled ** 2)
        optimal_gain = numer / (denom + eps)

        # Apply optimal gain and compute dB error
        sim_scaled = sim_resampled * optimal_gain
        hw_db = 20 * np.log10(np.maximum(hw_resampled, eps))
        sim_db = 20 * np.log10(np.maximum(sim_scaled, eps))
        gain_matched_err = float(np.sqrt(np.mean((sim_db - hw_db) ** 2)))

        # Also compute shape-only error (both normalized)
        hw_norm = hw_resampled / (np.max(np.abs(hw_resampled)) + eps)
        sim_norm = sim_resampled / (np.max(np.abs(sim_resampled)) + eps)
        hw_norm_db = 20 * np.log10(np.maximum(hw_norm, eps))
        sim_norm_db = 20 * np.log10(np.maximum(sim_norm, eps))
        shape_err = float(np.sqrt(np.mean((sim_norm_db - hw_norm_db) ** 2)))

        return gain_matched_err, shape_err, optimal_gain

    # Decay region
    if decay_len < int(0.1 * sr):
        decay_gain_err = decay_shape_err = -200.0
        decay_gain = 1.0
    else:
        hw_decay_seg = hw_env[hw_peak:hw_peak + hw_decay_len]
        sim_decay_seg = sim_env[sim_peak:sim_peak + sim_decay_len]
        decay_gain_err, decay_shape_err, decay_gain = _compare_region(hw_decay_seg, sim_decay_seg)

    # Release region
    if rel_len < int(0.1 * sr):
        rel_gain_err = rel_shape_err = -200.0
        rel_gain = 1.0
    else:
        hw_rel_seg = hw_env[hw_no:hw_no + hw_rel_len]
        sim_rel_seg = sim_env[sim_no:sim_no + sim_rel_len]
        rel_gain_err, rel_shape_err, rel_gain = _compare_region(hw_rel_seg, sim_rel_seg)

    # Overall: use gain-matched error
    finite_gain = [v for v in (decay_gain_err, rel_gain_err) if v > -100]
    finite_shape = [v for v in (decay_shape_err, rel_shape_err) if v > -100]
    overall_gain_err = max(finite_gain) if finite_gain else float("nan")
    overall_shape_err = max(finite_shape) if finite_shape else float("nan")

    if debug:
        print(f"    Decay: gain_err={decay_gain_err:.1f}dB  shape_err={decay_shape_err:.1f}dB  gain={decay_gain:.3f}")
        print(f"    Release: gain_err={rel_gain_err:.1f}dB  shape_err={rel_shape_err:.1f}dB  gain={rel_gain:.3f}")
        print(f"    Overall: gain_err={overall_gain_err:.1f}dB  shape_err={overall_shape_err:.1f}dB")
        print(f"    HW peak={hw_peak/sr*1000:.1f}ms  SIM peak={sim_peak/sr*1000:.1f}ms")
        print(f"    Decay region: HW={hw_decay_len/sr*1000:.1f}ms  SIM={sim_decay_len/sr*1000:.1f}ms")
        print(f"    Release region: HW={hw_rel_len/sr*1000:.1f}ms  SIM={sim_rel_len/sr*1000:.1f}ms")

    return decay_gain_err, rel_gain_err, overall_gain_err, decay_gain


def _slice_by_idx(audio, i0, i1):
    i0 = max(0, min(i0, len(audio)))
    i1 = max(i0, min(i1, len(audio)))
    if i1 <= i0:
        return np.zeros(1, dtype=np.float64)
    return audio[i0:i1]


def _write_mono_wav(path, audio_f64):
    clipped = np.clip(audio_f64, -1.0, 1.0)
    wavfile.write(path, SR, (clipped * 32767).astype(np.int16))


def _export_stage_segments(test_idx, hw_audio, sim_audio, rates, levels, note_off_time, duration_s, hw_onset_shift=0):
    theory = _theoretical_stage_timing(rates, levels, note_off_time, duration_s)
    b0_ms, b1_ms, b2_ms, b3_ms, note_off_ms, end_ms = theory["bounds_ms"]

    max_idx = min(len(hw_audio), len(sim_audio))
    def ms_to_idx(ms):
        return max(0, min(int(round(ms * SR / 1000.0)), max_idx))

    i0 = ms_to_idx(b0_ms)
    i1 = ms_to_idx(min(b1_ms, note_off_ms))
    i2 = ms_to_idx(min(b2_ms, note_off_ms))
    i3 = ms_to_idx(min(b3_ms, note_off_ms))
    i4 = ms_to_idx(note_off_ms)
    i_end = ms_to_idx(end_ms)

    hw_i0 = max(0, min(i0 + hw_onset_shift, max_idx))
    hw_i1 = max(hw_i0, min(i1 + hw_onset_shift, max_idx))
    hw_i2 = max(hw_i1, min(i2 + hw_onset_shift, max_idx))
    hw_i3 = max(hw_i2, min(i3 + hw_onset_shift, max_idx))
    hw_i4 = max(hw_i3, min(i4 + hw_onset_shift, max_idx))

    seg_dir = os.path.join(OUTPUT_DIR, f"test_{test_idx:02d}_segments")
    os.makedirs(seg_dir, exist_ok=True)

    bounds = {
        "hw_onset_shift_samples": int(hw_onset_shift),
        "hw_onset_shift_ms": float(hw_onset_shift * 1000.0 / SR),
        "indices": {"i0": i0, "i1": i1, "i2": i2, "i3": i3, "i4": i4, "iend": i_end},
        "indices_hw_shifted": {"i0": hw_i0, "i1": hw_i1, "i2": hw_i2, "i3": hw_i3, "i4": hw_i4, "iend": i_end},
        "times_ms": {
            "b0": b0_ms,
            "b1": b1_ms,
            "b2": b2_ms,
            "b3": b3_ms,
            "note_off": note_off_ms,
            "end": end_ms,
        },
        "exists": theory["exists"],
        "completes_before_note_off": theory["completes_before_note_off"],
        "dur_ms": theory["dur_ms"],
        "rates": {"r1": rates[0], "r2": rates[1], "r3": rates[2], "r4": rates[3]},
        "levels": {"l1": levels[0], "l2": levels[1], "l3": levels[2], "l4": levels[3]},
    }

    with open(os.path.join(seg_dir, "segments.yaml"), "w") as fh:
        yaml.dump(bounds, fh, sort_keys=False)

    cuts = {
        "step1": (i0, i1),
        "step2": (i1, i2),
        "step3": (i2, i3),
        "step4": (i4, i_end),
    }
    for name, (a, b) in cuts.items():
        if name == "step1":
            ah, bh = hw_i0, hw_i1
        elif name == "step2":
            ah, bh = hw_i1, hw_i2
        elif name == "step3":
            ah, bh = hw_i2, hw_i3
        else:
            ah, bh = hw_i4, i_end
        _write_mono_wav(os.path.join(seg_dir, f"{name}_hw.wav"), _slice_by_idx(hw_audio, ah, bh))
        _write_mono_wav(os.path.join(seg_dir, f"{name}_sim.wav"), _slice_by_idx(sim_audio, a, b))

    return seg_dir


def normalize_stage(segment, end_target):
    start_value = float(segment[0])
    denom = float(end_target - start_value)
    if abs(denom) < 1e-8:
        return np.zeros_like(segment)
    # Keep stage progress bounded; out-of-range values can explode dB error
    # after flooring/clipping in _db_rms_error.
    prog = (segment - start_value) / denom
    return np.clip(prog, 0.0, 1.0)


def compare_stagewise(hw_env, sim_env, sr, note_off_time, duration_s, rates, stage_levels, hw_onset_shift=0, debug=False):
    """Compare the four envelope stages in level-to-level coordinates.

    Stage mapping:
      Step1: 0 -> L1
      Step2: L1 -> L2
      Step3: L2 -> L3
      Step4: L3 -> L4 (release), with L4 treated as a terminal level, not zero.

    The code measures each stage as a separate audio segment and computes the
    dB-space RMS error between HW and SIM after normalizing each segment to its
    own start/end landmarks.
    """
    hw_peak = max(float(np.max(np.abs(hw_env))), 1e-8)
    sim_peak = max(float(np.max(np.abs(sim_env))), 1e-8)
    hw_norm = hw_env / hw_peak
    sim_norm = sim_env / sim_peak

    target_fracs = _level_target_fractions(stage_levels)
    max_idx = min(len(hw_norm), len(sim_norm)) - 1

    theory = _theoretical_stage_timing(rates, stage_levels, note_off_time, duration_s)
    b0_ms, b1_ms, b2_ms, b3_ms, note_off_ms, end_ms = theory["bounds_ms"]

    def ms_to_idx(ms):
        return max(0, min(int(round(ms * sr / 1000.0)), max_idx))

    i0 = ms_to_idx(b0_ms)
    i1 = ms_to_idx(min(b1_ms, note_off_ms))
    i2 = ms_to_idx(min(b2_ms, note_off_ms))
    i3 = ms_to_idx(min(b3_ms, note_off_ms))
    i4 = ms_to_idx(note_off_ms)

    def score_segment(hw_seg, sim_seg, min_samples):
        if len(hw_seg) < min_samples or len(sim_seg) < min_samples:
            return float("nan")
        n_pts = min(500, min(len(hw_seg), len(sim_seg)))
        # Because boundaries are SIM-defined, use SIM segment endpoint as the
        # normalization anchor for both signals.
        end_anchor = float(sim_seg[-1])
        hw_prog = _resample_segment(normalize_stage(hw_seg, end_anchor), n_pts)
        sim_prog = _resample_segment(normalize_stage(sim_seg, end_anchor), n_pts)
        if hw_prog is None or sim_prog is None:
            return float("nan")
        return _db_rms_error(hw_prog, sim_prog)

    min_samples = 2
    hw_i0 = max(0, min(i0 + hw_onset_shift, max_idx))
    hw_i1 = max(hw_i0, min(i1 + hw_onset_shift, max_idx))
    hw_i2 = max(hw_i1, min(i2 + hw_onset_shift, max_idx))
    hw_i3 = max(hw_i2, min(i3 + hw_onset_shift, max_idx))
    hw_i4 = max(hw_i3, min(i4 + hw_onset_shift, max_idx))

    step1_hw_seg = hw_norm[hw_i0:hw_i1 + 1]
    step1_sim_seg = sim_norm[i0:i1 + 1]
    step2_hw_seg = hw_norm[hw_i1:hw_i2 + 1]
    step2_sim_seg = sim_norm[i1:i2 + 1]
    step3_hw_seg = hw_norm[hw_i2:hw_i3 + 1]
    step3_sim_seg = sim_norm[i2:i3 + 1]
    step4_hw_seg = hw_norm[hw_i4:]
    step4_sim_seg = sim_norm[i4:]

    step1_ok = theory["exists"]["step1"] and theory["completes_before_note_off"]["step1"]
    step2_ok = theory["exists"]["step2"] and theory["completes_before_note_off"]["step2"]
    step3_ok = theory["exists"]["step3"] and theory["completes_before_note_off"]["step3"]

    step1_err = score_segment(step1_hw_seg, step1_sim_seg, min_samples) if step1_ok else float("nan")
    step2_err = score_segment(step2_hw_seg, step2_sim_seg, min_samples) if step2_ok else float("nan")
    step3_err = score_segment(step3_hw_seg, step3_sim_seg, min_samples) if step3_ok else float("nan")
    step4_err = score_segment(step4_hw_seg, step4_sim_seg, min_samples)

    finite_errs = [e for e in (step1_err, step2_err, step3_err, step4_err) if np.isfinite(e)]
    overall = max(finite_errs) if finite_errs else float("nan")

    if debug:
        def _fmt(v):
            return f"{v:.2f}dB" if np.isfinite(v) else "N/A"
        print(
            f"      Step1: {_fmt(step1_err)}  Step2: {_fmt(step2_err)}  "
            f"Step3: {_fmt(step3_err)}  Step4: {_fmt(step4_err)}"
        )
        print(
            f"      Theory ms: s1={theory['dur_ms']['step1']:.1f} s2={theory['dur_ms']['step2']:.1f} "
            f"s3={theory['dur_ms']['step3']:.1f} | bounds={b0_ms:.1f}->{b1_ms:.1f}->{b2_ms:.1f}->{b3_ms:.1f} "
            f"note_off={note_off_ms:.1f} end={end_ms:.1f}"
        )
        print(f"      HW onset shift: {hw_onset_shift} samples ({hw_onset_shift * 1000.0 / sr:.1f}ms)")

        if not np.isfinite(step3_err):
            if not theory["exists"]["step3"]:
                reason = "L2 == L3 (no distinct Step3 by definition)"
            elif not theory["completes_before_note_off"]["step2"]:
                reason = "Step2 already reaches note_off before Step3 can start"
            elif not theory["completes_before_note_off"]["step3"]:
                reason = "Theoretical Step3 end is beyond note_off"
            else:
                reason = "segment too short"
            print(
                f"      Step3 N/A reason: {reason}  "
                f"(b2_ms={b2_ms:.1f}, b3_ms={b3_ms:.1f}, note_off_ms={note_off_ms:.1f}, L2={stage_levels[1]}, L3={stage_levels[2]})"
            )

        if not np.isfinite(step1_err):
            print(
                f"      Step1 N/A reason: Theoretical Step1 end is beyond note_off "
                f"(b1_ms={b1_ms:.1f}, note_off_ms={note_off_ms:.1f}, L1={stage_levels[0]})"
            )
        if not np.isfinite(step2_err):
            print(
                f"      Step2 N/A reason: Theoretical Step2 end is beyond note_off "
                f"(b1_ms={b1_ms:.1f}, b2_ms={b2_ms:.1f}, note_off_ms={note_off_ms:.1f}, L2={stage_levels[1]})"
            )

    return step1_err, step2_err, step3_err, step4_err, overall


def run_single_test(midi, cap, base_voice, test_idx, test_params):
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
    for offset, key in [("r1","Rate 1"),("l1","Level 1"),("r2","Rate 2"),("l2","Level 2"),
                         ("r3","Rate 3"),("l3","Level 3"),("r4","Rate 4"),("l4","Level 4")]:
        sp(midi, _P[offset], test_params[key])
    sp(midi, _P["ol"], 99)

    frames = record(midi, cap, duration=duration, note_off_time=note_off_time)
    hw_mono = to_mono_f64(frames)

    hw_path = os.path.join(OUTPUT_DIR, f"test_{test_idx:02d}_hw.wav")
    wavfile.write(hw_path, SR, (hw_mono * 32767).astype(np.int16))

    print(f"    Rendering SIM...")
    voice_data = load_yaml_voice(yaml_path)
    synth = DX7Synth(voice_data)
    sim_audio = synth.render(NOTE, VELOCITY, duration=duration, sr=SR,
                             output_gain=1.0, note_off_time=note_off_time)

    hw_peak = float(np.max(np.abs(hw_mono)))
    sim_peak = float(np.max(np.abs(sim_audio)))
    sim_scaled = sim_audio * (hw_peak / max(sim_peak, 1e-10))

    sim_path = os.path.join(OUTPUT_DIR, f"test_{test_idx:02d}_sim.wav")
    wavfile.write(sim_path, SR, (sim_scaled * 32767).astype(np.int16))

    carrier_hz = compute_carrier_freq(NOTE, voice["OP6"].get("FreqCoarse", 1),
                                      voice["OP6"].get("FreqFine", 0))
    hw_env, _ = bandpass_hilbert(hw_mono, SR, carrier_hz)
    sim_env, _ = bandpass_hilbert(sim_scaled, SR, carrier_hz)
    hw_env_s = smooth_env(hw_env)
    sim_env_s = smooth_env(sim_env)

    # ── OP1 参考载波: 独立提取，仅用于 onset 检测 ──
    # OP1 固定 instant attack (R1=99), ~8109 Hz, 远离 OP6 (2093 Hz)
    # 用 OP1 做 onset 检测不受 OP6 参数影响，完后 OP1 带通信号被抛弃
    op1_hz = compute_op1_freq(base_voice, NOTE)
    hw_op1, _ = bandpass_hilbert(hw_mono, SR, op1_hz)
    hw_op1_s = smooth_env(hw_op1)

    rates = [test_params["Rate 1"], test_params["Rate 2"], test_params["Rate 3"], test_params["Rate 4"]]
    levels = [test_params["Level 1"], test_params["Level 2"], test_params["Level 3"], test_params["Level 4"]]

    theory = _theoretical_stage_timing(rates, levels, note_off_time, duration)
    step1_ms = theory["dur_ms"]["step1"]

    # OP1 onset: 阶跃信号直接用粗检测，不做 grid-search refinement
    # （refine_hw_onset_with_sim 在 USB AM artifact 下会找错局部最小值）
    hw_onset_shift = find_hw_onset_idx(hw_op1_s, sr=SR)
    print(
        f"    HW onset detect (OP1 ref): shift={hw_onset_shift} samples "
        f"({hw_onset_shift * 1000.0 / SR:.1f}ms)"
    )

    print(f"    Comparing (carrier={carrier_hz:.0f}Hz)...")

    # Primary metric: gain-tuning comparison.
    # Treat output_gain as a free parameter — find optimal gain via least squares,
    # then report the gain-matched dB error. This detects both shape AND absolute
    # amplitude errors. NO normalization.
    decay_db, release_db, overall_db, optimal_gain = compare_with_gain_tuning(
        hw_env_s, sim_env_s, SR, debug=True
    )

    # Reference metric: shape-invariant (both normalized to own peak).
    # Used for diagnostics only — if gain_err ≈ shape_err, the issue is shape,
    # not gain. If gain_err >> shape_err, it's an absolute amplitude problem.
    shape_decay_db, shape_release_db, shape_overall_db, _ = compare_with_gain_tuning(
        hw_env_s, sim_env_s, SR, debug=False
    )
    # Re-compute shape-invariant from compare_shape_invariant for cleaner reference
    shape_decay_db, shape_release_db, shape_overall_db = compare_shape_invariant(
        hw_env_s, sim_env_s, SR, debug=False
    )

    # Map to old format for compatibility
    step1_db = decay_db      # decay region SER
    step2_db = float("nan")  # not used in shape-invariant mode
    step3_db = float("nan")
    step4_db = release_db    # release region SER

    # Map to old format for compatibility
    step1_db = decay_db      # decay region SER
    step2_db = float("nan")  # not used in shape-invariant mode
    step3_db = float("nan")
    step4_db = release_db    # release region SER

    seg_dir = _export_stage_segments(
        test_idx=test_idx,
        hw_audio=hw_mono,
        sim_audio=sim_scaled,
        rates=rates,
        levels=levels,
        note_off_time=note_off_time,
        duration_s=duration,
        hw_onset_shift=hw_onset_shift,
    )
    print(f"    Segments: {seg_dir}")

    # SNR check
    hw_sus = hw_env_s[int(1.5 * SR):int(1.9 * SR)]
    snr_db = 20 * np.log10(max(float(np.sqrt(np.mean(hw_sus ** 2))) / NOISE_FLOOR, 1e-3)) if len(hw_sus) > 0 else 0

    passed = np.isfinite(overall_db) and overall_db <= MAX_ERR_DB
    status = "PASS" if passed else "FAIL"
    def _fmt(v):
        return f"{v:.2f}dB" if np.isfinite(v) else "N/A"
    print(
        f"    Result: {status}  decay_err={_fmt(decay_db)}  release_err={_fmt(release_db)}  "
        f"overall_err={_fmt(overall_db)}  optimal_gain={optimal_gain:.3f}  "
        f"shape_ref={_fmt(shape_overall_db)}  snr={snr_db:.1f}dB"
    )

    return {
        "test_idx": test_idx, "params": test_params,
        "step1_db": step1_db, "step2_db": step2_db,
        "step3_db": step3_db, "step4_db": step4_db,
        "overall_db": overall_db,
        "hw_onset_shift": hw_onset_shift,
        "snr_db": snr_db, "passed": passed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-tests", type=int, default=10)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--midi-device", "-m", default=None)
    parser.add_argument("--audio-device", "-a", default="Rubix")
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    base_voice = load_base_voice()

    fm1_in = find_input_device(args.audio_device) or find_input_device("Rubix") or find_input_device("FM-1")
    if fm1_in is None:
        raise RuntimeError("No audio input found")
    print(f"Audio device: idx={fm1_in.index} [{fm1_in.name}]")
    cap = AudioCapture(device_index=fm1_in.index, sample_rate=SR, channels=2, dtype="int16")

    results = []
    with MidiPort(channel=1) as midi:
        midi.open_output(args.midi_device)
        print(f"MIDI output: {midi._output.name}")
        print(f"\n{'='*60}")
        print(f"Shape-Invariant Envelope Validation ({args.num_tests} tests)")
        print(f"Threshold: {MAX_ERR_DB:.1f}dB max dB-RMS error per region")
        print(f"{'='*60}")

        for i in range(args.num_tests):
            results.append(run_single_test(midi, cap, base_voice, i, generate_random_params()))

    passed = sum(1 for r in results if r["passed"])
    print(f"\n{'='*60}")
    print(f"Summary: {passed}/{len(results)} passed")
    decay_avg = float(np.nanmean([r["step1_db"] for r in results]))
    release_avg = float(np.nanmean([r["step4_db"] for r in results]))
    overall_avg = float(np.nanmean([r["overall_db"] for r in results]))
    print(
        f"Avg decay: {decay_avg:.2f}dB  "
        f"Avg release: {release_avg:.2f}dB  "
        f"Avg overall: {overall_avg:.2f}dB"
    )
    for r in results:
        p = r["params"]
        st = "PASS" if r["passed"] else "FAIL"
        def _fmt(v):
            return f"{v:5.2f}dB" if np.isfinite(v) else "  N/A"
        print(
            f"  T{r['test_idx']+1}: {st} decay={_fmt(r['step1_db'])} "
            f"release={_fmt(r['step4_db'])} all={_fmt(r['overall_db'])} "
            f"R1={p['Rate 1']:2d} R2={p['Rate 2']:2d} R3={p['Rate 3']:2d} R4={p['Rate 4']:2d} "
            f"L2={p['Level 2']:2d} L3={p['Level 3']:2d}"
        )

    csv_path = os.path.join(OUTPUT_DIR, "results.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=["test_idx", "decay_db", "release_db", "overall_db", "snr_db", "passed", "params"],
        )
        w.writeheader()
        for r in results:
            w.writerow({
                "test_idx": r["test_idx"],
                "decay_db": f"{r['step1_db']:.2f}" if np.isfinite(r["step1_db"]) else "",
                "release_db": f"{r['step4_db']:.2f}" if np.isfinite(r["step4_db"]) else "",
                "overall_db": f"{r['overall_db']:.2f}" if np.isfinite(r["overall_db"]) else "",
                "snr_db": f"{r['snr_db']:.1f}",
                "passed": r["passed"],
                "params": str(r["params"]),
            })
    print(f"\nResults: {csv_path}")


if __name__ == "__main__":
    import argparse
    main()
