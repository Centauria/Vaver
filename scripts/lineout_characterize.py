"""FM-1 Line Out AM Characterization & Path Comparison.

Compares FM-1 USB digital output vs FM-1 analog Line Out output.
Discriminates which AM components are in the audio signal vs USB
transport artifacts.

Recording device for Line Out path: Realtek onboard sound card
(WDM-KS Line In, 44100 Hz, stereo).

Phases:
  0  Connection verification + simultaneous recording test
  1  Line Out baseline (noise floor, artifact scan)
  2  8kHz AM comparison (USB vs Line Out, sequential + simultaneous)
  3  Frequency sweep comparison (6 points x 2 paths)
  4  Model validation + summary

Usage:
    uv run python scripts/lineout_characterize.py --phase 0
    uv run python scripts/lineout_characterize.py --phase 1
    uv run python scripts/lineout_characterize.py --phase 2
    uv run python scripts/lineout_characterize.py --phase 3
    uv run python scripts/lineout_characterize.py --phase all
"""
import argparse
import csv
import os
import sys
import time
from typing import Optional, List

import numpy as np
from scipy.io import wavfile
from scipy.signal import hilbert, windows
from scipy.optimize import curve_fit

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from vaver.audio.capture import AudioCapture
from vaver.audio.device import find_input_device
from vaver.midi.port import MidiPort

SR = 44100
OUTPUT_DIR = "results/lineout_am"

# ── Dynamic device detection ───────────────────────────────────
# Searches by name pattern + host API, so indices can shift freely.

def _detect_devices() -> tuple:
    """Return (fm1_usb_idx, fm1_lineout_idx) via name-based lookup.

    FM-1 USB:   FM-1 Audio via WDM-KS (digital)
    FM-1 Line Out: Realtek Line In via WDM-KS (analog capture of FM-1 output)
    """
    fm1 = find_input_device("FM-1", host_api="WDM-KS", prefer_channel_count=2)
    if fm1 is None:
        fm1 = find_input_device("FM1", host_api="WDM-KS", prefer_channel_count=2)
    if fm1 is None:
        raise RuntimeError("FM-1 audio input not found (WDM-KS)")

    line = find_input_device("Line", host_api="WDM-KS", prefer_channel_count=2)
    if line is None:
        line = find_input_device("Realtek", host_api="WDM-KS", prefer_channel_count=2)
    if line is None:
        raise RuntimeError("FM-1 Line Out capture device not found (WDM-KS)")

    print(f"Detected: FM-1 USB    idx={fm1.index} [{fm1.name}]")
    print(f"Detected: FM-1 LineOut idx={line.index} [{line.name}]")
    return fm1.index, line.index

# ── FM-1 voice params ─────────────────────────────────────────
_OP6 = 105
_P = {"r1": 0, "r2": 1, "r3": 2, "r4": 3, "l1": 4, "l2": 5, "l3": 6, "l4": 7,
      "ol": 16, "fc": 18, "ff": 19}


def midi_note_freq(note: int) -> float:
    return 440.0 * (2.0 ** ((note - 69) / 12.0))


def freq_to_note_fc_ff(target_hz: float):
    best = None
    best_err = 1e9
    for note in range(48, 85):
        base = midi_note_freq(note)
        for fc in range(1, 32):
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
    """Initialize MIDI and detect audio devices. Returns (midi, fm1_idx, line_idx)."""
    midi = MidiPort(channel=1)
    midi.open_output(None)
    print(f"MIDI: {midi._output.name}")
    fm1_idx, line_idx = _detect_devices()
    return midi, fm1_idx, line_idx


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


def setup_voice_8khz(midi, ol=99):
    """Setup OP6-only voice at ~8kHz with instant envelope."""
    kill_notes(midi)
    note, fc, ff, actual = freq_to_note_fc_ff(8000.0)
    print(f"8kHz voice: note={note} FC={fc} FF={ff} actual={actual:.1f}Hz")
    for off, val in [(_P["r1"], 99), (_P["l1"], 99), (_P["r2"], 0), (_P["l2"], 99),
                     (_P["r3"], 0), (_P["l3"], 99), (_P["r4"], 0), (_P["l4"], 0),
                     (_P["ol"], ol), (_P["fc"], fc), (_P["ff"], ff)]:
        sp(midi, off, val)
    return note


def setup_voice_freq(midi, target_hz: float, ol=99):
    """Setup OP6-only voice at arbitrary frequency."""
    note, fc, ff, actual = freq_to_note_fc_ff(target_hz)
    print(f"{target_hz:.0f}Hz voice: note={note} FC={fc} FF={ff} actual={actual:.1f}Hz")
    kill_notes(midi)
    for off, val in [(_P["r1"], 99), (_P["l1"], 99), (_P["r2"], 0), (_P["l2"], 99),
                     (_P["r3"], 0), (_P["l3"], 99), (_P["r4"], 0), (_P["l4"], 0),
                     (_P["ol"], ol), (_P["fc"], fc), (_P["ff"], ff)]:
        sp(midi, off, val)
    return note


def record_on_device(device_idx: int, duration: float, sr: int = SR,
                     channels: int = 2) -> np.ndarray:
    """Record audio on a single device. Returns mono float64."""
    cap = AudioCapture(device_index=device_idx, sample_rate=sr,
                       channels=channels, dtype="int16")
    cap.start()
    time.sleep(0.3)
    cap.flush()
    time.sleep(duration)
    frames = cap.stop()
    if frames.ndim > 1:
        mono = frames.astype(np.float64).mean(axis=1) / 32768.0
    else:
        mono = frames.astype(np.float64) / 32768.0
    return mono


def record_dual(midi, note: int, duration: float,
                fm1_idx: int, line_idx: int, sr: int = SR) -> tuple:
    """Record from both FM-1 USB and FM-1 Line Out simultaneously.

    Returns (usb_mono, lineout_mono) as float64 arrays.
    """
    cap_usb = AudioCapture(device_index=fm1_idx, sample_rate=sr,
                           channels=2, dtype="int16")
    cap_line = AudioCapture(device_index=line_idx, sample_rate=sr,
                            channels=2, dtype="int16")

    cap_usb.start()
    cap_line.start()
    time.sleep(0.5)
    cap_usb.flush()
    cap_line.flush()

    _midi_retry(midi.send_note_on, note, 100)
    time.sleep(duration)

    frames_usb = cap_usb.stop()
    frames_line = cap_line.stop()
    try:
        _midi_retry(midi.send_note_off, note)
    except Exception:
        pass

    def to_mono(frames):
        if frames.ndim > 1:
            return frames.astype(np.float64).mean(axis=1) / 32768.0
        return frames.astype(np.float64) / 32768.0

    return to_mono(frames_usb), to_mono(frames_line)


# ── Analysis functions ─────────────────────────────────────────

def measure_am(mono: np.ndarray, sr: int = SR) -> dict:
    """Basic AM measurement: depth, carrier freq, envelope stats."""
    n = len(mono)
    dur = n / sr
    skip = max(int(sr * 0.1), int(sr * min(1.0, dur * 0.1)))
    seg = mono[skip:] if skip < n * 0.8 else mono
    if len(seg) < sr * 0.1:
        seg = mono

    env = np.abs(hilbert(seg))
    env_mean = np.mean(env)
    env_std = np.std(env)
    am_depth = env_std / env_mean if env_mean > 1e-10 else 0.0

    fft_mag = np.abs(np.fft.rfft(seg))
    freqs = np.fft.rfftfreq(len(seg), 1.0 / sr)
    ci = np.argmax(fft_mag[1:]) + 1
    carrier = freqs[ci]

    return {
        "carrier": carrier,
        "am_depth": am_depth,
        "env_mean": env_mean,
        "env_std": env_std,
        "n_samples": len(seg),
    }


def envelope_spectrum(mono: np.ndarray, sr: int = SR, fmax: float = 40.0) -> tuple:
    """Compute envelope spectrum. Returns (freqs, magnitudes) up to fmax Hz."""
    env = np.abs(hilbert(mono))
    env_detrend = env - np.mean(env)
    N = len(env_detrend)
    win = windows.hann(N)
    fft_mag = np.abs(np.fft.rfft(env_detrend * win))
    freqs = np.fft.rfftfreq(N, 1.0 / sr)
    mask = (freqs >= 0.5) & (freqs <= fmax)
    return freqs[mask], fft_mag[mask]


def find_spectrum_peaks(freqs: np.ndarray, mags: np.ndarray,
                        target_freqs: list, tolerance: float = 0.5) -> list:
    """Find peaks near target frequencies in spectrum."""
    results = []
    for tf in target_freqs:
        mask = np.abs(freqs - tf) <= tolerance
        if mask.any():
            idx = np.argmax(mags[mask])
            actual_freq = freqs[mask][idx]
            magnitude = mags[mask][idx]
            results.append({"target": tf, "actual": actual_freq, "magnitude": magnitude})
        else:
            results.append({"target": tf, "actual": None, "magnitude": 0})
    return results


def signal_sidebands(mono: np.ndarray, sr: int = SR,
                     offsets: list = None) -> list:
    """Search for sidebands in signal spectrum at given offsets from carrier."""
    if offsets is None:
        offsets = [1.65, 7.81, 20.73, 22.38, 33.33]

    N = len(mono)
    fft_mag = np.abs(np.fft.rfft(mono))
    freqs = np.fft.rfftfreq(N, 1.0 / sr)
    ci = np.argmax(fft_mag[1:]) + 1
    carrier_freq = freqs[ci]
    carrier_mag = fft_mag[ci]

    results = []
    for off in offsets:
        for sign, label in [(1, "+"), (-1, "-")]:
            target_f = carrier_freq + sign * off
            mask = np.abs(freqs - target_f) <= 0.5
            if mask.any():
                idx = np.argmax(fft_mag[mask])
                actual_f = freqs[mask][idx]
                mag = fft_mag[mask][idx]
                ratio = mag / carrier_mag if carrier_mag > 0 else 0
                results.append({
                    "offset": off, "sign": label,
                    "actual_freq": actual_f, "magnitude": mag,
                    "carrier_ratio": ratio,
                })
            else:
                results.append({
                    "offset": off, "sign": label,
                    "actual_freq": None, "magnitude": 0,
                    "carrier_ratio": 0,
                })
    return results


# ═══════════════════════════════════════════════════════════════
# Phase 0: Connection Verification
# ═══════════════════════════════════════════════════════════════

def run_phase0(midi, fm1_idx, line_idx):
    """Verify both audio paths work and test simultaneous recording."""
    print("\n" + "=" * 70)
    print("PHASE 0: Connection Verification")
    print("=" * 70)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    note = setup_voice_8khz(midi)

    # Test 1: FM-1 USB only (5s)
    print("\n--- Test 1: FM-1 USB (5s) ---")
    _midi_retry(midi.send_note_on, note, 100)
    usb_mono = record_on_device(fm1_idx, 5.0, SR, 2)
    _midi_retry(midi.send_note_off, note)
    time.sleep(2.0)

    usb_stats = measure_am(usb_mono)
    print(f"  Samples: {len(usb_mono)}")
    print(f"  Carrier: {usb_stats['carrier']:.1f} Hz")
    print(f"  AM depth: {usb_stats['am_depth']*100:.3f}%")
    print(f"  Env mean: {usb_stats['env_mean']:.6f}")

    wavfile.write(os.path.join(OUTPUT_DIR, "phase0_usb.wav"),
                  SR, (usb_mono * 32767).astype(np.int16))

    # Test 2: FM-1 Line Out (5s)
    print("\n--- Test 2: FM-1 Line Out (5s) ---")
    kill_notes(midi)
    note = setup_voice_8khz(midi)
    _midi_retry(midi.send_note_on, note, 100)
    line_mono = record_on_device(line_idx, 5.0, SR, 2)
    _midi_retry(midi.send_note_off, note)
    time.sleep(2.0)

    line_stats = measure_am(line_mono)
    print(f"  Samples: {len(line_mono)}")
    print(f"  Carrier: {line_stats['carrier']:.1f} Hz")
    print(f"  AM depth: {line_stats['am_depth']*100:.3f}%")
    print(f"  Env mean: {line_stats['env_mean']:.6f}")

    wavfile.write(os.path.join(OUTPUT_DIR, "phase0_lineout.wav"),
                  SR, (line_mono * 32767).astype(np.int16))

    if line_stats['env_mean'] < 0.001:
        print("\n  WARNING: Line Out signal very low! Check cable/connection.")
        print("  (FM-1 volume knob may need to be turned up)")
    elif line_stats['env_mean'] > 0.5:
        print("\n  WARNING: Line Out signal clipping! Reduce FM-1 volume.")
    else:
        print(f"\n  Line Out signal level: OK (env_mean={line_stats['env_mean']:.4f})")

    # Test 3: Simultaneous recording (5s)
    print("\n--- Test 3: Simultaneous Recording (5s) ---")
    kill_notes(midi)
    note = setup_voice_8khz(midi)
    usb_dual, line_dual = record_dual(midi, note, 5.0, fm1_idx, line_idx)
    time.sleep(2.0)

    usb_dual_stats = measure_am(usb_dual)
    line_dual_stats = measure_am(line_dual)
    print(f"  USB:      {len(usb_dual)} samples, AM={usb_dual_stats['am_depth']*100:.3f}%")
    print(f"  Line Out: {len(line_dual)} samples, AM={line_dual_stats['am_depth']*100:.3f}%")

    len_diff = abs(len(usb_dual) - len(line_dual))
    print(f"  Length difference: {len_diff} samples ({len_diff/SR*1000:.1f}ms)")
    if len_diff > SR * 0.1:
        print("  WARNING: Large length mismatch! Simultaneous recording may not be reliable.")
    else:
        print("  Simultaneous recording: OK")

    wavfile.write(os.path.join(OUTPUT_DIR, "phase0_simultaneous_usb.wav"),
                  SR, (usb_dual * 32767).astype(np.int16))
    wavfile.write(os.path.join(OUTPUT_DIR, "phase0_simultaneous_lineout.wav"),
                  SR, (line_dual * 32767).astype(np.int16))

    # Summary
    print("\n" + "-" * 50)
    print("Phase 0 Summary:")
    print(f"  FM-1 USB:      AM = {usb_stats['am_depth']*100:.3f}%  level = {usb_stats['env_mean']:.6f}")
    print(f"  FM-1 Line Out: AM = {line_stats['am_depth']*100:.3f}%  level = {line_stats['env_mean']:.6f}")
    print(f"  Simultaneous:  USB={usb_dual_stats['am_depth']*100:.3f}%  LineOut={line_dual_stats['am_depth']*100:.3f}%")
    print(f"  Ready for Phase 1: {'YES' if line_stats['env_mean'] > 0.001 else 'NO - fix signal level'}")

    kill_notes(midi)


# ═══════════════════════════════════════════════════════════════
# Phase 1: Line Out Baseline
# ═══════════════════════════════════════════════════════════════

def run_phase1(midi=None, fm1_idx=None, line_idx=None):
    """Characterize FM-1 Line Out baseline: noise floor, artifact scan."""
    print("\n" + "=" * 70)
    print("PHASE 1: FM-1 Line Out Baseline Characterization")
    print("=" * 70)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1a: Noise floor — record silence (no note, FM-1 idle)
    print("\n--- 1a: Noise Floor (30s silence, FM-1 Line Out) ---")
    if midi is not None:
        kill_notes(midi)
    time.sleep(2.0)

    line_silence = record_on_device(line_idx, 30.0, SR, 2)
    rms = np.sqrt(np.mean(line_silence ** 2))
    peak = np.max(np.abs(line_silence))
    print(f"  Samples: {len(line_silence)}")
    print(f"  RMS: {rms:.8f} ({20*np.log10(max(rms,1e-10)):.1f} dBFS)")
    print(f"  Peak: {peak:.8f} ({20*np.log10(max(peak,1e-10)):.1f} dBFS)")

    wavfile.write(os.path.join(OUTPUT_DIR, "phase1_silence_lineout.wav"),
                  SR, (line_silence * 32767).astype(np.int16))

    # FFT of silence — look for spurious tones
    N = len(line_silence)
    fft_mag = np.abs(np.fft.rfft(line_silence))
    freqs = np.fft.rfftfreq(N, 1.0 / SR)
    fft_mag_norm = fft_mag / N

    target_freqs = [50, 60, 100, 120, 150, 200, 1000, 1650, 7810, 20730, 22380, 33330]
    print(f"\n  Spurious tones in silence (top non-DC bins near targets):")
    for tf in target_freqs:
        mask = np.abs(freqs - tf) <= 1.0
        if mask.any():
            idx = np.argmax(fft_mag_norm[mask])
            f = freqs[mask][idx]
            m = fft_mag_norm[mask][idx]
            db = 20 * np.log10(max(m, 1e-10))
            print(f"    {f:8.1f} Hz: {m:.8f} ({db:.1f} dBFS)")

    # Envelope spectrum of silence — check for recording device artifacts
    env_silence = np.abs(hilbert(line_silence))
    env_silence_dt = env_silence - np.mean(env_silence)
    env_fft = np.abs(np.fft.rfft(env_silence_dt * windows.hann(len(env_silence_dt))))
    env_freqs = np.fft.rfftfreq(len(env_silence_dt), 1.0 / SR)
    env_mask = (env_freqs >= 0.5) & (env_freqs <= 40)

    print(f"\n  Envelope spectrum of silence (peaks near AM frequencies):")
    am_targets = [1.65, 7.81, 20.73, 22.38, 33.33]
    for tf in am_targets:
        mask = np.abs(env_freqs[env_mask] - tf) <= 0.5
        if mask.any():
            idx = np.argmax(env_fft[env_mask][mask])
            f = env_freqs[env_mask][mask][idx]
            m = env_fft[env_mask][mask][idx]
            print(f"    {f:6.2f} Hz: magnitude = {m:.2f}")

    # 1b: Noise floor on FM-1 USB for comparison
    print("\n--- 1b: Noise Floor (30s silence, FM-1 USB) ---")
    usb_silence = record_on_device(fm1_idx, 30.0, SR, 2)
    rms_usb = np.sqrt(np.mean(usb_silence ** 2))
    peak_usb = np.max(np.abs(usb_silence))
    print(f"  Samples: {len(usb_silence)}")
    print(f"  RMS: {rms_usb:.8f} ({20*np.log10(max(rms_usb,1e-10)):.1f} dBFS)")
    print(f"  Peak: {peak_usb:.8f} ({20*np.log10(max(peak_usb,1e-10)):.1f} dBFS)")

    wavfile.write(os.path.join(OUTPUT_DIR, "phase1_silence_usb.wav"),
                  SR, (usb_silence * 32767).astype(np.int16))

    print(f"\n  Noise floor comparison:")
    print(f"  FM-1 USB:      RMS = {rms_usb:.8f} ({20*np.log10(max(rms_usb,1e-10)):.1f} dBFS)")
    print(f"  FM-1 Line Out: RMS = {rms:.8f} ({20*np.log10(max(rms,1e-10)):.1f} dBFS)")

    print("\nPhase 1 complete.")


# ═══════════════════════════════════════════════════════════════
# Phase 2: 8kHz AM Comparison
# ═══════════════════════════════════════════════════════════════

def run_phase2(midi, fm1_idx, line_idx):
    """Compare AM at 8kHz between FM-1 USB and FM-1 Line Out."""
    print("\n" + "=" * 70)
    print("PHASE 2: 8kHz AM Comparison (USB vs Line Out)")
    print("=" * 70)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    DURATION = 30.0

    # 2a: Sequential recording
    print("\n--- 2a: Sequential Recording (30s each) ---")

    print("\nRecording FM-1 USB...")
    note = setup_voice_8khz(midi)
    _midi_retry(midi.send_note_on, note, 100)
    usb_mono = record_on_device(fm1_idx, DURATION, SR, 2)
    _midi_retry(midi.send_note_off, note)
    kill_notes(midi)
    time.sleep(3.0)

    print("Recording FM-1 Line Out...")
    note = setup_voice_8khz(midi)
    _midi_retry(midi.send_note_on, note, 100)
    line_mono = record_on_device(line_idx, DURATION, SR, 2)
    _midi_retry(midi.send_note_off, note)
    kill_notes(midi)

    wavfile.write(os.path.join(OUTPUT_DIR, "phase2_usb_8khz.wav"),
                  SR, (usb_mono * 32767).astype(np.int16))
    wavfile.write(os.path.join(OUTPUT_DIR, "phase2_lineout_8khz.wav"),
                  SR, (line_mono * 32767).astype(np.int16))

    _analyze_comparison(usb_mono, line_mono, "2a Sequential")

    # 2b: Simultaneous recording
    print("\n--- 2b: Simultaneous Recording (30s) ---")
    note = setup_voice_8khz(midi)
    usb_sim, line_sim = record_dual(midi, note, DURATION, fm1_idx, line_idx)

    wavfile.write(os.path.join(OUTPUT_DIR, "phase2_simultaneous_usb.wav"),
                  SR, (usb_sim * 32767).astype(np.int16))
    wavfile.write(os.path.join(OUTPUT_DIR, "phase2_simultaneous_lineout.wav"),
                  SR, (line_sim * 32767).astype(np.int16))

    _analyze_comparison(usb_sim, line_sim, "2b Simultaneous")

    kill_notes(midi)


def _analyze_comparison(usb_mono, line_mono, label):
    """Full analysis comparison between two recordings."""
    print(f"\n{'='*60}")
    print(f"Analysis: {label}")
    print(f"{'='*60}")

    usb_am = measure_am(usb_mono)
    line_am = measure_am(line_mono)

    print(f"\n  {'Metric':<25} {'FM-1 USB':>12} {'FM-1 LineOut':>12}")
    print(f"  {'-'*50}")
    print(f"  {'Carrier (Hz)':<25} {usb_am['carrier']:>12.1f} {line_am['carrier']:>12.1f}")
    print(f"  {'AM depth (%)':<25} {usb_am['am_depth']*100:>11.3f}% {line_am['am_depth']*100:>11.3f}%")
    print(f"  {'Env mean':<25} {usb_am['env_mean']:>12.6f} {line_am['env_mean']:>12.6f}")
    print(f"  {'Env std':<25} {usb_am['env_std']:>12.6f} {line_am['env_std']:>12.6f}")

    # Envelope spectrum comparison
    print(f"\n  Envelope Spectrum Peaks (1-35 Hz):")
    usb_ef, usb_em = envelope_spectrum(usb_mono, fmax=35)
    line_ef, line_em = envelope_spectrum(line_mono, fmax=35)

    target_am_freqs = [1.65, 7.81, 19.08, 20.73, 22.38, 33.33]
    usb_peaks = find_spectrum_peaks(usb_ef, usb_em, target_am_freqs)
    line_peaks = find_spectrum_peaks(line_ef, line_em, target_am_freqs)

    print(f"\n  {'Freq (Hz)':<12} {'USB mag':>10} {'LineOut mag':>12} {'Ratio':>8} {'Status':>12}")
    print(f"  {'-'*58}")
    for up, lp in zip(usb_peaks, line_peaks):
        tf = up['target']
        um = up['magnitude']
        lm = lp['magnitude']
        ratio = lm / um if um > 0 else float('inf')
        threshold = 5.0
        if um > threshold and lm > threshold:
            status = "BOTH"
        elif um > threshold and lm <= threshold:
            status = "USB-ONLY"
        elif um <= threshold and lm > threshold:
            status = "LINE-ONLY"
        else:
            status = "NEITHER"
        print(f"  {tf:<12.2f} {um:>10.1f} {lm:>12.1f} {ratio:>8.3f} {status:>12}")

    # Signal spectrum sideband comparison
    print(f"\n  Signal Spectrum Sidebands:")
    offsets = [1.65, 7.81, 20.73, 22.38, 33.33]
    usb_sb = signal_sidebands(usb_mono, offsets=offsets)
    line_sb = signal_sidebands(line_mono, offsets=offsets)

    print(f"\n  {'Offset':>8} {'Sign':>5} {'USB ratio':>10} {'LineOut ratio':>14} {'Status':>12}")
    print(f"  {'-'*55}")
    for us, ls in zip(usb_sb, line_sb):
        ur = us['carrier_ratio']
        lr = ls['carrier_ratio']
        threshold = 0.001
        if ur > threshold and lr > threshold:
            status = "BOTH"
        elif ur > threshold and lr <= threshold:
            status = "USB-ONLY"
        elif ur <= threshold and lr > threshold:
            status = "LINE-ONLY"
        else:
            status = "NEITHER"
        print(f"  {us['offset']:>8.2f} {us['sign']:>5} {ur:>10.5f} {lr:>14.5f} {status:>12}")

    print(f"\n  Interpretation:")
    print(f"  - BOTH:     component is in FM-1 audio signal (survives analog path)")
    print(f"  - USB-ONLY: component is USB transport artifact")
    print(f"  - LINE-ONLY: component is analog path artifact")


# ═══════════════════════════════════════════════════════════════
# Phase 3: Frequency Sweep Comparison
# ═══════════════════════════════════════════════════════════════

def run_phase3(midi, fm1_idx, line_idx):
    """Frequency sweep: AM vs frequency on both paths."""
    print("\n" + "=" * 70)
    print("PHASE 3: Frequency Sweep Comparison")
    print("=" * 70)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    freqs_target = [500, 1000, 2000, 4000, 8000, 15000]
    DURATION = 10.0

    rows = []

    for target in freqs_target:
        print(f"\n--- {target} Hz ---")

        note = setup_voice_freq(midi, target)

        print(f"  Recording USB...")
        _midi_retry(midi.send_note_on, note, 100)
        usb_mono = record_on_device(fm1_idx, DURATION, SR, 2)
        _midi_retry(midi.send_note_off, note)
        kill_notes(midi)
        time.sleep(2.0)

        note = setup_voice_freq(midi, target)
        print(f"  Recording Line Out...")
        _midi_retry(midi.send_note_on, note, 100)
        line_mono = record_on_device(line_idx, DURATION, SR, 2)
        _midi_retry(midi.send_note_off, note)
        kill_notes(midi)
        time.sleep(2.0)

        usb_am = measure_am(usb_mono)
        line_am = measure_am(line_mono)

        print(f"  USB:      carrier={usb_am['carrier']:.1f}Hz  AM={usb_am['am_depth']*100:.3f}%")
        print(f"  Line Out: carrier={line_am['carrier']:.1f}Hz  AM={line_am['am_depth']*100:.3f}%")

        rows.append({
            "target_freq": target,
            "usb_carrier": f"{usb_am['carrier']:.2f}",
            "usb_am_depth": f"{usb_am['am_depth']:.8f}",
            "line_carrier": f"{line_am['carrier']:.2f}",
            "line_am_depth": f"{line_am['am_depth']:.8f}",
            "line_am_minus_usb": f"{line_am['am_depth'] - usb_am['am_depth']:.8f}",
        })

        wavfile.write(os.path.join(OUTPUT_DIR, f"phase3_{target}hz_usb.wav"),
                      SR, (usb_mono * 32767).astype(np.int16))
        wavfile.write(os.path.join(OUTPUT_DIR, f"phase3_{target}hz_lineout.wav"),
                      SR, (line_mono * 32767).astype(np.int16))

    # Save CSV
    csv_path = os.path.join(OUTPUT_DIR, "phase3_freq_sweep.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {csv_path}")

    # Fit power law to each
    freqs_arr = np.array([float(r["target_freq"]) for r in rows])
    usb_ams = np.array([float(r["usb_am_depth"]) for r in rows])
    line_ams = np.array([float(r["line_am_depth"]) for r in rows])

    def power_law(f, A, c):
        return A * np.array(f, dtype=float) ** c

    print(f"\n  Power Law Fit: AM = A * f^c")
    print(f"  {'Path':<12} {'A':>12} {'c':>8} {'R2':>8}")
    print(f"  {'-'*42}")

    for label, ams in [("USB", usb_ams), ("Line Out", line_ams)]:
        try:
            popt, pcov = curve_fit(power_law, freqs_arr, ams, p0=[1e-10, 2.5])
            pred = power_law(freqs_arr, *popt)
            ss_res = np.sum((ams - pred) ** 2)
            ss_tot = np.sum((ams - np.mean(ams)) ** 2)
            r2 = 1 - ss_res / ss_tot
            print(f"  {label:<12} {popt[0]:>12.6e} {popt[1]:>8.3f} {r2:>8.4f}")
        except Exception as e:
            print(f"  {label:<12} fit failed: {e}")

    # Summary table
    print(f"\n  Frequency Sweep Summary:")
    print(f"  {'Freq':>8} {'USB AM%':>10} {'LineOut AM%':>12} {'Diff':>10} {'Ratio':>8}")
    print(f"  {'-'*55}")
    for r in rows:
        u = float(r["usb_am_depth"]) * 100
        lo = float(r["line_am_depth"]) * 100
        diff = lo - u
        ratio = lo / u if u > 0.001 else float('inf')
        print(f"  {r['target_freq']:>8} {u:>9.3f}% {lo:>11.3f}% {diff:>+9.3f}% {ratio:>8.3f}")

    kill_notes(midi)


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="FM-1 Line Out AM Characterization (USB vs analog path)")
    parser.add_argument("--phase", choices=["0", "1", "2", "3", "all"], default="all",
                        help="Which phase to run (default: all)")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    midi, fm1_idx, line_idx = setup_hw()

    try:
        if args.phase in ("0", "all"):
            run_phase0(midi, fm1_idx, line_idx)
        if args.phase in ("1", "all"):
            run_phase1(midi, fm1_idx, line_idx)
        if args.phase in ("2", "all"):
            run_phase2(midi, fm1_idx, line_idx)
        if args.phase in ("3", "all"):
            run_phase3(midi, fm1_idx, line_idx)
    finally:
        kill_notes(midi)
        midi.close()

    print("\n" + "=" * 70)
    print("ALL PHASES COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
