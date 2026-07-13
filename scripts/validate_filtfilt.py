"""Validate filtfilt vs sosfilt for envelope extraction.

Compares zero-phase (filtfilt) vs forward-only (sosfilt) bandpass filtering
for Hilbert envelope extraction across a range of attack speeds.

Records FM-1 hardware audio at various R1 values, then extracts envelopes
using both methods and quantifies the difference.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import sounddevice as sd
from scipy.signal import butter, sosfilt, filtfilt, hilbert

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from vaver.audio.device import find_input_device
from vaver.midi.port import MidiPort

SR = 44100
NOTE = 60
VELOCITY = 100
OUTPUT_DIR = "results/validate_filtfilt"
_OP6 = 105


def set_op6_envelope(midi, r1, r2, r3, r4, l1, l2, l3, l4):
    """Set OP6 envelope parameters."""
    for pn, v in [(_OP6, r1), (_OP6 + 1, r2), (_OP6 + 2, r3), (_OP6 + 3, r4),
                   (_OP6 + 4, l1), (_OP6 + 5, l2), (_OP6 + 6, l3), (_OP6 + 7, l4)]:
        midi.send_dx7_param(pn, v)
        time.sleep(0.1)


def extract_envelope(mono, sr, method="sosfilt"):
    """Extract Hilbert envelope of 2093Hz carrier using bandpass filter.

    Parameters
    ----------
    method : str
        'sosfilt' for forward-only (current method, causal, has phase delay)
        'filtfilt' for zero-phase (bidirectional, no phase distortion)
    """
    nyq = sr / 2.0
    sos = butter(4, [max(1.0, 2093 - 1000) / nyq, min(nyq - 1.0, 2093 + 1000) / nyq],
                 btype='band', output='sos')
    if method == "filtfilt":
        b, a = butter(4, [max(1.0, 2093 - 1000) / nyq, min(nyq - 1.0, 2093 + 1000) / nyq],
                      btype='band')
        filtered = filtfilt(b, a, mono)
    else:
        filtered = sosfilt(sos, mono)
    return np.abs(hilbert(filtered)), filtered


def measure_attack_params(env, sr, note_on_sample):
    """Measure key attack parameters from an envelope.

    onset is detected as the first sample after note_on_sample
    where envelope exceeds 2% of peak.
    """
    peak_val = env.max()
    peak_idx = int(np.argmax(env))

    # Locate onset: first sample after note_on exceeding 2% of peak
    onset = note_on_sample
    for i in range(note_on_sample, min(peak_idx + 1, len(env))):
        if env[i] > peak_val * 0.02:
            onset = max(note_on_sample, i - 2)
            break

    # 10% and 90% crossing (after onset)
    rise_10 = rise_90 = None
    for i in range(onset, peak_idx):
        if rise_10 is None and env[i] >= peak_val * 0.10:
            rise_10 = i
        if rise_90 is None and env[i] >= peak_val * 0.90:
            rise_90 = i
        if rise_10 is not None and rise_90 is not None:
            break

    rise_ms = (rise_90 - rise_10) / sr * 1000.0 if (rise_10 and rise_90) else None
    return {
        "onset_sample": onset,
        "onset_ms": onset / sr * 1000.0,
        "note_on_ms": note_on_sample / sr * 1000.0,
        "peak_sample": peak_idx,
        "peak_val": float(peak_val),
        "rise_10_90_ms": rise_ms,
    }


def record_and_analyze(midi, dev_idx, r1, duration, sr):
    """Record HW at a given R1 value and analyze both filter methods."""
    tcfg0 = time.time()
    set_op6_envelope(midi, r1, 99, 99, 99, 99, 99, 99, 0)
    tcfg1 = time.time()
    midi.send_pc(127)
    time.sleep(0.3)
    set_op6_envelope(midi, r1, 99, 99, 99, 99, 99, 99, 0)
    tcfg2 = time.time()

    pre_silence = 0.3
    total_samples = int((duration + pre_silence) * sr)
    midi.send_note_on(NOTE, VELOCITY)
    trec0 = time.time()
    rec = sd.rec(total_samples, samplerate=sr, device=dev_idx,
                 channels=2, dtype='float32', blocking=True)
    trec1 = time.time()
    midi.send_note_off(NOTE)
    time.sleep(0.1)

    mono = rec.mean(axis=1)
    note_on_sample = int(pre_silence * sr)
    tenv0 = time.time()

    # Extract envelopes with both methods
    env_sos, _ = extract_envelope(mono, sr, method="sosfilt")
    env_filt, _ = extract_envelope(mono, sr, method="filtfilt")

    sos_params = measure_attack_params(env_sos, sr, note_on_sample)
    filt_params = measure_attack_params(env_filt, sr, note_on_sample)
    tenv1 = time.time()

    # Compare envelopes: RMS difference in the active region
    ml = min(len(env_sos), len(env_filt))
    env_sos_trim = env_sos[:ml]
    env_filt_trim = env_filt[:ml]
    peak = max(env_sos_trim.max(), env_filt_trim.max(), 1e-12)
    active = (env_sos_trim > peak * 0.02) & (env_filt_trim > peak * 0.02)
    if active.sum() > 10:
        rms_diff = np.sqrt(np.mean((env_sos_trim[active] - env_filt_trim[active]) ** 2))
        rms_db = 20 * np.log10(max(rms_diff / peak, 1e-20))
    else:
        rms_diff = 0.0
        rms_db = -200.0

    # Cross-correlation to measure relative time shift
    c_start = max(0, note_on_sample - int(0.1 * sr))
    c_end = min(ml, note_on_sample + int(duration * sr * 1.2))
    if c_end > c_start + 100:
        corr = np.correlate(env_filt_trim[c_start:c_end], env_sos_trim[c_start:c_end], mode='full')
        lag = np.argmax(corr) - (c_end - c_start) + 1
        lag_ms = lag / sr * 1000.0
    else:
        lag_ms = 0.0

    # Timing breakdown
    cfg1 = (tcfg1 - tcfg0) * 1000
    cfg2 = (tcfg2 - tcfg1) * 1000
    rec_ms = (trec1 - trec0) * 1000
    env_ms = (tenv1 - tenv0) * 1000

    return {
        "r1": r1,
        "sos": sos_params,
        "filt": filt_params,
        "onset_diff_ms": (sos_params["onset_ms"] - filt_params["onset_ms"]),
        "rise_diff_ms": ((sos_params["rise_10_90_ms"] or 0) - (filt_params["rise_10_90_ms"] or 0)),
        "env_rms_db": rms_db,
        "cc_lag_ms": lag_ms,
        "timing": f"cfg1={cfg1:.0f} cfg2={cfg2:.0f} rec={rec_ms:.0f} env={env_ms:.0f}ms",
    }


def duration_for_r1(r1):
    """Select recording duration based on expected attack time."""
    if r1 <= 5:
        return 10.0   # ~6-13s attack
    elif r1 <= 10:
        return 10.0   # ~7s attack
    elif r1 <= 20:
        return 6.0    # ~3s attack
    elif r1 <= 35:
        return 3.0    # ~0.5-1s attack
    else:
        return 1.5    # <500ms attack


def main():
    parser = argparse.ArgumentParser(description="Validate filtfilt vs sosfilt")
    parser.add_argument("--audio-device", "-a", default="FM-1 Audio")
    parser.add_argument("--midi-device", "-m", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Device setup
    dev = find_input_device(args.audio_device)
    if dev is None:
        dev = find_input_device("FM-1")
    if dev is None:
        raise RuntimeError(f"Audio input matching '{args.audio_device}' not found")
    print(f"Audio: idx={dev.index} [{dev.name}]")

    # R1 values to test (covering both slow and fast attacks)
    r1_values = [0, 10, 20, 30, 50, 70, 80, 90, 99]

    if args.dry_run:
        total = sum(duration_for_r1(r) + 0.5 for r in r1_values)
        print(f"Estimated recording time: {total:.0f}s")
        return

    with MidiPort(channel=1) as midi:
        midi.open_output(args.midi_device)
        print(f"MIDI: {midi._output.name}")

        print(f"\n{'='*60}")
        print(f"filtfilt vs sosfilt comparison: {len(r1_values)} R1 values")
        print(f"{'='*60}\n")

        results = []
        for r1 in r1_values:
            dur = duration_for_r1(r1)
            print(f"R1={r1} (recording {dur:.1f}s)... ", end="", flush=True)
            t0 = time.time()
            try:
                r = record_and_analyze(midi, dev.index, r1, dur, SR)
                elapsed = time.time() - t0
                print(f"cc_lag={r['cc_lag_ms']:+.1f}ms rms={r['env_rms_db']:.1f}dB [{r['timing']}]")
                results.append(r)
            except Exception as e:
                print(f"ERROR: {e}")
            sd.stop()
            time.sleep(0.15)

    # ── Summary ──────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"{'R1':>4} {'onset_f_s':>10} {'onset_f_f':>10} {'cc_lag_ms':>10} {'Δrise_ms':>10} {'env_rms_dB':>10}")
    print("-" * 60)
    for r in results:
        print(f"{r['r1']:4d} {r['sos']['onset_ms'] - r['sos']['note_on_ms']:10.1f} "
              f"{r['filt']['onset_ms'] - r['filt']['note_on_ms']:10.1f} "
              f"{r['cc_lag_ms']:10.1f} {r['rise_diff_ms']:10.1f} {r['env_rms_db']:10.1f}")

    onset_diffs = [abs(r["onset_diff_ms"]) for r in results]
    rise_diffs = [abs(r["rise_diff_ms"]) for r in results if r["rise_diff_ms"] is not None and abs(r["rise_diff_ms"]) < 1000]
    rms_values = [r["env_rms_db"] for r in results]
    cc_lags = [abs(r["cc_lag_ms"]) for r in results]

    print(f"\nSummary:")
    print(f"  onset difference: mean={np.mean(onset_diffs):.1f}ms max={np.max(onset_diffs):.1f}ms")
    if rise_diffs:
        print(f"  rise_10_90 difference: mean={np.mean(rise_diffs):.1f}ms max={np.max(rise_diffs):.1f}ms")
    print(f"  cross-corr lag: mean={np.mean(cc_lags):.1f}ms max={np.max(cc_lags):.1f}ms")
    print(f"  envelope RMS diff: mean={np.mean(rms_values):.1f}dB max={np.max(rms_values):.1f}dB")

    # Recommendation based on cc_lag (phase delay) and env_rms (shape distortion)
    if np.max(cc_lags) > 2.0:
        print("\n*** RECOMMENDATION: switch to filtfilt (significant phase delay from sosfilt) ***")
    elif np.max(rms_values) > -30:
        print("\n*** RECOMMENDATION: switch to filtfilt (envelope shape distortion) ***")
    else:
        print("\n*** sosfilt is adequate: phase delay and shape distortion are negligible ***")


if __name__ == "__main__":
    main()
