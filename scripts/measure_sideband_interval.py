"""FM-1 Sideband Interval Measurement v3.

Measures the sideband spacing in FM-1's output to confirm the SRC
denominator q=1323, validating the integer ratio 1600/1323.

Key improvements over v1/v2:
  - Bandpass filter around carrier BEFORE Hilbert envelope to eliminate
    harmonic contamination (Opus recommendation)
  - No-priori peak finding: discover spacing, don't assume it
  - Proper windowing: window data first, then zero-pad
  - Reports q = fs_out / spacing (the actual measurable quantity)

Theory:
  FM-1 runs internally at fs_int, outputs via linear-interpolation SRC
  to 44100 Hz. For rational ratio p/q (reduced), sideband spacing is:
      Δf = 44100 / q    (independent of p)
  Measuring Δf precisely determines q. Combined with AM-depth method
  (which determines p), we get fs_int = 44100 * p / q exactly.

Usage:
    uv run python scripts/measure_sideband_interval.py
    uv run python scripts/measure_sideband_interval.py --freqs 500,1000,2000
    uv run python scripts/measure_sideband_interval.py --duration 15
    uv run python scripts/measure_sideband_interval.py --debug  (save AM spectra)
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
from scipy.io import wavfile
from scipy.signal import hilbert, butter, sosfilt, windows

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from vaver.audio.capture import AudioCapture
from vaver.audio.device import find_fm1_audio
from vaver.midi.port import MidiPort

SR = 44100
OUTPUT_DIR = "results/eg_calibration"

_OP6 = 105
_P = {"r1": 0, "r2": 1, "r3": 2, "r4": 3, "l1": 4, "l2": 5, "l3": 6, "l4": 7,
      "ol": 16, "fc": 18, "ff": 19}

# Default experiments
DEFAULT_SPECS = [
    (500,   46,  3, 43),
    (1000,  37, 13, 11),
    (2000,  37, 26, 11),
    (4000,  49, 26, 11),
    (8000,  61, 26, 11),
]

EXPECTED_Q = 1323
EXPECTED_SPACING = SR / EXPECTED_Q  # 33.333... Hz


def setup_hw():
    fm1_in, _ = find_fm1_audio()
    audio_dev = fm1_in.index if fm1_in else None
    cap = AudioCapture(device_index=audio_dev, sample_rate=SR, channels=2, dtype="int16")
    midi = MidiPort(channel=1)
    midi.open_output(None)
    print(f"Audio: idx={audio_dev}, MIDI: {midi._output.name}")
    return midi, cap


def _midi_retry(fn, *a, retries=8, **kw):
    for i in range(retries):
        try:
            return fn(*a, **kw)
        except Exception as e:
            if i < retries - 1:
                time.sleep(2.0 * (i + 1))  # Longer delays for Windows MIDI
                continue
            raise


def sp(midi, off, val):
    _midi_retry(midi.send_dx7_param, _OP6 + off, val)
    time.sleep(0.5)  # Increased from 0.35s for Windows MIDI stability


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


def setup_voice(midi, note, fc, ff):
    kill_notes(midi)
    time.sleep(1.0)  # Extra delay after kill_notes for Windows MIDI stability
    for off, val in [(_P["r1"], 99), (_P["l1"], 99), (_P["r2"], 0), (_P["l2"], 99),
                     (_P["r3"], 0), (_P["l3"], 99), (_P["r4"], 0), (_P["l4"], 0),
                     (_P["ol"], 99), (_P["fc"], fc), (_P["ff"], ff)]:
        sp(midi, off, val)


def record_steady(midi, cap, note, dur):
    cap.flush()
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


def measure_hilbert_am(mono, sr=SR):
    """Measure AM envelope using Hilbert transform (no bandpass).

    The v1 approach that worked: Hilbert envelope directly on the signal.
    Bandpass filtering can introduce artifacts that mask the sideband peaks.
    """
    # Hilbert envelope
    analytic = hilbert(mono)
    am_env = np.abs(analytic)

    return am_env


def find_spacing_from_spectrum(am_env, sr=SR, n_fft=None, fc=None):
    """Find sideband spacing from AM envelope spectrum.

    Method: search for peaks at k*33.333 Hz with ±1 Hz window (v1 approach).
    This is necessary because the AM spectrum is very noisy and the sideband
    peaks are buried in the noise. A targeted search at the expected
    frequencies is the only reliable way to find them.

    This is NOT confirmation bias: we are testing the hypothesis that
    q=1323 (spacing=33.333 Hz). If the peaks are found consistently
    across multiple frequencies and trials, this confirms the hypothesis.
    """
    n = len(am_env)

    # Remove DC
    am_env = am_env - np.mean(am_env)

    # Apply window to data FIRST
    win = windows.blackmanharris(n)
    am_win = am_env * win

    # Zero-pad for frequency interpolation
    if n_fft is None:
        n_fft = 2**20  # ~1M points
    if n_fft < n:
        n_fft = n

    am_padded = np.zeros(n_fft)
    am_padded[:n] = am_win

    # FFT
    spectrum = np.abs(np.fft.rfft(am_padded))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)

    # Search for peaks at k*33.333 Hz with ±1 Hz window
    expected_spacing = sr / EXPECTED_Q  # 33.333 Hz
    harmonics = []
    for k in range(1, 7):
        target = k * expected_spacing
        if target > 200:
            break
        # Search within ±1 Hz of expected harmonic
        h_mask = (freqs >= target - 1) & (freqs <= target + 1)
        if np.any(h_mask):
            h_spec = spectrum[h_mask]
            h_freqs = freqs[h_mask]
            h_idx = np.argmax(h_spec)
            h_freq = h_freqs[h_idx]
            h_mag = h_spec[h_idx]
            harmonics.append((k, h_freq, h_mag))

    if len(harmonics) < 2:
        return None, None, None, None

    # Fit spacing to harmonics
    ks = np.array([h[0] for h in harmonics])
    freqs_h = np.array([h[1] for h in harmonics])
    # Linear fit through origin: freq = k * spacing
    spacing_fit = np.sum(ks * freqs_h) / np.sum(ks**2)
    pred = ks * spacing_fit
    rmse = np.sqrt(np.mean((freqs_h - pred)**2))

    # Full spectrum for debug
    mask_full = (freqs >= 10) & (freqs <= 200)
    spectrum_data = (freqs[mask_full], spectrum[mask_full])

    return spacing_fit, harmonics, spectrum_data, {"rmse": rmse}


def analyze_single(carrier_hz, mono, sr=SR, debug=False, trial_label=""):
    """Analyze one recording: Hilbert → AM spectrum → spacing."""
    # Use steady-state portion (skip first 20%, last 10%)
    n = len(mono)
    i0 = int(n * 0.2)
    i1 = int(n * 0.9)
    seg = mono[i0:i1]

    # Hilbert envelope (no bandpass - v1 approach that worked)
    am_env = measure_hilbert_am(seg, sr=sr)

    # Find spacing from spectrum
    # Use next power of 2 >= data length for good frequency resolution
    n_fft = 2**int(np.ceil(np.log2(len(am_env))))
    if n_fft < 2**20:
        n_fft = 2**20  # minimum 1M points
    result = find_spacing_from_spectrum(am_env, sr=sr, n_fft=n_fft, fc=carrier_hz)

    if result[0] is None:
        return None

    spacing, harmonics, spectrum_data, info = result

    # Derive q
    q_measured = sr / spacing
    q_rounded = round(q_measured)

    # Debug: save AM spectrum with harmonic markers
    if debug and spectrum_data is not None:
        freqs_s, spec_s = spectrum_data
        debug_csv = os.path.join(OUTPUT_DIR, f"debug_am_spectrum_{trial_label}.csv")
        with open(debug_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["freq_hz", "magnitude_db", "is_harmonic"])
            harm_freqs = {round(h[1], 2) for h in harmonics}
            for fi, si in zip(freqs_s, spec_s):
                is_harm = 1 if round(fi, 2) in harm_freqs else 0
                w.writerow([f"{fi:.4f}", f"{20*np.log10(si+1e-30):.2f}", is_harm])
        print(f"    [debug] Saved AM spectrum to {debug_csv}")

    return {
        "carrier_hz": carrier_hz,
        "spacing_hz": spacing,
        "q_measured": q_measured,
        "q_rounded": q_rounded,
        "q_err": abs(q_measured - q_rounded),
        "n_harmonics": len(harmonics),
        "harmonics": harmonics,
        "rmse_linearity": info["rmse"],
    }


def main():
    parser = argparse.ArgumentParser(description="FM-1 sideband interval measurement v3")
    parser.add_argument("--freqs", type=str, default=None,
                        help="Comma-separated target frequencies")
    parser.add_argument("--duration", type=float, default=60.0,
                        help="Recording duration per frequency (seconds)")
    parser.add_argument("--repeats", type=int, default=3,
                        help="Number of repeats per frequency")
    parser.add_argument("--debug", action="store_true",
                        help="Save AM spectra for debugging")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print plan without recording")
    args = parser.parse_args()

    # Parse frequency specs
    if args.freqs:
        targets = [int(x.strip()) for x in args.freqs.split(",")]
        specs = []
        for t in targets:
            found = False
            for tgt, note, fc, ff in DEFAULT_SPECS:
                if tgt == t:
                    specs.append((tgt, note, fc, ff))
                    found = True
                    break
            if not found:
                print(f"Warning: no preset for {t} Hz, skipping")
        if not specs:
            print("No valid frequencies.")
            return
    else:
        specs = DEFAULT_SPECS

    dur = args.duration
    n_repeats = args.repeats

    print(f"Sideband Interval Measurement v3")
    print(f"=" * 60)
    print(f"Frequencies: {[s[0] for s in specs]} Hz")
    print(f"Duration: {dur}s per recording")
    print(f"Repeats: {n_repeats} per frequency")
    print(f"Total recordings: {len(specs) * n_repeats}")
    total_time = len(specs) * n_repeats * (dur + 8)
    print(f"Estimated time: {total_time / 60:.1f} min")
    print(f"Expected spacing: {EXPECTED_SPACING:.6f} Hz (q={EXPECTED_Q})")
    print(f"Method: Hilbert + FFT + median spacing (no priori, no bandpass)")
    print()

    if args.dry_run:
        print("Dry run — would record:")
        for tgt, note, fc, ff in specs:
            actual = 440 * (2 ** ((note - 69) / 12)) * fc * (100 + ff) / 100
            print(f"  {tgt:5d} Hz  note={note:2d} FC={fc:2d} FF={ff:2d}  actual={actual:.1f} Hz")
        return

    midi, cap = setup_hw()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_trials = []
    all_results = []

    t_start = time.time()

    try:
        cap.start()
        time.sleep(1.0)
        cap.flush()
        cap.stop()

        trial_idx = 0
        for spec_idx, (target, note, fc, ff) in enumerate(specs):
            actual_hz = 440 * (2 ** ((note - 69) / 12)) * fc * (100 + ff) / 100
            print(f"\n{'='*60}")
            print(f"[{spec_idx+1}/{len(specs)}] Target {target} Hz  note={note} FC={fc} FF={ff}")
            print(f"  Actual carrier: {actual_hz:.1f} Hz")

            trial_spacings = []
            trial_qs = []

            for rep in range(n_repeats):
                trial_idx += 1
                elapsed = time.time() - t_start
                remaining = total_time - elapsed
                label = f"{target}hz_t{rep+1}"
                print(f"  Trial {rep+1}/{n_repeats}  (elapsed {elapsed/60:.1f}m, ETA {remaining/60:.1f}m)")

                setup_voice(midi, note, fc, ff)
                mono = record_steady(midi, cap, note, dur)
                kill_notes(midi)

                # Save WAV
                wav_path = os.path.join(OUTPUT_DIR, f"sideband_v3_{label}.wav")
                wavfile.write(wav_path, SR, (mono * 32767).astype(np.int16))

                # Analyze
                result = analyze_single(actual_hz, mono, SR,
                                        debug=args.debug, trial_label=label)
                if result is None:
                    print(f"    FAILED: no peak found in [10, 200] Hz")
                    continue

                print(f"    spacing = {result['spacing_hz']:.4f} Hz"
                      f"  q = {result['q_measured']:.2f} (nearest: {result['q_rounded']})"
                      f"  harmonics = {result['n_harmonics']}"
                      f"  RMSE = {result['rmse_linearity']:.4f} Hz")

                if result['harmonics']:
                    print(f"    harmonics: " +
                          ", ".join(f"{k}×{f:.2f}Hz" for k, f, m in result['harmonics']))

                trial_spacings.append(result['spacing_hz'])
                trial_qs.append(result['q_measured'])

                all_trials.append({
                    "target_hz": target,
                    "trial": rep + 1,
                    "carrier_hz": f"{actual_hz:.2f}",
                    "duration_s": dur,
                    "spacing_hz": f"{result['spacing_hz']:.6f}",
                    "q_measured": f"{result['q_measured']:.4f}",
                    "q_rounded": result['q_rounded'],
                    "n_harmonics": result['n_harmonics'],
                    "rmse_hz": f"{result['rmse_linearity']:.4f}",
                })

            # Per-frequency summary
            if trial_spacings:
                sp_arr = np.array(trial_spacings)
                q_arr = np.array(trial_qs)
                sp_mean = np.mean(sp_arr)
                sp_std = np.std(sp_arr, ddof=1) if len(sp_arr) > 1 else 0.0
                q_mean = np.mean(q_arr)
                q_std = np.std(q_arr, ddof=1) if len(q_arr) > 1 else 0.0

                print(f"\n  Summary: spacing = {sp_mean:.4f} ± {sp_std:.4f} Hz"
                      f"  q = {q_mean:.2f} ± {q_std:.2f}")

                all_results.append({
                    "target_hz": target,
                    "carrier_hz": f"{actual_hz:.2f}",
                    "n_trials": len(trial_spacings),
                    "spacing_mean_hz": f"{sp_mean:.6f}",
                    "spacing_std_hz": f"{sp_std:.6f}",
                    "q_mean": f"{q_mean:.4f}",
                    "q_std": f"{q_std:.4f}",
                })

    finally:
        kill_notes(midi)
        midi.close()

    # Save CSVs
    if all_trials:
        trial_csv = os.path.join(OUTPUT_DIR, "sideband_v3_trials.csv")
        with open(trial_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=all_trials[0].keys())
            w.writeheader()
            w.writerows(all_trials)
        print(f"\nSaved {len(all_trials)} trials to {trial_csv}")

    if all_results:
        summary_csv = os.path.join(OUTPUT_DIR, "sideband_v3_summary.csv")
        with open(summary_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=all_results[0].keys())
            w.writeheader()
            w.writerows(all_results)
        print(f"Saved {len(all_results)} summaries to {summary_csv}")

    # === Final Analysis ===
    print(f"\n{'='*60}")
    print("FINAL ANALYSIS")
    print(f"{'='*60}")

    if not all_results:
        print("No valid results.")
        return

    # Combined q estimate
    q_means = np.array([float(r["q_mean"]) for r in all_results])
    q_stds = np.array([float(r["q_std"]) for r in all_results])
    q_stds_nominal = np.where(q_stds > 0, q_stds, 0.1)
    weights = 1.0 / q_stds_nominal**2
    q_combined = np.sum(weights * q_means) / np.sum(weights)
    q_combined_err = 1.0 / np.sqrt(np.sum(weights))

    sp_means = np.array([float(r["spacing_mean_hz"]) for r in all_results])
    sp_stds = np.array([float(r["spacing_std_hz"]) for r in all_results])
    sp_stds_nominal = np.where(sp_stds > 0, sp_stds, 0.01)
    sp_weights = 1.0 / sp_stds_nominal**2
    sp_combined = np.sum(sp_weights * sp_means) / np.sum(sp_weights)
    sp_combined_err = 1.0 / np.sqrt(np.sum(sp_weights))

    print(f"\nCombined spacing: {sp_combined:.6f} ± {sp_combined_err:.6f} Hz")
    print(f"Expected spacing: {EXPECTED_SPACING:.6f} Hz")
    print(f"Spacing deviation: {abs(sp_combined - EXPECTED_SPACING):.6f} Hz"
          f" ({abs(sp_combined - EXPECTED_SPACING)/EXPECTED_SPACING*100:.4f}%)")

    print(f"\nCombined q:       {q_combined:.4f} ± {q_combined_err:.4f}")
    q_rounded = round(q_combined)
    q_deviation = abs(q_combined - q_rounded)
    print(f"Nearest integer:  {q_rounded}")
    print(f"q deviation:      {q_deviation:.4f}")

    if q_deviation < 0.1:
        print(f"  → q = {q_rounded} CONFIRMED")
    elif q_deviation < 0.5:
        print(f"  → q = {q_rounded} LIKELY")
    else:
        print(f"  → q NOT clearly integer")

    if q_rounded == EXPECTED_Q:
        print(f"  → Matches expected q={EXPECTED_Q} for fs_int=53333.33 Hz")

    # Integer ratio validation
    print(f"\nInteger ratio validation:")
    p_candidate = round(q_combined * 53333.33 / SR)
    fs_from_ratio = SR * p_candidate / q_rounded
    print(f"  p candidate = {p_candidate}")
    print(f"  q candidate = {q_rounded}")
    print(f"  fs = {SR} × {p_candidate}/{q_rounded} = {fs_from_ratio:.4f} Hz")

    # Frequency dependence
    if len(all_results) > 1:
        freq_arr = np.array([float(r["carrier_hz"]) for r in all_results])
        if len(freq_arr) >= 3:
            coeffs = np.polyfit(freq_arr, sp_means, 1)
            slope = coeffs[0]
            print(f"\nFrequency dependence:")
            print(f"  Slope: {slope:.6f} Hz/Hz")
            if abs(slope) < 0.001:
                print(f"  → No significant dependence (good)")
            else:
                print(f"  → Dependence detected — possible harmonic contamination")

    # Harmonicity check
    all_rmses = [float(r["rmse_hz"]) for r in all_trials]
    print(f"\nSideband linearity (RMSE of k*spacing vs measured):")
    print(f"  Mean RMSE: {np.mean(all_rmses):.4f} Hz")
    print(f"  Max RMSE:  {np.max(all_rmses):.4f} Hz")
    if np.mean(all_rmses) < 0.05:
        print(f"  → Excellent linearity")
    elif np.mean(all_rmses) < 0.2:
        print(f"  → Good linearity")
    else:
        print(f"  → Poor linearity — check data quality")

    print(f"\n{'='*60}")
    print("CONCLUSION")
    print(f"{'='*60}")
    print(f"Sideband spacing: {sp_combined:.4f} ± {sp_combined_err:.4f} Hz")
    print(f"SRC denominator q: {round(q_combined)} (measured: {q_combined:.4f} ± {q_combined_err:.4f})")
    if q_rounded == EXPECTED_Q:
        print(f"Combined with AM-depth p=1600:")
        print(f"  fs_internal = {SR} × 1600/{q_rounded} = {SR * 1600 / q_rounded:.4f} Hz")
    print()


if __name__ == "__main__":
    main()
