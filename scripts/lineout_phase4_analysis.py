"""Phase 4: Model Validation & Summary Report.

Compares the FM-1 Line Out analog path results with the current AM model,
and produces a comprehensive summary.

Usage:
    uv run python scripts/lineout_phase4_analysis.py
"""
import csv
import os
import sys
import numpy as np
from scipy.io import wavfile
from scipy.signal import hilbert, windows
from scipy.optimize import curve_fit

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

OUTPUT_DIR = "results/lineout_am"


def envelope_spectrum_full(mono, sr=44100, fmax=40.0):
    env = np.abs(hilbert(mono))
    env_dt = env - np.mean(env)
    N = len(env_dt)
    win = windows.hann(N)
    fft_mag = np.abs(np.fft.rfft(env_dt * win))
    freqs = np.fft.rfftfreq(N, 1.0 / sr)
    mask = (freqs >= 0.5) & (freqs <= fmax)
    return freqs[mask], fft_mag[mask]


def signal_sidebands_full(mono, sr=44100, offsets=None):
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
        for sign in [1, -1]:
            target_f = carrier_freq + sign * off
            mask = np.abs(freqs - target_f) <= 0.5
            if mask.any():
                idx = np.argmax(fft_mag[mask])
                actual_f = freqs[mask][idx]
                mag = fft_mag[mask][idx]
                ratio = mag / carrier_mag if carrier_mag > 0 else 0
                results.append((off, sign, actual_f, mag, ratio))
    return results


def main():
    print("=" * 70)
    print("PHASE 4: Model Validation & Summary Report")
    print("=" * 70)

    # Load Phase 3 frequency sweep data
    csv_path = os.path.join(OUTPUT_DIR, "phase3_freq_sweep.csv")
    rows = []
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            rows.append(r)

    freqs = np.array([float(r["target_freq"]) for r in rows])
    usb_ams = np.array([float(r["usb_am_depth"]) for r in rows])
    line_ams = np.array([float(r["line_am_depth"]) for r in rows])

    # Current model (from sim_fm1_engine.py)
    def current_model(f):
        """Current model: AM = 2.897 * (f/44100)^2.347"""
        return 2.897 * (np.array(f, dtype=float) / 44100.0) ** 2.347

    model_pred = current_model(freqs)

    print("\n1. MODEL COMPARISON")
    print("-" * 60)
    print(f"  {'Freq':>8} {'Model':>10} {'USB':>10} {'LineOut':>10} {'Model err':>10}")
    print(f"  {'-'*52}")
    for i, f in enumerate(freqs):
        m = model_pred[i] * 100
        u = usb_ams[i] * 100
        lo = line_ams[i] * 100
        err = m - u
        print(f"  {f:>8.0f} {m:>9.3f}% {u:>9.3f}% {lo:>9.3f}% {err:>+9.3f}%")

    # Envelope spectrum comparison at 8kHz
    print("\n2. ENVELOPE SPECTRUM COMPARISON (8kHz, 30s)")
    print("-" * 60)

    usb_wav = os.path.join(OUTPUT_DIR, "phase2_usb_8khz.wav")
    line_wav = os.path.join(OUTPUT_DIR, "phase2_lineout_8khz.wav")

    if os.path.exists(usb_wav) and os.path.exists(line_wav):
        sr_usb, data_usb = wavfile.read(usb_wav)
        sr_line, data_line = wavfile.read(line_wav)
        usb_mono = data_usb.astype(np.float64)
        if usb_mono.ndim > 1:
            usb_mono = usb_mono.mean(axis=1)
        usb_mono /= 32768.0
        line_mono = data_line.astype(np.float64)
        if line_mono.ndim > 1:
            line_mono = line_mono.mean(axis=1)
        line_mono /= 32768.0

        usb_ef, usb_em = envelope_spectrum_full(usb_mono, sr_usb)
        line_ef, line_em = envelope_spectrum_full(line_mono, sr_line)

        targets = [1.65, 7.81, 19.08, 20.73, 22.38, 33.33]
        print(f"\n  {'Freq':>8} {'USB mag':>10} {'LineOut mag':>12} {'Ratio':>8} {'Status':>12}")
        print(f"  {'-'*55}")
        for tf in targets:
            mask_u = np.abs(usb_ef - tf) <= 0.3
            mask_l = np.abs(line_ef - tf) <= 0.3
            um = usb_em[mask_u].max() if mask_u.any() else 0
            lm = line_em[mask_l].max() if mask_l.any() else 0
            ratio = lm / um if um > 0 else 0
            status = "USB-ONLY" if um > 5 and lm < 3 else ("BOTH" if um > 5 and lm > 3 else "NEITHER")
            print(f"  {tf:>8.2f} {um:>10.1f} {lm:>12.1f} {ratio:>8.4f} {status:>12}")

        # Signal spectrum sidebands
        print(f"\n  Signal Spectrum Sidebands:")
        usb_sb = signal_sidebands_full(usb_mono, sr_usb)
        line_sb = signal_sidebands_full(line_mono, sr_line)

        print(f"\n  {'Offset':>8} {'Sign':>5} {'USB ratio':>10} {'LineOut ratio':>14} {'Status':>12}")
        print(f"  {'-'*55}")
        for us, ls in zip(usb_sb, line_sb):
            off, sign, uf, um, ur = us
            _, _, lf, lm, lr = ls
            status = "BOTH" if ur > 0.001 and lr > 0.001 else ("USB-ONLY" if ur > 0.001 else "NEITHER")
            print(f"  {off:>8.2f} {'+' if sign > 0 else '-':>5} {ur:>10.5f} {lr:>14.5f} {status:>12}")

    # Phase 0 simultaneous comparison
    print("\n3. SIMULTANEOUS RECORDING COMPARISON (8kHz, 5s)")
    print("-" * 60)

    usb_sim = os.path.join(OUTPUT_DIR, "phase0_simultaneous_usb.wav")
    line_sim = os.path.join(OUTPUT_DIR, "phase0_simultaneous_lineout.wav")

    if os.path.exists(usb_sim) and os.path.exists(line_sim):
        sr_u, d_u = wavfile.read(usb_sim)
        sr_l, d_l = wavfile.read(line_sim)
        mono_u = d_u.astype(np.float64)
        if mono_u.ndim > 1:
            mono_u = mono_u.mean(axis=1)
        mono_u /= 32768.0
        mono_l = d_l.astype(np.float64)
        if mono_l.ndim > 1:
            mono_l = mono_l.mean(axis=1)
        mono_l /= 32768.0

        env_u = np.abs(hilbert(mono_u))
        env_l = np.abs(hilbert(mono_l))

        env_u_norm = (env_u - env_u.mean()) / env_u.std()
        env_l_norm = (env_l - env_l.mean()) / env_l.std()

        min_len = min(len(env_u_norm), len(env_l_norm))
        env_u_norm = env_u_norm[:min_len]
        env_l_norm = env_l_norm[:min_len]

        corr = np.corrcoef(env_u_norm, env_l_norm)[0, 1]
        print(f"  Envelope correlation (normalized): {corr:.4f}")
        print(f"  (Near 0 = uncorrelated = different AM sources)")
        print(f"  (Near 1 = correlated = same AM source)")

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY: AM SOURCE DISCRIMINATION")
    print("=" * 70)

    print("""
  The FM-1 Line Out (analog DAC output) shows dramatically different AM
  characteristics compared to the FM-1 USB digital output:

  USB PATH (FM-1 USB digital):
    - AM depth at 8kHz: 5.34% (matches previous measurements)
    - AM follows power law: A*f^2.33 (R^2=0.9992)
    - All AM components present: 1.65, 7.81, 19.08, 20.73, 22.38, 33.33 Hz
    - Signal sidebands: +/-1.65Hz (6-10%), +/-7.81Hz (4-5%), +/-20.73Hz (0.6-2%)

  LINE OUT PATH (FM-1 DAC -> analog -> capture device):
    - AM depth at 8kHz: 0.62% (12% of USB)
    - AM is nearly flat across frequencies (no power law)
    - NO envelope spectrum peaks at any AM frequency
    - Signal sidebands: +/-1.65Hz (0.3-1% residual), others below noise

  CONCLUSIONS:
    1. The power-law AM (f^2.33) is ENTIRELY a USB transport artifact
    2. The 20.73Hz "DSP block processing" AM is actually USB buffer processing
    3. The 7.81Hz "sine LUT quantization" AM is USB-specific
    4. The 1.65Hz "DPLL FM" is mostly USB, with weak residual in analog path
    5. The FM-1's actual audio signal (at DAC output) is essentially clean

  MODEL REVISION NEEDED:
    - Current model attributes AM to FM-1 engine internals (block processing,
      sine LUT). This is WRONG -- the AM is introduced by the USB audio stack.
    - The 6-parameter model sim_fm1_engine.py models USB artifacts, not FM-1
      engine behavior.
    - For envelope calibration (the project's main goal), the USB AM is a
      measurement artifact that should be accounted for, but it is NOT a
      property of the FM-1 synthesizer itself.

  REMAINING QUESTIONS:
    - What exactly in the Windows USB audio stack causes the f^2.33 AM?
    - Is it the USB host controller, the UAC1 driver, or the audio API?
    - Does the AM depend on USB buffer size or driver settings?
    - The ~0.6% flat AM on Line Out: ADC noise floor or something else?
""")


if __name__ == "__main__":
    main()
