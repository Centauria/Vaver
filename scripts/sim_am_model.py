"""Envelope transfer test: extract real gain function, apply to pure sine.

If the real Hilbert envelope = the actual gain modulation, then applying
this envelope to a pure synthetic sine should reproduce the same envelope
spectrum. This tests whether AM is a LINEAR gain modulation or if there
are nonlinear/phase effects beyond simple AM.

Usage:
    uv run python scripts/sim_am_model.py
"""
import numpy as np
from scipy.io import wavfile
from scipy.signal import hilbert
from scipy.interpolate import interp1d

SR = 44100
CARRIER = 7999.808
DURATION = 26.0
REAL_WAV = "results/eg_calibration/am_exp_d_time_stability.wav"


def corr_spectra(ef1, efr1, ef2, efr2, fmax=35):
    m1 = (efr1 >= 1) & (efr1 <= fmax)
    m2 = (efr2 >= 1) & (efr2 <= fmax)
    cf = np.linspace(1, fmax, 800)
    n1 = ef1 / ef1[m1].max() if m1.any() else ef1
    n2 = ef2 / ef2[m2].max() if m2.any() else ef2
    i1 = interp1d(efr1[m1], n1[m1], bounds_error=False, fill_value=0)(cf)
    i2 = interp1d(efr2[m2], n2[m2], bounds_error=False, fill_value=0)(cf)
    return np.corrcoef(i1, i2)[0, 1]


def env_spectrum(sig):
    env = np.abs(hilbert(sig))
    ed = env - env.mean()
    N = len(ed)
    ef = np.abs(np.fft.rfft(ed * np.hanning(N)))
    efr = np.fft.rfftfreq(N, 1 / SR)
    ef[0] = 0
    return efr, ef, env.mean(), env.std()


def main():
    print("=" * 70)
    print("Envelope Transfer Test: Is AM purely linear gain modulation?")
    print("=" * 70)

    # Load real recording
    fs, data = wavfile.read(REAL_WAV)
    mono = data.astype(np.float64)
    if mono.ndim > 1:
        mono = mono.mean(axis=1)
    mono = mono / 32768.0

    t0, t1 = 2 * SR, min(2 * SR + int(DURATION * SR), len(mono))
    seg_r = mono[t0:t1]
    seg_r -= seg_r.mean()  # segment mean for correct Hilbert

    # Real envelope spectrum
    efr_r, ef_r, ee_r, es_r = env_spectrum(seg_r)
    real_am = es_r / ee_r
    print(f"Real middle-26s: AM = {real_am * 100:.3f}%, env_mean = {ee_r:.6f}")

    # Extract real envelope function
    env_r = np.abs(hilbert(seg_r))

    # Generate pure reference sine (same duration, same DC condition)
    n = len(seg_r)
    t = np.arange(n, dtype=np.float64) / SR
    pure_sine = np.cos(2.0 * np.pi * CARRIER * t)

    # Test 1: Pure sine alone → baseline
    efr_p, ef_p, ee_p, es_p = env_spectrum(pure_sine)
    pure_am = es_p / ee_p
    print(f"Pure sine: AM = {pure_am * 100:.3f}% (numerical baseline)")

    # Test 2: Apply real envelope as gain modulation to pure sine
    # Scale to match the real signal's amplitude
    gain = env_r / env_r.mean()  # normalized gain around 1.0
    modulated = pure_sine * gain
    modulated *= ee_r / np.mean(np.abs(modulated))

    efr_m, ef_m, ee_m, es_m = env_spectrum(modulated)
    mod_am = es_m / ee_m
    corr_transfer = corr_spectra(ef_m, efr_m, ef_r, efr_r)
    print(f"\n--- Test 2: Real envelope → pure sine ---")
    print(f"Transferred AM = {mod_am * 100:.3f}% (real = {real_am * 100:.3f}%)")
    print(f"Envelope spectrum correlation = {corr_transfer:.4f}")
    if corr_transfer > 0.95:
        print(">> AM is PURELY linear gain modulation.")
        print("   Real envelope function fully captures the AM mechanism.")
    elif corr_transfer > 0.7:
        print(">> AM is MOSTLY linear gain, with some nonlinear contribution.")
    else:
        print(">> AM has SIGNIFICANT nonlinear/FM component.")
        print("   The envelope alone cannot reproduce the full AM structure.")

    # Test 3: How much does the CARRIER PHASE matter?
    # Apply real envelope to a sine at the exact same phase as the real recording
    # Extract phase from real recording analytic signal
    analytic_r = hilbert(seg_r)
    real_phase = np.angle(analytic_r)  # instantaneous phase including FM
    real_amplitude = np.abs(analytic_r)

    # Reconstruct: real_amplitude * cos(real_phase)
    # This should be identical to the original signal (Hilbert is invertible)
    reconstructed = real_amplitude * np.cos(real_phase)
    efr_rec, ef_rec, ee_rec, es_rec = env_spectrum(reconstructed)
    rec_am = es_rec / ee_rec
    corr_rec = corr_spectra(ef_rec, efr_rec, ef_r, efr_r)
    print(f"\n--- Test 3: Hilbert reconstruction (amplitude * cos(phase)) ---")
    print(f"Reconstructed AM = {rec_am * 100:.3f}%")
    print(f"Correlation with real = {corr_rec:.4f} (should be 1.0)")

    # Test 4: Apply real AMPLITUDE but use IDEAL phase (carrier without FM)
    # This isolates how much of the AM is from the envelope vs the phase
    ideal_phase = 2.0 * np.pi * CARRIER * t
    separated = real_amplitude * np.cos(ideal_phase)
    efr_sep, ef_sep, ee_sep, es_sep = env_spectrum(separated)
    sep_am = es_sep / ee_sep
    corr_sep = corr_spectra(ef_sep, efr_sep, ef_r, efr_r)
    print(f"\n--- Test 4: Real amplitude + IDEAL phase (remove FM) ---")
    print(f"Separated AM = {sep_am * 100:.3f}%")
    print(f"Correlation with real = {corr_sep:.4f}")
    loss = (1.0 - corr_sep) / (1.0 - corr_transfer + 1e-6)
    print(f"FM's relative contribution to spectral mismatch: ~{loss * 100:.0f}%")

    # Test 5: What if we model the AM as the sum of 4 narrow bands?
    # Apply real envelope but bandpass-filtered to 15-30 Hz only
    from scipy.signal import butter, filtfilt
    nyq = SR / 2
    b_low, a_low = butter(4, 15 / nyq, btype='high')
    b_hi, a_hi = butter(4, 30 / nyq, btype='low')
    env_filtered = filtfilt(b_hi, a_hi, filtfilt(b_low, a_low, gain - 1.0)) + 1.0

    modulated_filt = pure_sine * env_filtered
    modulated_filt *= ee_r / np.mean(np.abs(modulated_filt))
    efr_f, ef_f, ee_f, es_f = env_spectrum(modulated_filt)
    filt_am = es_f / ee_f
    corr_filt = corr_spectra(ef_f, efr_f, ef_r, efr_r)
    print(f"\n--- Test 5: Filtered envelope (15-30 Hz) → pure sine ---")
    print(f"Filtered AM = {filt_am * 100:.3f}%")
    print(f"Correlation with real = {corr_filt:.4f}")
    print(f">> 15-30 Hz band captures {corr_filt:.0%} of the AM structure")

    # Band-by-band comparison
    print(f"\n--- Band comparison (all 4 tests) ---")
    bands = [
        (1, 5, " 1- 5 Hz"),
        (5, 12, " 5-12 Hz"),
        (12, 17, "12-17 Hz"),
        (17, 19, "17-19 Hz"),
        (19, 20, "19-20 Hz (AM LSB)"),
        (20.4, 21.2, "20-21 Hz (AM carrier)"),
        (22, 22.6, "22-23 Hz (AM USB)"),
        (23, 29, "23-29 Hz"),
        (29, 35, "29-35 Hz"),
    ]
    ef_r_n = ef_r / ef_r[efr_r < 35].max()
    ef_m_n = ef_m / ef_m[efr_m < 35].max()
    ef_f_n = ef_f / ef_f[efr_f < 35].max()
    ef_sep_n = ef_sep / ef_sep[efr_sep < 35].max()

    print(f"  {'Band':>20s} {'Real':>8s} {'Transfer':>9s} {'Bandpass':>9s} {'NoFM':>9s}")
    for flo, fhi, label in bands:
        mr = (efr_r > flo) & (efr_r < fhi)
        mm = (efr_m > flo) & (efr_m < fhi)
        mf = (efr_f > flo) & (efr_f < fhi)
        ms = (efr_sep > flo) & (efr_sep < fhi)

        rv = np.max(ef_r_n[mr]) if mr.any() else 0
        tv = np.max(ef_m_n[mm]) if mm.any() else 0
        fv = np.max(ef_f_n[mf]) if mf.any() else 0
        sv = np.max(ef_sep_n[ms]) if ms.any() else 0
        print(f"  {label:>20s} {rv:8.4f} {tv:9.4f} {fv:9.4f} {sv:9.4f}")

    # Save comparison WAVs
    base = "results/eg_calibration"
    wavfile.write(f"{base}/am_transfer_raw.wav", SR,
                  (seg_r * 32767).astype(np.int16))
    wavfile.write(f"{base}/am_transfer_gain.wav", SR,
                  (modulated * 32767).astype(np.int16))
    wavfile.write(f"{base}/am_transfer_bandpass.wav", SR,
                  (modulated_filt * 32767).astype(np.int16))
    print(f"\nSaved: am_transfer_*.wav")

    print("\n" + "=" * 70)
    print("Done.")
    print("=" * 70)


if __name__ == "__main__":
    main()
