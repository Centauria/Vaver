"""AM Root-Cause Discrimination — Offline Analysis (No HW needed).

实验 2：双机制模型重拟合（判别 53333Hz 是否误判）
实验 4：Block glitch 自相关检测（判别 30ms/48ms buffer 假说）
实验 5：侧带幅度 vs 载波频率（判别 SRC law vs buffer law）

Usage:
    uv run python scripts/analyze_am_root_cause.py
"""
import csv
import os
import sys
import numpy as np
from scipy.io import wavfile
from scipy.signal import hilbert, periodogram
from scipy.optimize import curve_fit

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

OUTPUT_DIR = "results/eg_calibration"
AM_EXP_A = os.path.join(OUTPUT_DIR, "am_exp_a_freq_sweep.csv")
AM_EXP_D_WAV = os.path.join(OUTPUT_DIR, "am_exp_d_time_stability.wav")
SIDEBAND_WAV = os.path.join(OUTPUT_DIR, "sr_test_44100hz.wav")
AM_JUMP_WAV = os.path.join(OUTPUT_DIR, "am_jump_8khz_raw.wav")
FS_MEAS = os.path.join(OUTPUT_DIR, "fs_measurement.csv")


# ════════════════════════════════════════════════
# 实验 2：双机制模型重拟合
# ════════════════════════════════════════════════

def model_src_only(f, fs):
    """Linear-interp SRC model: m(f) = (1-cos(pi*f/fs))/2."""
    return (1.0 - np.cos(np.pi * np.array(f, dtype=float) / fs)) / 2.0


def model_dual(f, fs, A, B, c):
    """Dual mechanism: SRC (A*gain) + power-law buffer (B*f^c)."""
    return A * model_src_only(f, fs) + B * np.array(f, dtype=float) ** c


def model_dual_unified(f, A, B, c):
    """No SRC: just power-law. Tests whether fs=53333 is unnecessary."""
    return A * np.array(f, dtype=float) ** 2.0 + B * np.array(f, dtype=float) ** c


def model_powerlaw_only(f, A, c):
    """Pure power-law: A * f^c."""
    return A * np.array(f, dtype=float) ** c


def run_exp2():
    """Fit multiple models to AM vs frequency data, compare residuals."""
    print("\n" + "=" * 70)
    print("实验 2：双机制 / 多模型重拟合")
    print("=" * 70)

    rows = []
    with open(AM_EXP_A) as f:
        for r in csv.DictReader(f):
            rows.append(r)

    freqs = np.array([float(r["carrier"]) for r in rows])
    ams = np.array([float(r["am_depth"]) for r in rows])

    print(f"Data: {len(freqs)} points, f={freqs.min():.0f}-{freqs.max():.0f} Hz")

    # --- Fit 1: SRC-only, fixed fs=53333 ---
    def s1(f, A): return A * model_src_only(f, 53333.0)
    try:
        popt1, pcov1 = curve_fit(s1, freqs, ams, p0=[1.0])
        pred1 = s1(freqs, *popt1)
        r21 = 1 - np.sum((ams - pred1)**2) / np.sum((ams - np.mean(ams))**2)
        ss_res1 = np.sum((ams - pred1)**2)
        print(f"\n[M1] SRC-only (fs=53333 fixed, fit gain A):")
        print(f"  A={popt1[0]:.4f}, R²={r21:.6f}, SSR={ss_res1:.6f}")
        # Residual pattern
        res1 = ams - pred1
        lo = freqs < 3000
        mid = (freqs >= 3000) & (freqs < 10000)
        hi = freqs >= 10000
        for label, mask in [("low (<3k)", lo), ("mid (3-10k)", mid), ("hi (>10k)", hi)]:
            if mask.any():
                bias = np.mean(res1[mask]) * 100
                print(f"  residual bias {label}: {bias:+.4f}%")
    except Exception as e:
        print(f"\n[M1] Fit failed: {e}")

    # --- Fit 2: SRC-only, fs free ---
    def s2(f, fs, A): return A * model_src_only(f, fs)
    try:
        popt2, pcov2 = curve_fit(s2, freqs, ams, p0=[53333, 1.0], bounds=([20000, 0.1], [70000, 5.0]))
        fs2, A2 = popt2
        pred2 = s2(freqs, fs2, A2)
        r22 = 1 - np.sum((ams - pred2)**2) / np.sum((ams - np.mean(ams))**2)
        ss_res2 = np.sum((ams - pred2)**2)
        fs2_err = np.sqrt(pcov2[0, 0]) if pcov2.size > 0 else 0
        print(f"\n[M2] SRC-only (fs free, fit fs+A):")
        print(f"  fs={fs2:.1f}±{fs2_err:.1f} Hz, A={A2:.4f}, R²={r22:.6f}, SSR={ss_res2:.6f}")
    except Exception as e:
        print(f"\n[M2] Fit failed: {e}")

    # --- Fit 3: Dual SRC + power-law, fs=53333 fixed ---
    def s3(f, A, B, c): return model_dual(f, 53333.0, A, B, c)
    try:
        popt3, pcov3 = curve_fit(s3, freqs, ams, p0=[1.0, 1e-8, 2.3],
                                  bounds=([0.1, 1e-15, 0.5], [5.0, 1e-3, 4.0]))
        A3, B3, c3 = popt3
        pred3 = s3(freqs, A3, B3, c3)
        r23 = 1 - np.sum((ams - pred3)**2) / np.sum((ams - np.mean(ams))**2)
        ss_res3 = np.sum((ams - pred3)**2)
        err3 = np.sqrt(np.diag(pcov3)) if pcov3.size > 0 else [0, 0, 0]
        print(f"\n[M3] Dual: SRC(fs=53333 fix, gain A) + B*f^c:")
        print(f"  A={A3:.4f}±{err3[0]:.4f}, B={B3:.2e}±{err3[1]:.2e}, c={c3:.3f}±{err3[2]:.3f}")
        print(f"  R²={r23:.6f}, SSR={ss_res3:.6f}")
        # Decompose
        src_component = s3(freqs, A3, 0, 0)
        buf_component = s3(freqs, 0, B3, c3)
        for fl in [500, 4000, 8000, 12000]:
            i = np.argmin(np.abs(freqs - fl))
            src_am = src_component[i]
            buf_am = buf_component[i]
            total = src_am + buf_am
            print(f"  @{fl:.0f}Hz: SRC={src_am*100:.3f}% buf={buf_am*100:.3f}% -> total={total*100:.3f}%")
    except Exception as e:
        print(f"\n[M3] Fit failed: {e}")

    # --- Fit 4: No-SRC dual (A*f² + B*f^c), test if 53333 unnecessary ---
    def s4(f, A, B, c): return A * f**2.0 + B * np.array(f)**c
    try:
        popt4, pcov4 = curve_fit(s4, freqs, ams, p0=[1e-10, 1e-8, 2.3],
                                  bounds=([1e-16, 1e-15, 0.5], [1e-4, 1e-3, 4.0]))
        A4, B4, c4 = popt4
        pred4 = s4(freqs, A4, B4, c4)
        r24 = 1 - np.sum((ams - pred4)**2) / np.sum((ams - np.mean(ams))**2)
        ss_res4 = np.sum((ams - pred4)**2)
        err4 = np.sqrt(np.diag(pcov4)) if pcov4.size > 0 else [0, 0, 0]
        print(f"\n[M4] No-53333: A*f² + B*f^c (test if SRC unnecessary):")
        print(f"  A={A4:.2e}±{err4[0]:.2e}, B={B4:.2e}±{err4[1]:.2e}, c={c4:.3f}±{err4[2]:.3f}")
        print(f"  R²={r24:.6f}, SSR={ss_res4:.6f}")
    except Exception as e:
        print(f"\n[M4] Fit failed: {e}")

    # --- Fit 5: Pure power-law ---
    def s5(f, A, c): return A * f**c
    try:
        popt5, pcov5 = curve_fit(s5, freqs, ams, p0=[1e-10, 2.3])
        A5, c5 = popt5
        pred5 = s5(freqs, A5, c5)
        r25 = 1 - np.sum((ams - pred5)**2) / np.sum((ams - np.mean(ams))**2)
        ss_res5 = np.sum((ams - pred5)**2)
        print(f"\n[M5] Pure power-law A*f^c:")
        print(f"  A={A5:.2e}, c={c5:.4f}, R²={r25:.6f}, SSR={ss_res5:.6f}")
    except Exception as e:
        print(f"\n[M5] Fit failed: {e}")

    # Summary
    print(f"\n{'='*50}")
    print("Model comparison (lower SSR = better fit):")
    print("(M1 vs M2: does freeing fs help? M3 vs M4: does 53333 add value?)")
    print("(M4 vs M3: can a purely mathematical model with no SRC beat SRC?)")

    # Also fit on fs_measurement.csv for cross-validation
    print(f"\n--- Cross-validation: {FS_MEAS} ---")
    rows2 = []
    with open(FS_MEAS) as f2:
        for r2 in csv.DictReader(f2):
            rows2.append(r2)
    f2a = np.array([float(r2["carrier"]) for r2 in rows2])
    a2a = np.array([float(r2["am"]) for r2 in rows2])
    for model_name, fn in [("SRC fs=53333", s1), ("SRC fs free", s2)]:
        try:
            pp = curve_fit(fn, f2a, a2a, p0=[1.0] if fn == s1 else [53333, 1.0],
                          bounds=([0.1], [5.0]) if fn == s1 else ([20000, 0.1], [70000, 5.0]))[0]
            pr = fn(f2a, *pp)
            r2_cv = 1 - np.sum((a2a - pr)**2) / np.sum((a2a - np.mean(a2a))**2)
            if fn == s1:
                print(f"  {model_name}: A={pp[0]:.4f}, R²={r2_cv:.4f}")
            else:
                print(f"  {model_name}: fs={pp[0]:.0f}, A={pp[1]:.4f}, R²={r2_cv:.4f}")
        except Exception as e:
            print(f"  {model_name}: fit failed ({e})")


# ════════════════════════════════════════════════
# 实验 4：Block glitch 自相关检测
# ════════════════════════════════════════════════

def run_exp4():
    """Detect periodic block-boundary discontinuities via autocorrelation."""
    print("\n" + "=" * 70)
    print("实验 4：Block glitch 自相关检测 (48ms/30ms buffer 假说)")
    print("=" * 70)

    fs, data = wavfile.read(AM_EXP_D_WAV)
    mono = data.astype(np.float64)
    if mono.ndim > 1:
        mono = mono.mean(axis=1)
    mono = mono / 32768.0

    print(f"30s recording, fs={fs}, N={len(mono)}")

    # Use middle 26s, skip first/last 2s
    t0, t1 = 2 * fs, 28 * fs
    seg = mono[t0:t1]
    n = len(seg)

    # Candidate buffer sizes (samples) and their frequencies
    candidates = {
        1323:  "30ms buffer -> 33.33Hz (sideband)",
        2125:  "48ms USB buffer -> 20.75Hz",
        1969:  "44.7ms -> ~22.4Hz",
        2048:  "2^11 DSP block -> 21.5Hz (44100/2048)",
        2560:  "-> 17.2Hz",
        1600:  "SRC numerator -> 27.6Hz",
    }

    # Method 1: autocorrelation of |first-difference|
    # A glitch at block boundaries creates spikes in abs(diff), repeating every B samples
    diff = np.abs(np.diff(seg))
    # Optional: normalize by local envelope to reduce false positives
    env = np.abs(hilbert(seg))
    norm_diff = diff / (env[:-1] + env[1:] + 1e-10)  # almost constant for steady sine

    # Autocorrelation
    def autocorr(x, maxlag):
        xc = x - x.mean()
        result = np.zeros(maxlag)
        for lag in range(1, maxlag + 1):
            result[lag - 1] = np.dot(xc[lag:], xc[:n - 1 - lag])
        result /= np.dot(xc, xc)  # normalize
        return result

    maxlag = 5000
    print(f"\nAutocorrelation of |first_diff|, maxlag={maxlag}")

    ac = autocorr(norm_diff, maxlag)

    print(f"\nCandidate buffer sizes:")
    results = []
    for size, desc in candidates.items():
        if size < maxlag:
            val = ac[size - 1]
            # Also check nearby lags (±2) for max
            lo = max(0, size - 3)
            hi = min(maxlag, size + 3)
            nearby_max = np.max(ac[lo:hi])
            nearby_max_lag = lo + np.argmax(ac[lo:hi])

            # Significance: compare to baseline at +/-10
            bl_lo = max(0, size - 20)
            bl_hi = min(maxlag, size + 20)
            bl_vals = np.concatenate([ac[bl_lo:size - 4], ac[size + 4:bl_hi]])
            bl_mean, bl_std = np.mean(bl_vals), np.std(bl_vals)
            z = (val - bl_mean) / (bl_std + 1e-10)

            results.append((size, desc, val, nearby_max_lag, z))
            z_mark = "SIG" if z > 3.0 else "~" if z > 1.5 else ""
            print(f"  lag={size:5d} ({desc:45s}) ac={val:.6f}  z={z:+.2f} {z_mark}")
            if nearby_max_lag != size:
                print(f"    -> nearby max at lag={nearby_max_lag}: ac={nearby_max:.6f}")

    # Method 2: folding / epoch average
    # Stack segments of length B and look for consistent glitch pattern
    print(f"\n--- Folding analysis for top candidates ---")
    best = sorted(results, key=lambda x: -x[3])  # sort by z-score
    for size, desc, val, _, z in best[:3]:
        n_blocks = n // size
        if n_blocks < 10:
            continue
        stacked = seg[:n_blocks * size].reshape(n_blocks, size)
        mean_wave = stacked.mean(axis=0)
        # Look for discontinuity at block boundary (position 0)
        end_val = mean_wave[-1]
        start_val = mean_wave[0]
        body_std = np.std(np.diff(mean_wave[5:-5]))
        jump = abs(end_val - start_val)  # actually the wraparound jump
        jump_z = jump / (body_std + 1e-10)
        print(f"  {desc}: block boundary jump={jump:.6f}, z={jump_z:.1f}")
        # Also look for glitch at position 0 within a few-sample window
        glitch_window = mean_wave[:5].std()
        rest_window = mean_wave[10:].std()

    # Method 3: spectrum of abs(diff) at candidate buffer frequencies
    print(f"\n--- Spectral detection ---")
    fft = np.abs(np.fft.rfft(norm_diff))
    freq_bins = np.fft.rfftfreq(n, 1 / fs)
    for buf_hz in [20.753, 22.397, 33.333, 21.533, 17.228]:
        idx = int(round(buf_hz / (fs / n)))
        lo = max(1, idx - 2)
        hi = idx + 4
        peak = np.max(fft[lo:hi])
        peak_freq = freq_bins[lo + np.argmax(fft[lo:hi])]
        # baseline: local median
        bl_lo = max(1, idx - 30)
        bl_hi = min(len(fft) - 1, idx + 30)
        bl_val = np.median(fft[bl_lo:bl_hi])
        print(f"  {buf_hz:.2f} Hz ({44100/buf_hz:.0f} samp): spectral peak={peak:.2f} "
              f"(freq={peak_freq:.2f}Hz) rel-to-local-baseline={peak/bl_val:.2f}x")


# ════════════════════════════════════════════════
# 实验 5：侧带幅度 vs 载波频率
# ════════════════════════════════════════════════

def measure_sideband_amplitude(wavpath, fs=44100):
    """Measure carrier and 33.33Hz sideband magnitudes in signal spectrum."""
    sr, data = wavfile.read(wavpath)
    mono = data.astype(np.float64)
    if mono.ndim > 1:
        mono = mono.mean(axis=1)
    mono = mono / 32768.0

    # Middle 50%
    n = len(mono)
    seg = mono[n // 4:3 * n // 4]

    N = len(seg)
    fft = np.abs(np.fft.rfft(seg * np.hanning(N)))
    freqs = np.fft.rfftfreq(N, 1 / sr)

    # Find carrier
    ci = np.argmax(fft[1:]) + 1
    carrier_freq = freqs[ci]
    carrier_mag = fft[ci]

    # Find ±33.33Hz sideband (left sideband = carrier - 33.33)
    # This is the strongest sideband from SRC
    sb_lo = carrier_freq - 33.4
    sb_hi = carrier_freq - 33.2
    mask = (freqs > sb_lo) & (freqs < sb_hi)
    if mask.any():
        sbi = np.argmax(fft[mask])
        sb_freq = freqs[mask][sbi]
        sb_mag = fft[mask][sbi]
        sb_ratio = sb_mag / carrier_mag if carrier_mag > 0 else 0
    else:
        sb_freq, sb_mag, sb_ratio = 0, 0, 0

    # Noise floor: median in nearby region (±100Hz, excluding carrier ±10Hz)
    nf_lo = max(0, carrier_freq - 100)
    nf_hi = carrier_freq + 100
    nf_mask = (freqs > nf_lo) & (freqs < nf_hi)
    if nf_mask.any():
        noise_floor = np.median(fft[nf_mask])
    else:
        noise_floor = 0

    return carrier_freq, carrier_mag, sb_freq, sb_mag, sb_ratio, noise_floor


def run_exp5():
    """Measure sideband amplitude ratio vs carrier frequency."""
    print("\n" + "=" * 70)
    print("实验 5：33.33Hz 侧带幅度 vs 载波频率")
    print("(SRC law predicts sideband∝f²; buffer law predicts different)")
    print("=" * 70)

    # Use the existing 44100Hz WAV at 8kHz + fs_measurement data points
    # The sideband_v3 data already has measurements at 500,1000,2000,4000,8000
    # But we need AMPLITUDES, not just spacing. Let's measure from WAVs.

    wav_dir = OUTPUT_DIR
    targets = []
    for fname in sorted(os.listdir(wav_dir)):
        if fname.startswith("sideband_v3_") and fname.endswith("_t1.wav"):
            hz_str = fname.replace("sideband_v3_", "").replace("hz_t1.wav", "")
            try:
                targets.append((int(hz_str), os.path.join(wav_dir, fname)))
            except:
                pass

    if not targets:
        print("No sideband WAV files found, using sr_test and am_jump WAVs instead.")
        # At least measure 8kHz
        for label, path in [("8kHz @44100", SIDEBAND_WAV),
                            ("8kHz @44100 (jump)", AM_JUMP_WAV)]:
            if os.path.exists(path):
                cf, cm, sf, sm, sr_val, nf = measure_sideband_amplitude(path)
                if sf > 0:
                    print(f"  {label}: carrier={cf:.1f}Hz mag={cm:.1f} "
                          f"sideband={sf:.1f}Hz mag={sm:.2f} ratio={sr_val:.6f} "
                          f"(noise={nf:.2f}, sideband/noise={sm/nf:.1f}x)")
                else:
                    print(f"  {label}: no ±33.33Hz sideband detected (carrier={cf:.1f}Hz)")
    else:
        print(f"Found {len(targets)} frequency points:")
        results = []
        for target_hz, wavpath in sorted(targets):
            cf, cm, sf, sm, sr_val, nf = measure_sideband_amplitude(wavpath)
            if sf > 0 and sm / max(nf, 1) > 5:
                results.append((cf, sm, sr_val, sm / nf))
                print(f"  {target_hz:>4} Hz: carrier={cf:.1f} sideband@33.3Hz? "
                      f"mag={sm:.2f} ratio={sr_val:.6f} sig={sm/nf:.1f}x")
            else:
                print(f"  {target_hz:>4} Hz: carrier={cf:.1f} sideband TOO WEAK (sig={sm/max(nf,1):.1f}x)")

        if len(results) > 1:
            print("\nFit sb_ratio vs f:")
            fs_list = np.array([r[0] for r in results])
            r_list = np.array([r[2] for r in results])
            # SRC law: sb_ratio ∝ f (linear interp amplitude error ~ f)
            # Or sb_power ∝ f²
            # Fit: log(ratio) = a + b*log(f)
            valid = (r_list > 0) & (fs_list > 0)
            if valid.sum() >= 2:
                popt_lin = np.polyfit(np.log(fs_list[valid]), np.log(r_list[valid]), 1)
                print(f"  log-log slope = {popt_lin[0]:.3f} (SRC predicts ~1.0 for amplitude ratio)")
                print(f"  intercept = {popt_lin[1]:.3f}")
                if abs(popt_lin[0] - 1.0) < 0.3:
                    print("  -> CONSISTENT with SRC amplitude law (ratio ∝ f¹)")
                elif abs(popt_lin[0] - 0.0) < 0.2:
                    print("  -> CONSTANT amplitude (consistent with buffer artifact)")
                else:
                    print(f"  -> slope={popt_lin[0]:.2f}, neither pure SRC nor pure buffer")

    # Also check: does 33.33Hz sideband exist at ALL in the signal spectrum?
    # Let's look at the sr_test_44100 around 8000-33.33, 8000+33.33
    print(f"\n--- Detailed sideband neighborhood @8kHz (sr_test_44100) ---")
    sr, data = wavfile.read(SIDEBAND_WAV)
    mono = data.astype(np.float64)
    if mono.ndim > 1:
        mono = mono.mean(axis=1)
    mono = mono / 32768.0
    n = len(mono)
    seg = mono[n // 4:3 * n // 4]
    N = len(seg)
    fft = np.abs(np.fft.rfft(seg * np.hanning(N)))
    freqs = np.fft.rfftfreq(N, 1 / sr)
    ci = np.argmax(fft[1:]) + 1
    carrier_hz = freqs[ci]

    # Zoom around carrier ± 70Hz
    for offset in [0]:
        target_right = carrier_hz + offset
        zone = (freqs > target_right + 29) & (freqs < target_right + 37)
        if zone.any():
            zi = np.argmax(fft[zone])
            print(f"  Right sideband @{freqs[zone][zi]:.2f} Hz: mag={fft[zone][zi]:.4f}")
        else:
            print(f"  Right sideband zone empty")

        target_left = carrier_hz - offset
        zone = (freqs > target_left - 37) & (freqs < target_left - 29)
        if zone.any():
            zi = np.argmax(fft[zone])
            print(f"  Left sideband @{freqs[zone][zi]:.2f} Hz: mag={fft[zone][zi]:.4f}")
        else:
            print(f"  Left sideband zone empty")
    print(f"  Carrier @{freqs[ci]:.2f} Hz: mag={fft[ci]:.1f}")


# ════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════

def main():
    print("AM Root-Cause Discrimination — Offline Analysis")
    print("=" * 70)

    run_exp2()
    run_exp4()
    run_exp5()

    print("\n" + "=" * 70)
    print("All offline experiments complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
