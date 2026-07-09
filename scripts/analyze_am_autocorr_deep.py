"""Deep autocorrelation + beat-model analysis of 30s AM recording.

Tests:
  1. Full autocorrelation curve (0-8000 lags) — search for PERIODIC structure
  2. Sliding-window autocorrelation — check temporal stability  
  3. Beat model: verify 20.75 + 22.40 Hz create the observed 1.65 Hz beating
  4. Epoch-averaging with beat-aware alignment

Usage:
    uv run python scripts/analyze_am_autocorr_deep.py
"""
import numpy as np
import os, sys
from scipy.io import wavfile
from scipy.signal import hilbert

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

SR = 44100
DATA_DIR = "results/eg_calibration"
WAV_PATH = os.path.join(DATA_DIR, "am_exp_d_time_stability.wav")


def autocorr_fast(x, maxlag):
    """Fast autocorrelation via FFT (circular, but OK for large signal)."""
    n = len(x)
    xc = x - x.mean()
    # FFT-based autocorr
    fx = np.fft.rfft(xc, n=2 * n)
    ac = np.fft.irfft(fx * np.conj(fx))[:maxlag + 1]
    ac /= ac[0]  # normalize
    return ac[1:]  # skip lag 0


def main():
    print("=" * 70)
    print("Deep Autocorrelation Analysis — 30s 8kHz recording")
    print("=" * 70)

    fs, data = wavfile.read(WAV_PATH)
    mono = data.astype(np.float64)
    if mono.ndim > 1:
        mono = mono.mean(axis=1)
    mono = mono / 32768.0

    # Use middle 26s
    t0, t1 = 2 * fs, 28 * fs
    seg = mono[t0:t1]
    n = len(seg)
    print(f"Segment: {n} samples ({n / fs:.1f}s)")

    # Compute |first_diff| (normalized by local envelope)
    diff = np.abs(np.diff(seg))
    env = np.abs(hilbert(seg))
    norm_diff = diff / (env[:-1] + env[1:] + 1e-10)

    # ================================================================
    # 1. Full autocorrelation curve (0-8000 lags)
    # ================================================================
    print("\n--- 1. Full autocorrelation (0-8000 lags) ---")
    maxlag = 8000
    # Use downsampled norm_diff for speed (factor 4)
    nd_ds = norm_diff[::4]
    ac = autocorr_fast(nd_ds, maxlag // 4)
    lags_real = np.arange(1, maxlag // 4 + 1) * 4  # convert back

    # Find ALL peaks in ac (local maxima)
    from scipy.signal import find_peaks
    peaks, props = find_peaks(ac, distance=5, prominence=0.005)

    print(f"  Found {len(peaks)} local maxima in autocorrelation")
    print(f"  Top 15 peaks (by prominence):")
    # Sort by prominence
    top_idx = np.argsort(props['prominences'])[::-1][:15]
    candidate_lags = {1323, 2125, 1969, 2048, 1600, 2560}
    for i, pi in enumerate(top_idx):
        lag = lags_real[peaks[pi]]
        val = ac[peaks[pi]]
        prom = props['prominences'][pi]
        # Check if near candidate
        near = ""
        for cl in candidate_lags:
            if abs(lag - cl) <= 3:
                near = f"##### CANDIDATE lag={cl} #####"
                break
        print(f"  {i + 1:2d}. lag={lag:5d}  ac={val:.6f}  prominence={prom:.6f}  {near}")

    # ================================================================
    # 2. High-res envelope spectrum + beat model
    # ================================================================
    print("\n--- 2. Envelope spectrum + beat model ---")
    ed = env - env.mean()
    N_fft = len(ed)
    ef = np.abs(np.fft.rfft(ed * np.hanning(N_fft)))
    efr = np.fft.rfftfreq(N_fft, 1 / fs)
    ef[0] = 0

    # Precise peak locations in 18-25 Hz
    band = (efr > 17) & (efr < 26)
    band_idx = np.where(band)[0]
    from scipy.signal import find_peaks as fp
    eps, _ = fp(ef[band_idx[0]:band_idx[-1] + 1], distance=3, height=np.max(ef[band]) * 0.15)
    ep_freqs = efr[band_idx[0] + eps]
    ep_mags = ef[band_idx[0] + eps]
    print(f"  Peaks in 17-26 Hz band:")
    for f, m in sorted(zip(ep_freqs, ep_mags), key=lambda x: -x[1])[:12]:
        print(f"    {f:7.4f} Hz  mag={m:.2f}")

    # Beat model: if we have two tones at f1=20.75 and f2=22.40,
    # AM of the AM creates sidebands at |f1-f2|/2... no.
    # Actually, two independent AM sources at f1 and f2 beat:
    # cos(2πf1 t) + cos(2πf2 t) = 2 cos(2π(f1+f2)/2 t) cos(2π(f1-f2)/2 t)
    # This produces a BEAT at (f2-f1)/2 = (22.40-20.75)/2 = 0.825 Hz
    # And the CARRIER is at (f1+f2)/2 = 21.575 Hz
    # The envelope of this beat pattern shows amplitude variation at
    # |f2-f1| = 1.65 Hz, not 0.825 Hz — actually the envelope of
    # cos(ω_ct)·cos(ω_bt) varies at ω_b (= 1.65 Hz when both cos are in phase)
    # Wait let me recompute:
    # cos(ω₁t) + cos(ω₂t) = 2 cos((ω₁+ω₂)t/2) cos((ω₁-ω₂)t/2)
    # = 2 cos(21.575·2π t) cos(0.825·2π t)
    # The envelope of this (absolute value) has period π/(|ω₁-ω₂|/2) = 2π/|ω₁-ω₂|
    # = 1/|f₁-f₂| = 1/1.65 s = 0.606 s → frequency = 1.65 Hz
    # So the beat creates modulation at 1.65 Hz.
    # And the observed sidebands at 20.75 ± 1.65 = 19.10 and 22.40 Hz
    # match this model perfectly: two carriers at ~21.6 Hz, modulated at 1.65 Hz.

    # Let's check: if the two tones are at f1 and f2 with f2-f1=1.65,
    # and the observed peaks are at 19.08, 20.73, 22.38:
    # Center = (20.73+22.38)/2 = 21.56, diff = 1.65 ✓
    # Sideband check: 20.73 - 1.65 = 19.08 ✓ (matches 19.0769!)
    # So the model: two tones at 20.73 and 22.38 Hz, with the 20.73 
    # tone AM-modulated at 1.65 Hz, creating sidebands at 20.73±1.65

    # But wait — the observed sideband at 19.08 is BELOW 20.73, 
    # making it (20.73 - 1.65). If 20.73 is the "main" tone and 22.38
    # is the "upper sideband" from the 1.65 Hz modulation, then:
    # carrier = 21.56 Hz? or carrier = 20.73 Hz with lower sideband?
    # Actually: AM modulation of a 20.73 Hz carrier at 1.65 Hz gives
    # sidebands at 20.73-1.65=19.08 and 20.73+1.65=22.38.
    # The carrier is 20.73, not 21.56. And the modulation freq = 1.65.
    # This is a PERFECT AM triplet: carrier=20.73, USB=22.38, LSB=19.08!

    print(f"\n  AM beat model check:")
    if len(ep_freqs) >= 3:
        # Find the AM triplet
        top3 = sorted(zip(ep_freqs, ep_mags), key=lambda x: -x[1])[:3]
        freqs_top = sorted([f for f, m in top3])
        if len(freqs_top) >= 3:
            diff1 = freqs_top[1] - freqs_top[0]
            diff2 = freqs_top[2] - freqs_top[1]
            print(f"  Top 3 peaks: {freqs_top[0]:.4f}  {freqs_top[1]:.4f}  {freqs_top[2]:.4f}")
            print(f"  Spacing: {diff1:.4f} Hz  {diff2:.4f} Hz")
            if abs(diff1 - diff2) < 0.1:
                print(f"  -> EQUAL spacing ({diff1:.4f} Hz) = CLASSIC AM TRIPLET")
                print(f"  -> Modulation freq = {diff1:.4f} Hz (period = {1 / diff1:.3f} s)")
                carrier = freqs_top[1]
                mod_freq = diff1
                # Check: carrier × period_samples?
                carrier_period_samp = fs / carrier
                mod_period_samp = fs / mod_freq
                print(f"  -> Carrier period = {carrier_period_samp:.0f} samples at 44100")
                print(f"  -> Modulation period = {mod_period_samp:.0f} samples")
                print(f"  -> {mod_period_samp:.0f}/{carrier_period_samp:.0f} = {mod_period_samp / carrier_period_samp:.3f}")

                # What physical rates map to these?
                # carrier = 20.7308 Hz -> period = 2127 samples
                # mod = 1.65 Hz -> period = 26727 samples = 0.606 s
                # If each 2127-sample block has a slightly different processing
                # due to a 26727-sample (0.606s) periodic pattern... that could
                # be two buffers beating: 2125 and 1970.
                # Beat period = 1/|1/2125 - 1/1970| × 44100... no.
                # Beat: two block sizes 2125 and N. 
                # The pattern repeats every LCM(2125, N) samples.
                # Two block sizes 2125 and X: beat period in samples = |2125*X / gcd(2125,X)|
                # If the resulting period is 26727 samples:
                # LCM(2125, X) = 26727
                # X = 26727 / gcd(2125, 26727) * ... hmm
                # 26727 = 3 × 59 × 151
                # 2125 = 5³ × 17
                # gcd(2125, 26727) = ? 2125 mod 59 = 2125-59*36=1, mod 151=2125-151*14=11, mod 3=1
                # gcd = 1. So LCM(2125, X) = 2125 * X = 26727. X = 12.58 — not integer.
                # So 26727 is NOT the LCM of 2125 and another small integer.

                # Let me reconsider. The envelope spectrum shows 20.73 and 22.38 as the
                # two strongest. These are NOT the carrier and sideband of a single AM.
                # They're two INDEPENDENT components spaced 1.65 Hz apart.
                # The envelope of two sines at f1 and f2 = |cos(2π f1 t) + cos(2π f2 t)|
                # In the SQUARED envelope (power), cross term = 2 cos(2π f1 t) cos(2π f2 t)
                # = cos(2π(f1+f2)t) + cos(2π|f1-f2|t)
                # So the envelope SPECTRUM has components at |f1-f2| = 1.65 Hz.
                # NOT at f1±f2 (which is 43.1 Hz).
                # So the 1.65 Hz component is the BEAT between the two tones.
                # And the 19.08 Hz is... where does 19.08 come from?
                
                # Actually: cos(f1) + cos(f2) = 2 cos((f1+f2)/2) cos((f1-f2)/2)
                # = 2 cos(21.575) cos(0.825)
                # The Hilbert envelope of this is |cos(21.575t) cos(0.825t)| × 2
                # The spectrum of |cos(21.575t) cos(0.825t)| is complex.
                # For rectified sinusoid, spectrum has components at 2×frequency.
                # For |cos(α)cos(β)|, the rectified product creates harmonics.
                
                # Simpler: two additive sine waves create a waveform with
                # amplitude modulated at |f1-f2| = 1.65 Hz (the beat).
                # The envelope spectrum shows the beat frequency AND harmonics.
                # f1=20.73, f2=22.38, beat=1.65.
                # 20.73 = 12.56 × 1.65... no.
                # 20.73/1.65 = 12.56. Not integer. So 20.73 is not a harmonic of 1.65.
                # But 22.38/1.65 = 13.56. Not integer either.
                
                # Hmm. Let me reconsider. Maybe there are THREE tones:
                # 19.08, 20.73, 22.38. With 19.08 and 22.38 being 1.65 Hz apart from 20.73.
                # This is a CLASSIC AM triplet: carrier f_c = somewhere between,
                # modulated at f_m = 1.65 Hz.
                # If carrier = (22.38+19.08)/2 = 20.73, that works!
                # So: one tone at 20.73 Hz (carrier), AM modulation at 1.65 Hz
                # creates sidebands at 20.73±1.65 = 19.08 and 22.38.
                # This is a PURE amplitude modulation of a 20.73 Hz carrier!
                
                # But what causes a 1.65 Hz AM modulation?
                # 1.65 Hz period = 0.606 s = 26728 samples at 44100.
                # 26728 / 2125 ≈ 12.58 blocks (blocks of 2125 samples)
                # Not an integer relationship.

                # Alternative: two independent oscillators at 20.73 and 22.38 Hz.
                # Their beat produces the 1.65 Hz modulation in the envelope.
                # The envelope would then have peaks at both 20.73 and 22.38
                # (from the original tones) AND at 1.65 Hz (the beat).
                # But 19.08 Hz = 2×20.73 - 22.38... hmm.
                # Actually, for two tones x = A cos(w1 t) + B cos(w2 t):
                # x^2 has terms: A²cos² + B²cos² + 2AB cos(w1)cos(w2)
                # cos²(w1 t) = (1+cos(2w1 t))/2 → component at 2w1 = 41.46 Hz
                # 2 cos(w1 t)cos(w2 t) = cos((w1+w2)t) + cos(|w1-w2|t)
                # → component at 43.11 Hz and 1.65 Hz
                # So in the SQUARED signal (proportional to power), we'd see 1.65, 41.46, 43.11 Hz
                # Not 19.08. So the simple two-tone hypothesis doesn't produce 19.08.
                
                # What produces 19.08, 20.73, 22.38 as an AM triplet?
                # A SINGLE carrier at f modulated by a tone at Δf:
                # (1+m·cos(2πΔf t))·cos(2π f t)
                # = cos(2π f t) + m/2·cos(2π(f+Δf)t) + m/2·cos(2π(f-Δf)t)
                # So carrier=f=20.73, sidebands=20.73+1.65=22.38, 20.73-1.65=19.08.
                # ✓ This fits perfectly. f=20.73, Δf=1.65 Hz.
                
                # So the envelope has a 20.73 Hz carrier AM-modulated at 1.65 Hz.
                # What physical process gives 20.73 Hz AM modulated at 1.65 Hz?
                # 20.73 Hz = 2127 samples at 44100. 1.65 Hz = 26727 samples.
                # If the block processing has a 2127-sample periodicity,
                # AND there's a slower 26727-sample periodic variation in the
                # "glitch amplitude" (maybe from a USB frame alignment drift),
                # that would create AM of the AM.
                
                # Actually, a simpler explanation: there are TWO distinct buffer
                # processes at slightly different rates:
                # Process 1: ~2125 sample period → 20.75 Hz
                # Process 2: ~1970 sample period → 22.40 Hz
                # The envelope of their sum creates the AM triplet.
                # Wait, the AM triplet is carrier + sidebands, which comes from
                # a SINGLE AM process. Let me reconsider:
                
                # Two additive processes at f1=20.75 and f2=22.40:
                # In the envelope (Hilbert), the two tones produce:
                # Main peaks: f1=20.75, f2=22.40
                # Cross-product peak: |f2-f1|=1.65
                # And possibly higher-order products.
                
                # But the observed peaks include 19.08 = 20.73 - 1.65.
                # This 19.08 is NOT a simple cross-product of two tones.
                # It requires a MULTIPLICATIVE interaction (AM), not additive.
                
                # What if the 20.73 Hz process is actually a buffer at 2127 samples,
                # AND its amplitude is itself modulated at 1.65 Hz due to 
                # interaction with the USB frame alignment?
                
                # USB audio at 44100 Hz full-speed: 1ms frames = 44.1 samples.
                # Actual pattern: 44,44,44,45,44,44,44,45... (9×44 + 1×45 = 441 per 10ms)
                # Every 10th frame: 45 samples instead of 44.
                # Pattern period = 10 ms = 100 Hz.
                # How does this interact with a 2125-sample buffer?
                # 2125 / 44.1 = 48.19 ms = 48.19 USB frames.
                # Over 48.19 frames, you get ~2125 samples.
                # The fractional frame causes the exact offset to drift.
                # The drift completes one cycle every... 
                # 2125 = 48 × 44.1 + 0.19 × 44.1
                # 0.19 × 44.1 = 8.4 samples / frame.
                # To drift 44.1 samples (one full USB frame), need 44.1/8.4 = 5.25 blocks.
                # 5.25 × 2125 = 11156 samples / 44100 = 0.253 s = 3.95 Hz.
                # Hmm, not 1.65 Hz.

    # ================================================================
    # 3. Sliding-window stability test
    # ================================================================
    print(f"\n--- 3. Sliding-window stability ---")
    win_sec = 5.0
    win_samp = int(win_sec * fs)
    step_samp = win_samp // 2
    n_windows = (n - win_samp) // step_samp + 1

    peak_freqs_over_time = []
    for i in range(n_windows):
        start = i * step_samp
        w = norm_diff[start:start + win_samp]
        # FFT of |first_diff| for this window
        wf = np.abs(np.fft.rfft(w * np.hanning(len(w))))
        wfr = np.fft.rfftfreq(len(w), 1 / fs)
        wf[0] = 0
        wf[wfr < 15] = 0; wf[wfr > 25] = 0
        pk_idx = np.argmax(wf)
        peak_freqs_over_time.append((start / fs + win_sec / 2, wfr[pk_idx], wf[pk_idx]))

    print(f"  {n_windows} windows of {win_sec}s, measuring peak in 15-25 Hz:")
    pks = np.array([p[1] for p in peak_freqs_over_time])
    print(f"  mean peak freq = {np.mean(pks):.4f} Hz, std = {np.std(pks):.4f} Hz")
    print(f"  min={np.min(pks):.4f}, max={np.max(pks):.4f}")

    # Check if peak alternates between 20.73 and 22.38
    below_21 = np.sum(pks < 21.5)
    above_21 = np.sum(pks >= 21.5)
    print(f"  Below 21.5 Hz: {below_21}/{n_windows} windows")
    print(f"  Above 21.5 Hz: {above_21}/{n_windows} windows")

    # ================================================================
    # 4. Correlation between 20.75 and 22.40 band energy
    # ================================================================
    print(f"\n--- 4. Correlation between 20.75 and 22.40 Hz bands ---")
    # Are these two peaks anti-correlated or independent?
    energies_f1 = []
    energies_f2 = []
    for i in range(n_windows):
        start = i * step_samp
        w = norm_diff[start:start + win_samp]
        wf = np.abs(np.fft.rfft(w * np.hanning(len(w))))
        wfr = np.fft.rfftfreq(len(w), 1 / fs)
        # Energy in band around 20.75
        b1 = (wfr > 20.2) & (wfr < 21.3)
        # Energy in band around 22.40
        b2 = (wfr > 21.8) & (wfr < 23.0)
        energies_f1.append(np.sum(wf[b1] ** 2))
        energies_f2.append(np.sum(wf[b2] ** 2))

    e1 = np.array(energies_f1)
    e2 = np.array(energies_f2)
    corr = np.corrcoef(e1, e2)[0, 1]
    print(f"  Correlation coefficient = {corr:.4f}")
    if abs(corr) < 0.3:
        print(f"  -> INDEPENDENT (two separate processes)")
    elif corr > 0.5:
        print(f"  -> POSITIVELY correlated (common driver or coupled)")
    elif corr < -0.3:
        print(f"  -> NEGATIVELY correlated (energy trading, beating)")

    # ================================================================
    # 5. Compute envelope spectrum of squared envelope
    # ================================================================
    print(f"\n--- 5. Envelope-of-envelope spectrum ---")
    # If the 20.73 Hz envelope is AM-modulated at 1.65 Hz, the
    # envelope-squared would have a clean 1.65 Hz peak
    env_sq = env ** 2
    ed_sq = env_sq - env_sq.mean()
    efs = np.abs(np.fft.rfft(ed_sq * np.hanning(len(ed_sq))))
    efr_sq = np.fft.rfftfreq(len(ed_sq), 1 / fs)
    efs[0] = 0

    # Peaks in 0-5 Hz (the modulation band)
    lo_f = (efr_sq > 0.5) & (efr_sq < 5)
    lo_idx = np.where(lo_f)[0]
    if len(lo_idx) > 0:
        from scipy.signal import find_peaks as fp2
        lp, _ = fp2(efs[lo_idx[0]:lo_idx[-1] + 1], distance=3, height=np.max(efs[lo_f]) * 0.1)
        lp_f = efr_sq[lo_idx[0] + lp]
        lp_m = efs[lo_idx[0] + lp]
        print(f"  Peaks in 0.5-5 Hz (modulation band):")
        for f, m in sorted(zip(lp_f, lp_m), key=lambda x: -x[1])[:8]:
            print(f"    {f:7.4f} Hz  mag={m:.2f}")

    # Check specifically at 1.65 Hz
    for target in [0.82, 1.65, 3.30, 0.41]:
        ti = int(round(target / (fs / len(ed_sq))))
        lo = max(0, ti - 2); hi = ti + 4
        local_max = lo + np.argmax(efs[lo:hi])
        print(f"  @{target:.2f} Hz: mag={efs[local_max]:.2f} (bin {efr_sq[local_max]:.4f} Hz)")

    # ================================================================
    # 6. Spectrogram: time-frequency analysis of envelope
    # ================================================================
    print(f"\n--- 6. Spectrogram: time vs frequency ---")
    # Use shorter windows (2s) to see temporal structure
    spec_win = 2.0
    spec_step = 0.5
    sw = int(spec_win * fs)
    ss = int(spec_step * fs)
    n_spec = (n - sw) // ss + 1
    n_freq_bins = sw // 2 + 1
    spec = np.zeros((n_spec, n_freq_bins))
    for i in range(n_spec):
        start = i * ss
        w = env[start:start + sw]
        wd = w - w.mean()
        spec[i, :] = np.abs(np.fft.rfft(wd * np.hanning(len(wd)), n=sw))

    spec_freqs = np.fft.rfftfreq(sw, 1 / fs)

    # Find the dominant frequency in each time slice (in 15-30 Hz band)
    band_spec = (spec_freqs > 15) & (spec_freqs < 30)
    spec_band = spec[:, band_spec]
    band_freqs = spec_freqs[band_spec]

    dom_freqs = []
    for i in range(n_spec):
        si = np.argmax(spec_band[i])
        dom_freqs.append(band_freqs[si])
    
    dom_freqs = np.array(dom_freqs)
    # Check transitions between 20.73 and 22.38
    in_lower = dom_freqs < 21.5
    transitions = np.diff(in_lower.astype(int))
    n_trans = np.sum(np.abs(transitions))
    print(f"  {n_spec} time slices of {spec_win}s, step {spec_step}s")
    print(f"  Dominant frequency transitions: {n_trans}")
    if n_trans > 0:
        # Average dwell time in each state
        dwell_lower = []
        dwell_upper = []
        current_state = in_lower[0]
        current_len = 0
        for s in in_lower:
            if s == current_state:
                current_len += 1
            else:
                if current_state:
                    dwell_lower.append(current_len * spec_step)
                else:
                    dwell_upper.append(current_len * spec_step)
                current_state = s
                current_len = 1
        if current_state:
            dwell_lower.append(current_len * spec_step)
        else:
            dwell_upper.append(current_len * spec_step)
        if dwell_lower:
            print(f"  Mean dwell @~20.7Hz: {np.mean(dwell_lower):.2f}s (n={len(dwell_lower)})")
        if dwell_upper:
            print(f"  Mean dwell @~22.4Hz: {np.mean(dwell_upper):.2f}s (n={len(dwell_upper)})")

    print("\n" + "=" * 70)
    print("Deep analysis complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
