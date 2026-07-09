"""Search signal spectrum for sidebands at key modulation frequencies.

Tests:
  - ±1.65 Hz sidebands (envelope modulation source?)
  - ±20.73 Hz sidebands (AM carrier as direct modulation?)
  - ±33.33 Hz sidebands (SRC artifact?)

f one of these is present in the SIGNAL spectrum (not just envelope),
it reveals the actual modulation mechanism.
"""
import numpy as np
from scipy.io import wavfile

SR = 44100
WAV = "results/eg_calibration/am_exp_d_time_stability.wav"


def main():
    fs, data = wavfile.read(WAV)
    mono = data.astype(np.float64)
    if mono.ndim > 1:
        mono = mono.mean(axis=1)
    mono = mono / 32768.0
    mono -= mono.mean()  # remove DC

    # Middle 26s
    t0, t1 = 2 * SR, 28 * SR
    seg = mono[t0:t1]
    N = len(seg)

    fft = np.abs(np.fft.rfft(seg * np.hanning(N)))
    freqs = np.fft.rfftfreq(N, 1.0 / SR)
    res = SR / N

    print(f"N={N}, bin={res:.4f} Hz")
    print(f"freqs[-1]={freqs[-1]:.1f} Hz")

    # Find carrier in 5-12 kHz
    mask = (freqs > 5000) & (freqs < 12000)
    ci = np.argmax(fft[mask])
    carrier = freqs[mask][ci]
    carrier_mag = fft[mask][ci]
    print(f"Carrier: {carrier:.3f} Hz, mag={carrier_mag:.1f}")

    # Search sidebands
    offsets = [
        (1.65, "modulation (1.65 Hz)"),
        (20.73, "AM carrier (20.73 Hz)"),
        (22.38, "AM USB (22.38 Hz)"),
        (33.33, "SRC sideband (33.33 Hz)"),
        (3.30, "2x modulation"),
        (0.82, "half modulation"),
    ]

    print(f"\n--- Signal spectrum sidebands (bin={res:.4f} Hz) ---")
    print(f"{'offset':>8s}  {'side':>2s}  {'freq':>12s}  {'mag':>10s}  {'SNR':>8s}  {'ratio':>8s}  Note")

    for offset, label in offsets:
        for side in [-1, 1]:
            target = carrier + side * offset
            if target <= 0 or target >= SR / 2:
                continue
            i0 = int(round(target / res))
            lo = max(10, i0 - 3)
            hi = min(len(fft) - 1, i0 + 4)
            pk_i = lo + np.argmax(fft[lo:hi])
            pk_f = freqs[pk_i]
            pk_m = fft[pk_i]

            # Noise floor: median in local region, excluding peak area
            nf_lo = max(10, i0 - 20)
            nf_hi = min(len(fft) - 1, i0 + 21)
            nf = np.concatenate([fft[nf_lo:i0 - 5], fft[i0 + 5:nf_hi]]) if i0 > 5 else fft[nf_lo:nf_hi]
            noise = np.median(nf) if len(nf) > 0 else 1e-10
            snr = pk_m / noise
            ratio = pk_m / carrier_mag * 100
            direction = "L" if side < 0 else "R"

            mark = ""
            if snr > 10:
                mark = "<<< STRONG"
            elif snr > 4:
                mark = "<DETECTED>"
            elif snr > 2:
                mark = "(marginal)"

            print(f"{offset:+8.2f}  {direction:>2s}  {pk_f:12.2f}  {pk_m:10.3f}  {snr:7.1f}x  {ratio:7.3f}%  {mark}")
            if abs(pk_f - target) > res * 2 + 0.01:
                print(f"         (expected {target:.2f} Hz, diff={pk_f - target:.2f} Hz)")

    # Also show carrier neighborhood (±40 Hz) for sideband overview
    print(f"\n--- Carrier neighborhood (±50 Hz) ---")
    zone = (freqs >= carrier - 50) & (freqs <= carrier + 50)
    zf = freqs[zone]
    zm = fft[zone]
    # Show top peaks
    from scipy.signal import find_peaks
    peaks, props = find_peaks(zm, distance=2, height=zm.max() * 1e-6)
    top = sorted(zip(peaks, props["peak_heights"]), key=lambda x: -x[1])[:10]
    print(f"Top peaks near carrier (±50 Hz):")
    for pi, ph in top:
        print(f"  {zf[pi]:10.3f} Hz (offset={zf[pi] - carrier:+.2f}) mag={ph:.2f}")


if __name__ == "__main__":
    main()
