"""Extract attack phase from Hilbert envelope data.

Peak detection uses local maxima density: find all local maxima in the
envelope, then find the densest magnitude interval (most common peak level).
This is robust against AM modulation oscillation.

Output: results/eg_calibration/attack_normalized.csv
"""
import csv
import os
import numpy as np
from scipy.signal import hilbert, argrelmax
from scipy.io import wavfile

SR = 44100
INPUT_DIR = "results/eg_calibration"
OUTPUT_CSV = os.path.join(INPUT_DIR, "attack_normalized.csv")


def find_peak_by_density(env, onset):
    """Find steady-state peak via local maxima density.

    1. Find all local maxima in envelope after onset
    2. Histogram their magnitudes
    3. Find densest interval (most common peak level)
    4. Return mean of maxima in that interval
    """
    segment = env[onset:]
    peak_indices = argrelmax(segment, order=10)[0]
    if len(peak_indices) < 10:
        return float(np.percentile(segment, 95))

    peak_vals = segment[peak_indices]

    # Histogram with fine bins
    hist, bin_edges = np.histogram(peak_vals, bins=200)
    bin_width = bin_edges[1] - bin_edges[0]

    # Find densest bin
    best_bin = np.argmax(hist)

    # Take a window around the densest bin
    window = 5
    lo = max(0, best_bin - window)
    hi = min(len(hist), best_bin + window + 1)
    lo_val = bin_edges[lo]
    hi_val = bin_edges[hi]
    mask = (peak_vals >= lo_val) & (peak_vals < hi_val)

    if np.sum(mask) < 3:
        return float(np.mean(peak_vals))

    return float(np.mean(peak_vals[mask]))


rows = []
for r1 in [0, 10, 20, 25, 30, 40, 50, 60, 70, 80, 90, 99]:
    wav_path = os.path.join(INPUT_DIR, f"attack_r1_{r1:02d}_hw.wav")
    if not os.path.exists(wav_path):
        print(f"SKIP R1={r1}: no WAV")
        continue

    sr, data = wavfile.read(wav_path)
    mono = data.astype(np.float64) / 32768.0
    if mono.ndim > 1:
        mono = mono.mean(axis=1)

    env = np.abs(hilbert(mono))

    # Find onset: first non-zero sample in raw audio
    nonzero = np.where(np.abs(mono) > 1e-10)[0]
    if len(nonzero) == 0:
        print(f"SKIP R1={r1}: no signal")
        continue
    onset = int(nonzero[0])

    # Find peak via density method (robust against AM modulation)
    peak = find_peak_by_density(env, onset)

    # Find where envelope first reaches 99.9% of peak (attack complete)
    # Using 0.999 to ensure full attack is captured while avoiding AM overshoot
    attack_threshold = peak * 0.999
    above = np.where(env[onset:] > attack_threshold)[0]
    peak_idx = onset + int(above[0]) if len(above) > 0 else len(env) - 1

    # Extract attack segment [onset, peak_idx]
    attack_env = env[onset:peak_idx + 1]
    attack_len = len(attack_env)

    if attack_len < 2:
        print(f"SKIP R1={r1}: attack too short ({attack_len} samples)")
        continue

    # Normalize
    attack_norm = attack_env / peak
    t_norm = np.linspace(0.0, 1.0, attack_len)
    t_ms = np.arange(attack_len) / sr * 1000.0

    print(f"R1={r1:3d}: onset={onset/sr*1000:.1f}ms, "
          f"peak={peak_idx/sr*1000:.1f}ms, "
          f"dur={attack_len/sr*1000:.1f}ms, "
          f"peak_amp={peak:.6f}")

    # Save per-R1 full-resolution CSV
    per_r1_csv = os.path.join(INPUT_DIR, f"attack_r1_{r1:02d}_normalized.csv")
    with open(per_r1_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["t_norm", "t_ms", "amplitude_norm", "amplitude"])
        w.writeheader()
        for i in range(attack_len):
            w.writerow({
                "t_norm": f"{t_norm[i]:.8f}",
                "t_ms": f"{t_ms[i]:.4f}",
                "amplitude_norm": f"{attack_norm[i]:.8f}",
                "amplitude": f"{attack_env[i]:.10f}",
            })

    # Downsample for combined CSV
    # Fast attacks (<10ms) keep full resolution, slow attacks downsample to 1ms
    attack_duration_ms = attack_len / sr * 1000
    if attack_duration_ms < 10:
        step = 1  # Full resolution for fast attacks
    else:
        step = max(1, int(sr / 1000))  # 1ms downsampling for slow attacks
    for i in range(0, attack_len, step):
        rows.append({
            "r1": r1,
            "t_norm": f"{t_norm[i]:.8f}",
            "t_ms": f"{t_ms[i]:.4f}",
            "amplitude_norm": f"{attack_norm[i]:.8f}",
        })

with open(OUTPUT_CSV, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["r1", "t_norm", "t_ms", "amplitude_norm"])
    w.writeheader()
    w.writerows(rows)
print(f"\nSaved {len(rows)} rows to {OUTPUT_CSV}")
