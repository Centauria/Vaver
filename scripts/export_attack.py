"""Export HW attack envelope data to CSV for fitting.

For each R1 value with available HW recording:
1. Find onset (signal emergence from noise)
2. Extract RMS envelope (1ms resolution)
3. Normalize by sustain peak
4. Save to CSV: r1, time_ms, envelope (0-1 normalized)

Output: results/eg_calibration/attack_envelope_hw.csv
"""
import os, sys, csv, numpy as np
from scipy.io import wavfile

SR = 44100
COMPARE_DIR = "results/compare_samples"
OUTPUT = "results/eg_calibration/attack_envelope_hw.csv"

def rms_env(mono, win_ms=1.0):
    win = max(1, int(win_ms / 1000 * SR))
    if win % 2 == 0: win += 1
    padded = np.pad(np.abs(mono), win // 2, mode="reflect")
    return np.sqrt(np.convolve(padded**2, np.ones(win)/win, mode="valid"))

def find_onset(env):
    peak = float(np.max(env))
    threshold = peak * 0.001
    above = np.where(env > threshold)[0]
    return int(above[0]) if len(above) > 0 else 0

# R1 values with available HW recordings
# Use configs where R2=0, L2=99 (hold at peak, no decay) for clean attack measurement
r1_files = {
    99: "R1=99_L1=99_R2=0_L2=99_R3=0_L3=99_R4=0_L4=99_hw.wav",
    70: "R1=70_L1=99_R2=50_L2=50_R3=50_L3=25_R4=0_L4=25_hw.wav",
    40: "R1=40_L1=99_R2=0_L2=99_R3=0_L3=99_R4=35_L4=0_hw.wav",
    30: "R1=30_L1=99_R2=40_L2=70_R3=30_L3=50_R4=40_L4=0_hw.wav",
    25: "R1=25_L1=99_R2=0_L2=99_R3=0_L3=99_R4=0_L4=99_hw.wav",
    0:  "R1=0_L1=99_R2=0_L2=99_R3=0_L3=99_R4=0_L4=99_hw.wav",
}

rows = []
for r1, fname in sorted(r1_files.items()):
    path = os.path.join(COMPARE_DIR, fname)
    if not os.path.exists(path):
        print(f"SKIP R1={r1}: {fname} not found")
        continue

    _, raw = wavfile.read(path)
    mono = raw.astype(np.float64).mean(axis=1) / 32768.0
    env = rms_env(mono, 1.0)
    onset = find_onset(env)

    # Find settle level: use max envelope in 0.5-2s window (well past any attack)
    settle_start = onset + int(0.5 * SR)
    settle_end = min(len(env), onset + int(2.0 * SR))
    if settle_end > settle_start + int(0.1 * SR):
        settle = float(np.percentile(env[settle_start:settle_end], 90))
    else:
        # Fallback: use peak in first 3s
        settle = float(np.max(env[onset:min(len(env), onset + int(3 * SR))]))

    # For R1>0, ensure onset is actually past noise
    if r1 > 0 and onset == 0:
        threshold = 0.0001
        above = np.where(env > threshold)[0]
        onset = int(above[0]) if len(above) > 0 else 0

    # Find peak in first 1s after onset (for normalization)
    peak_end = min(len(env), onset + int(1.0 * SR))
    peak_val = float(np.max(env[onset:peak_end])) if peak_end > onset else 1e-8

    if peak_val < 1e-8:
        print(f"SKIP R1={r1}: peak too low")
        continue

    # Use peak for normalization (not settle)
    norm = peak_val

    # Extract attack phase: from onset to settle+500ms
    extract_ms = 2000
    extract_samples = min(int(extract_ms / 1000 * SR), len(env) - onset)

    print(f"R1={r1}: onset={onset}({onset/SR*1000:.0f}ms) peak={peak_val:.6f}")

    for i in range(extract_samples):
        t_ms = i / SR * 1000.0
        val = env[onset + i] / norm
        rows.append({
            "r1": r1,
            "time_ms": f"{t_ms:.2f}",
            "envelope": f"{val:.6f}",
        })

os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
with open(OUTPUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["r1", "time_ms", "envelope"])
    w.writeheader()
    w.writerows(rows)

print(f"\nSaved {len(rows)} rows to {OUTPUT}")
print(f"R1 values: {sorted(set(r['r1'] for r in rows))}")
