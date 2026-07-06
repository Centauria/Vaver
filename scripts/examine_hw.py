"""Examine raw HW waveform for no_attack config."""
import os, sys, numpy as np
from scipy.io import wavfile

path = os.path.join("results", "compare_samples", "R1=0_L1=99_R2=0_L2=99_R3=0_L3=99_R4=0_L4=99_hw.wav")
sr, data = wavfile.read(path)
mono = data.astype(np.float64).mean(axis=1) / 32768.0

print(f"SR={sr}, samples={len(mono)}, duration={len(mono)/sr:.3f}s")
print(f"Peak: {np.max(np.abs(mono)):.6f}")

# Show first 500ms in 5ms windows
for i in range(100):
    start = int(i * 0.005 * sr)
    end = int((i + 1) * 0.005 * sr)
    if end > len(mono):
        break
    chunk = mono[start:end]
    rms = np.sqrt(np.mean(chunk**2))
    peak = np.max(np.abs(chunk))
    print(f"  t={i*5:4d}ms  rms={rms:.6f}  peak={peak:.6f}")
