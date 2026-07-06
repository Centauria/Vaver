"""Examine HW attack shape for R1=99 (attack_instant) and R1=25 (attack_slow)."""
import os, sys, numpy as np
from scipy.io import wavfile

def examine(name, fname):
    path = os.path.join("results", "compare_samples", fname)
    if not os.path.exists(path):
        print(f"SKIP {name}: {fname} not found")
        return
    sr, data = wavfile.read(path)
    mono = data.astype(np.float64).mean(axis=1) / 32768.0
    peak = np.max(np.abs(mono))
    print(f"\n{'='*60}")
    print(f"{name}  peak={peak:.6f}  dur={len(mono)/sr:.3f}s")
    # First 100ms in 1ms windows
    for i in range(100):
        start = int(i * 0.001 * sr)
        end = int((i + 1) * 0.001 * sr)
        if end > len(mono):
            break
        chunk = mono[start:end]
        rms = np.sqrt(np.mean(chunk**2))
        print(f"  t={i:3d}ms  rms={rms:.6f}  norm={rms/peak:.4f}")

examine("R1=99 (attack_instant)", "R1=99_L1=99_R2=0_L2=99_R3=0_L3=99_R4=0_L4=99_hw.wav")
examine("R1=40 (decay1_show)", "R1=40_L1=99_R2=30_L2=50_R3=0_L3=50_R4=0_L4=50_hw.wav")
examine("R1=70 (fast_attack)", "R1=70_L1=99_R2=50_L2=50_R3=50_L3=25_R4=0_L4=25_hw.wav")
