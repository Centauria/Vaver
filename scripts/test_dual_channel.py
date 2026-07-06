import time, sys, os
sys.path.insert(0, 'src')
import numpy as np
from scipy.io import wavfile

from vaver.audio.capture import AudioCapture
from vaver.audio.device import find_fm1_audio
from vaver.midi.port import MidiPort

fm1_in, _ = find_fm1_audio()
audio_dev = fm1_in.index if fm1_in else None
dev_name = fm1_in.name if fm1_in else "default"
print(f"Audio device: {audio_dev}")
print(f"Device name: {dev_name}")

cap = AudioCapture(device_index=audio_dev, sample_rate=44100, channels=2, dtype="int16")
midi = MidiPort(channel=1)
midi.open_output(None)
print(f"MIDI output: {midi._output.name}")

_OP6 = 105
def sp(param, val):
    midi.send_dx7_param(_OP6 + param, val)
    time.sleep(0.35)

midi.send_pc(127)
time.sleep(2.0)

sp(0, 80)   # R1
sp(4, 99)   # L1
sp(1, 0)    # R2
sp(5, 99)   # L2
sp(2, 0)    # R3
sp(6, 99)   # L3
sp(3, 0)    # R4
sp(7, 0)    # L4
sp(16, 99)  # OL
sp(18, 8)   # FreqCoarse

cap.flush()
cap.start()
time.sleep(0.5)
cap.flush()
midi.send_note_on(84, 100)  # C6
time.sleep(5.0)
frames = cap.stop()
midi.send_note_off(84)
time.sleep(1.0)

midi.send_pc(0)
time.sleep(1.0)
midi.send_pc(127)
time.sleep(2.0)
midi.close()

print(f"Frames shape: {frames.shape}")
print(f"Frames dtype: {frames.dtype}")

os.makedirs("results/eg_calibration", exist_ok=True)
wavfile.write("results/eg_calibration/test_dual_ch.wav", 44100, frames)
print("Saved results/eg_calibration/test_dual_ch.wav")

# Quick analysis: check for amplitude jumps in steady state
mono = frames.astype(np.float64).mean(axis=1) / 32768.0
print(f"Mono shape: {mono.shape}")

# Compute envelope every 50 samples (about 1.1ms windows)
win = 50
env = np.array([np.max(np.abs(mono[i:i+win])) for i in range(0, len(mono)-win, win)])
env_t = np.arange(len(env)) * win / 44100.0

# Find jumps (>10% change)
jumps = []
for i in range(1, len(env)):
    ratio = env[i] / max(env[i-1], 1e-10)
    if abs(ratio - 1.0) > 0.10:
        jumps.append((i, env_t[i], ratio))

print(f"\nFound {len(jumps)} amplitude jumps (>10%):")
for idx, t, r in jumps[:20]:
    print(f"  sample {idx*win}, t={t:.4f}s, ratio={r:.4f}, env={env[idx]:.6f}")

# Also check raw zero-crossings to see actual frequency
zc = np.where(np.diff(np.sign(mono)))[0]
if len(zc) > 1:
    zc_diffs = np.diff(zc)
    print(f"\nZero-crossing intervals: mean={np.mean(zc_diffs):.2f}, std={np.std(zc_diffs):.2f}")
    print(f"Actual frequency: {44100 / np.mean(zc_diffs):.1f} Hz")
    print(f"Samples per cycle: {np.mean(zc_diffs):.1f}")
