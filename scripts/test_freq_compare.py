import time, sys, os
sys.path.insert(0, 'src')
import numpy as np
from scipy.io import wavfile

from vaver.audio.capture import AudioCapture
from vaver.audio.device import find_fm1_audio
from vaver.midi.port import MidiPort

fm1_in, _ = find_fm1_audio()
audio_dev = fm1_in.index if fm1_in else None
print(f"Audio device: {audio_dev}, name: {fm1_in.name if fm1_in else 'default'}")

cap = AudioCapture(device_index=audio_dev, sample_rate=44100, channels=2, dtype="int16")
midi = MidiPort(channel=1)
midi.open_output(None)

_OP6 = 105
def sp(param, val):
    midi.send_dx7_param(_OP6 + param, val)
    time.sleep(0.35)

# Record LOW freq: FreqCoarse=8, C4 = 2092Hz
print("=== Recording LOW freq: FreqCoarse=8, C4 (2092Hz) ===")
midi.send_pc(127)
time.sleep(2.0)
sp(0, 80); sp(4, 99); sp(1, 0); sp(5, 99); sp(2, 0); sp(6, 99)
sp(3, 0); sp(7, 0); sp(16, 99); sp(18, 8)  # FreqCoarse=8

cap.flush(); cap.start(); time.sleep(0.5); cap.flush()
midi.send_note_on(60, 100)  # C4
time.sleep(5.0)
frames_low = cap.stop()
midi.send_note_off(60)
time.sleep(1.0)
print(f"  Frames: {frames_low.shape}")

# Record HIGH freq: FreqCoarse=8, C6 = 8370Hz
print("=== Recording HIGH freq: FreqCoarse=8, C6 (8370Hz) ===")
midi.send_pc(0); time.sleep(1.0); midi.send_pc(127); time.sleep(2.0)
sp(0, 80); sp(4, 99); sp(1, 0); sp(5, 99); sp(2, 0); sp(6, 99)
sp(3, 0); sp(7, 0); sp(16, 99); sp(18, 8)

cap.flush(); cap.start(); time.sleep(0.5); cap.flush()
midi.send_note_on(84, 100)  # C6
time.sleep(5.0)
frames_high = cap.stop()
midi.send_note_off(84)
time.sleep(1.0)

midi.send_pc(0); time.sleep(1.0); midi.send_pc(127); time.sleep(2.0)
midi.close()

os.makedirs("results/eg_calibration", exist_ok=True)
wavfile.write("results/eg_calibration/test_low_freq.wav", 44100, frames_low)
wavfile.write("results/eg_calibration/test_high_freq.wav", 44100, frames_high)
print(f"Saved test_low_freq.wav ({frames_low.shape})")
print(f"Saved test_high_freq.wav ({frames_high.shape})")

# Analyze both
from scipy.signal import hilbert

for label, frames in [("LOW(2kHz)", frames_low), ("HIGH(8.4kHz)", frames_high)]:
    mono = frames.astype(np.float64).mean(axis=1) / 32768.0
    seg = mono[int(44100*1.0):int(44100*4.0)]
    env = np.abs(hilbert(seg))

    # FFT to find carrier
    fft_seg = np.fft.rfft(seg)
    freqs = np.fft.rfftfreq(len(seg), 1/44100)
    peak_idx = np.argmax(np.abs(fft_seg[1:])) + 1
    carrier = freqs[peak_idx]

    # Per-cycle amplitude
    cycle_len = 44100 / carrier
    n_cycles = int(len(seg) / cycle_len)
    cycle_amps = np.array([np.max(env[int(i*cycle_len):int((i+1)*cycle_len)]) for i in range(n_cycles)])

    # Per 660-sample block
    win = 660
    n_blocks = len(seg) // win
    block_amps = np.array([np.max(np.abs(seg[i*win:(i+1)*win])) for i in range(n_blocks)])

    print(f"\n{label}:")
    print(f"  Carrier: {carrier:.1f} Hz")
    print(f"  Per-cycle amp: mean={np.mean(cycle_amps):.6f}, std={np.std(cycle_amps):.6f}, rel={np.std(cycle_amps)/np.mean(cycle_amps)*100:.2f}%")
    print(f"  660-block amp: mean={np.mean(block_amps):.6f}, std={np.std(block_amps):.6f}, rel={np.std(block_amps)/np.mean(block_amps)*100:.2f}%")
