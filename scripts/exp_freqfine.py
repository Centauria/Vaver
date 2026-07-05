"""Experiment: determine exact FreqFine scaling on FM-1.
Record FreqFine=0 → FreqFine=99 at FreqCoarse=1 (unison).
If FreqFine=99 == exactly +1 octave, ratio = 2.000.
Otherwise, measure the actual ratio to determine the mapping.
"""
import os, sys, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from vaver.audio.capture import AudioCapture
from vaver.audio.device import find_fm1_audio
from vaver.midi.port import MidiPort

SR = 44100; NOTE = 60; VEL = 100; OUT_DIR = "results/eg_calibration"
os.makedirs(OUT_DIR, exist_ok=True)
_OP6 = 105
_P = {"r1":0,"r2":1,"r3":2,"r4":3,"l1":4,"l2":5,"l3":6,"l4":7,"ol":16}

def sp(midi, off, val):
    midi.send_dx7_param(_OP6 + off, val); time.sleep(0.35)

def send_p(midi, params):
    for o, v in params.items(): sp(midi, o, v)
    time.sleep(0.3)

def kill(midi):
    try: midi.send_pc(0); time.sleep(1); midi.send_pc(127); time.sleep(3)
    except: time.sleep(2)

def record_note(midi, cap, dur):
    cap.start()
    time.sleep(0.05)
    midi.send_note_on(NOTE, VEL)
    time.sleep(dur - 0.15)
    midi.send_note_off(NOTE)
    time.sleep(0.15)
    frames = cap.stop()
    return frames

fm1_in, _ = find_fm1_audio()
cap = AudioCapture(device_index=fm1_in.index, sample_rate=SR, channels=2, dtype="int16")

# Test matrix: FreqCoarse=1 (unison), sweep FreqFine values
test_fines = [0, 25, 50, 75, 99]

with MidiPort(channel=1) as midi:
    midi.open_output(None)
    print(f"MIDI: {midi._output.name}")

    for fine in test_fines:
        kill(midi)
        send_p(midi, {
            _P["r1"]: 99, _P["l1"]: 99,
            _P["r2"]: 0,  _P["l2"]: 99,
            _P["r3"]: 0,  _P["l3"]: 99,
            _P["r4"]: 0,  _P["l4"]: 0,
            _P["ol"]: 99,
        })
        # Also send FreqCoarse=1 and FreqFine directly
        sp(midi, 18, 1)   # FreqCoarse=1
        sp(midi, 19, fine)

        frames = record_note(midi, cap, 2.0)
        mono = frames.astype(np.float64).mean(axis=1) / 32768.0
        seg = mono[int(0.5*SR):int(1.8*SR)]
        fft = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=len(seg)*4))
        freqs = np.fft.rfftfreq(len(seg)*4, 1/SR)
        peak = freqs[np.argmax(fft[:len(fft)//2])]

        import soundfile as sf
        sf.write(os.path.join(OUT_DIR, f"fine_exp_{fine:02d}.wav"), frames, SR, subtype="PCM_16")

        ratio = peak / 261.63  # C4 reference
        print(f"FreqFine={fine:2d}: {peak:.1f} Hz  ratio={ratio:.4f}  octaves={np.log2(max(ratio,0.01)):.4f}")

print("\n--- Analysis ---")
# Compute actual octave span from 0 to 99
# Need to re-read files
