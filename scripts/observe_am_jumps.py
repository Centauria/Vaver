"""Record a steady 8kHz tone from FM-1 and analyze amplitude behavior.

Focus: observe amplitude jumping/stepping in the steady-state waveform.
"""
import os
import sys
import time

import numpy as np
from scipy.io import wavfile
from scipy.signal import hilbert

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from vaver.audio.capture import AudioCapture
from vaver.audio.device import find_fm1_audio
from vaver.midi.port import MidiPort

SR = 44100
OUTPUT_DIR = "results/eg_calibration"

_OP6 = 105
_P = {"r1": 0, "r2": 1, "r3": 2, "r4": 3, "l1": 4, "l2": 5, "l3": 6, "l4": 7,
      "ol": 16, "fc": 18, "ff": 19}


def setup_hw():
    fm1_in, _ = find_fm1_audio()
    audio_dev = fm1_in.index if fm1_in else None
    midi = MidiPort(channel=1)
    midi.open_output(None)
    print(f"Audio: idx={audio_dev}, MIDI: {midi._output.name}")
    return midi, audio_dev


def _midi_retry(fn, *a, retries=5, **kw):
    for i in range(retries):
        try:
            return fn(*a, **kw)
        except Exception as e:
            if i < retries - 1:
                time.sleep(1.0 * (i + 1))
                continue
            raise


def sp(midi, off, val):
    _midi_retry(midi.send_dx7_param, _OP6 + off, val)
    time.sleep(0.5)


def kill_notes(midi):
    try:
        _midi_retry(midi.send_pc, 0)
    except Exception:
        time.sleep(0.5)
    time.sleep(1.0)
    try:
        _midi_retry(midi.send_pc, 127)
    except Exception:
        time.sleep(0.5)
    time.sleep(3.0)


def setup_voice(midi, note, fc, ff, ol=99):
    kill_notes(midi)
    time.sleep(1.0)
    for off, val in [(_P["r1"], 99), (_P["l1"], 99), (_P["r2"], 0), (_P["l2"], 99),
                     (_P["r3"], 0), (_P["l3"], 99), (_P["r4"], 0), (_P["l4"], 0),
                     (_P["ol"], ol), (_P["fc"], fc), (_P["ff"], ff)]:
        sp(midi, off, val)


def main():
    print("=" * 60)
    print("FM-1 AM Jump Observation — 8kHz Steady Tone")
    print("=" * 60)

    midi, audio_dev = setup_hw()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    try:
        # Setup voice: sustained 8kHz, OP6 only
        # note=61 (C4), FC=26, FF=11 → ~8kHz
        setup_voice(midi, 61, 26, 11, ol=99)

        # Record 10s
        dur = 10.0
        print(f"\nRecording {dur}s at 8kHz...")
        cap = AudioCapture(device_index=audio_dev, sample_rate=SR, channels=2, dtype="int16")
        cap.start()
        time.sleep(0.5)
        cap.flush()
        _midi_retry(midi.send_note_on, 61, 100)
        time.sleep(dur)
        frames = cap.stop()
        _midi_retry(midi.send_note_off, 61)

        if frames.ndim > 1:
            mono = frames.astype(np.float64).mean(axis=1) / 32768.0
        else:
            mono = frames.astype(np.float64) / 32768.0

        print(f"Recorded {len(mono)} samples ({len(mono)/SR:.2f}s)")

        # Save raw WAV
        wav_path = os.path.join(OUTPUT_DIR, "am_jump_8khz_raw.wav")
        wavfile.write(wav_path, SR, (mono * 32767).astype(np.int16))
        print(f"Saved to {wav_path}")

        # Analyze envelope
        print("\n--- Envelope Analysis ---")
        analytic = hilbert(mono)
        envelope = np.abs(analytic)

        # Trim steady state (skip first 1s, last 0.5s)
        i0 = int(SR * 1.0)
        i1 = int(SR * (dur - 0.5))
        env_steady = envelope[i0:i1]

        print(f"Steady state: {len(env_steady)} samples ({len(env_steady)/SR:.2f}s)")
        print(f"Envelope mean: {np.mean(env_steady):.6f}")
        print(f"Envelope std:  {np.std(env_steady):.6f}")
        print(f"Envelope min:  {np.min(env_steady):.6f}")
        print(f"Envelope max:  {np.max(env_steady):.6f}")
        print(f"AM depth (std/mean): {np.std(env_steady)/np.mean(env_steady)*100:.4f}%")

        # Look at envelope in short windows (0.5ms = ~22 samples)
        win_ms = 0.5
        win_samples = int(SR * win_ms / 1000)
        n_windows = len(env_steady) // win_samples
        env_windowed = np.array([
            np.mean(env_steady[i*win_samples:(i+1)*win_samples])
            for i in range(n_windows)
        ])

        print(f"\nWindowed envelope ({win_ms}ms windows, {n_windows} windows):")
        print(f"  mean: {np.mean(env_windowed):.6f}")
        print(f"  std:  {np.std(env_windowed):.6f}")
        print(f"  min:  {np.min(env_windowed):.6f}")
        print(f"  max:  {np.max(env_windowed):.6f}")

        # Look for discrete levels (histogram)
        n_bins = 50
        hist, bin_edges = np.histogram(env_windowed, bins=n_bins)
        print(f"\nEnvelope histogram ({n_bins} bins):")
        # Show top 10 most common levels
        top_idx = np.argsort(hist)[::-1][:10]
        for idx in sorted(top_idx):
            level = (bin_edges[idx] + bin_edges[idx+1]) / 2
            count = hist[idx]
            pct = count / n_windows * 100
            print(f"  {level:.6f}  ({pct:5.1f}% of windows)")

        # Look for jumps: detect where envelope changes significantly
        diff = np.abs(np.diff(env_windowed))
        threshold = np.std(diff) * 3
        jump_indices = np.where(diff > threshold)[0]
        print(f"\nJump detection (threshold={threshold:.6f}):")
        print(f"  Found {len(jump_indices)} jumps in {n_windows} windows")
        if len(jump_indices) > 1:
            jump_intervals = np.diff(jump_indices) * win_ms
            print(f"  Jump interval: mean={np.mean(jump_intervals):.2f}ms, std={np.std(jump_intervals):.2f}ms")
            print(f"  Jump interval: min={np.min(jump_intervals):.2f}ms, max={np.max(jump_intervals):.2f}ms")

        # Save envelope data for further analysis
        env_csv = os.path.join(OUTPUT_DIR, "am_jump_8khz_envelope.csv")
        with open(env_csv, "w") as f:
            f.write("time_ms,amplitude\n")
            for i in range(len(env_windowed)):
                t_ms = i * win_ms + win_ms/2
                f.write(f"{t_ms:.3f},{env_windowed[i]:.8f}\n")
        print(f"\nSaved envelope to {env_csv}")

        # Also look at raw waveform cycles
        print("\n--- Raw Waveform Analysis ---")
        # Extract a small segment (10 cycles at 8kHz ≈ 1.25ms ≈ 55 samples)
        seg_start = int(SR * 2.0)  # at 2s
        seg_len = 55  # ~10 cycles at 8kHz
        seg = mono[seg_start:seg_start+seg_len]
        print(f"Raw waveform at t=2.0s ({seg_len} samples):")
        print(f"  peak-to-peak: {np.max(seg)-np.min(seg):.6f}")
        print(f"  values: {seg[:20]}")

        # Check if amplitude is constant across cycles
        # Extract peak amplitude per cycle
        # At 8kHz, one cycle = 44100/8000 ≈ 5.5 samples
        # Use zero-crossing detection
        crossings = []
        for i in range(1, len(mono)):
            if mono[i-1] < 0 and mono[i] >= 0:
                crossings.append(i)
        
        if len(crossings) > 2:
            # Peak amplitude per cycle
            cycle_peaks = []
            for i in range(len(crossings)-1):
                cycle = mono[crossings[i]:crossings[i+1]]
                cycle_peaks.append(np.max(np.abs(cycle)))
            
            cycle_peaks = np.array(cycle_peaks)
            # Trim to steady state
            first_cross = int(SR * 1.0)
            last_cross = int(SR * (dur - 0.5))
            steady_mask = (np.array(crossings[:-1]) >= first_cross) & (np.array(crossings[:-1]) < last_cross)
            steady_peaks = cycle_peaks[steady_mask]
            
            print(f"\nPer-cycle peak amplitude (steady state, {len(steady_peaks)} cycles):")
            print(f"  mean: {np.mean(steady_peaks):.6f}")
            print(f"  std:  {np.std(steady_peaks):.6f}")
            print(f"  min:  {np.min(steady_peaks):.6f}")
            print(f"  max:  {np.max(steady_peaks):.6f}")
            print(f"  AM depth: {np.std(steady_peaks)/np.mean(steady_peaks)*100:.4f}%")
            
            # Histogram of cycle peaks
            unique_peaks = np.unique(np.round(steady_peaks, 6))
            if len(unique_peaks) < 20:
                print(f"\n  Distinct peak values ({len(unique_peaks)}):")
                for p in unique_peaks[:20]:
                    count = np.sum(np.abs(steady_peaks - p) < 1e-6)
                    print(f"    {p:.6f}  ({count} cycles)")

    finally:
        kill_notes(midi)
        midi.close()

    print("\nDone.")


if __name__ == "__main__":
    main()
