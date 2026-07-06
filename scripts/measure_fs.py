"""FM-1 Internal Sample Rate Measurement -- 50 Frequency Points.

Measures Hilbert AM depth at 50 frequencies (500-10000 Hz) and fits
the theoretical formula: m(f) = (1 - cos(pi * f / fs)) / 2

to precisely determine FM-1's internal sample rate.

Usage:
    uv run python scripts/measure_fs.py
"""
import csv
import os
import sys
import time

import numpy as np
from scipy.io import wavfile
from scipy.signal import hilbert
from scipy.optimize import curve_fit

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from vaver.audio.capture import AudioCapture
from vaver.audio.device import find_fm1_audio
from vaver.midi.port import MidiPort

SR = 44100
OUTPUT_DIR = "results/eg_calibration"
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "fs_measurement.csv")

_OP6 = 105
_P = {"r1": 0, "r2": 1, "r3": 2, "r4": 3, "l1": 4, "l2": 5, "l3": 6, "l4": 7,
      "ol": 16, "fc": 18, "ff": 19}

# 50 frequencies, 500-10000 Hz, max error < 0.54 Hz
FREQ_SPECS = [
    (500, 46, 3, 43),    (694, 43, 4, 77),    (888, 44, 5, 71),
    (1082, 47, 6, 46),   (1276, 42, 7, 97),   (1469, 41, 9, 87),
    (1663, 44, 9, 78),   (1857, 37, 20, 34),  (2051, 40, 19, 31),
    (2245, 39, 26, 11),  (2439, 38, 22, 51),  (2633, 36, 23, 75),
    (2827, 50, 11, 75),  (3020, 38, 22, 87),  (3214, 42, 25, 39),
    (3408, 36, 27, 93),  (3602, 40, 31, 41),  (3796, 51, 20, 22),
    (3990, 48, 25, 22),  (4184, 48, 26, 23),  (4378, 51, 21, 34),
    (4571, 53, 17, 54),  (4765, 46, 29, 41),  (4959, 52, 17, 77),
    (5153, 49, 22, 69),  (5347, 46, 31, 48),  (5541, 53, 19, 67),
    (5735, 60, 16, 37),  (5929, 60, 22, 3),   (6122, 57, 23, 21),
    (6316, 45, 29, 98),  (6510, 52, 25, 58),  (6704, 54, 24, 51),
    (6898, 50, 27, 74),  (7092, 62, 21, 15),  (7286, 55, 21, 77),
    (7480, 55, 24, 59),  (7673, 69, 16, 9),   (7867, 62, 19, 41),
    (8061, 50, 30, 83),  (8255, 55, 26, 62),  (8449, 58, 25, 45),
    (8643, 64, 19, 38),  (8837, 62, 17, 77),  (9031, 61, 18, 81),
    (9224, 52, 29, 93),  (9418, 60, 20, 80),  (9612, 60, 22, 67),
    (9806, 65, 18, 56),  (10000, 56, 28, 72),
]


def setup_hw():
    fm1_in, _ = find_fm1_audio()
    audio_dev = fm1_in.index if fm1_in else None
    cap = AudioCapture(device_index=audio_dev, sample_rate=SR, channels=2, dtype="int16")
    midi = MidiPort(channel=1)
    midi.open_output(None)
    print(f"Audio: idx={audio_dev}, MIDI: {midi._output.name}")
    return midi, cap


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
    time.sleep(0.35)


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


def setup_voice(midi, note, fc, ff):
    kill_notes(midi)
    for off, val in [(_P["r1"], 99), (_P["l1"], 99), (_P["r2"], 0), (_P["l2"], 99),
                     (_P["r3"], 0), (_P["l3"], 99), (_P["r4"], 0), (_P["l4"], 0),
                     (_P["ol"], 99), (_P["fc"], fc), (_P["ff"], ff)]:
        sp(midi, off, val)


def record_steady(midi, cap, note, dur=5.0):
    cap.flush()
    cap.start()
    time.sleep(0.5)
    cap.flush()
    _midi_retry(midi.send_note_on, note, 100)
    time.sleep(dur)
    frames = cap.stop()
    try:
        _midi_retry(midi.send_note_off, note)
    except Exception:
        pass
    if frames.ndim > 1:
        mono = frames.astype(np.float64).mean(axis=1) / 32768.0
    else:
        mono = frames.astype(np.float64) / 32768.0
    return mono


def measure_hilbert_am(mono, sr=SR):
    """Measure AM depth using Hilbert envelope."""
    n = len(mono)
    seg = mono[n // 4:3 * n // 4]
    env = np.abs(hilbert(seg))
    mean_env = np.mean(env)
    std_env = np.std(env)
    am_depth = std_env / mean_env if mean_env > 0 else 0.0

    # Also get carrier frequency
    N = len(seg)
    fft_mag = np.abs(np.fft.rfft(seg))
    freqs = np.fft.rfftfreq(N, 1.0 / sr)
    ci = np.argmax(fft_mag[1:]) + 1
    carrier = freqs[ci]

    return carrier, am_depth


def am_model(f, fs):
    return (1 - np.cos(np.pi * f / fs)) / 2


def main():
    midi, cap = setup_hw()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    rows = []

    t_start = time.time()

    try:
        cap.start()
        time.sleep(1.0)
        cap.flush()
        cap.stop()

        for idx, (target, note, fc, ff) in enumerate(FREQ_SPECS):
            elapsed = time.time() - t_start
            eta = elapsed / max(idx, 1) * (len(FREQ_SPECS) - idx) if idx > 0 else 0
            print(f"[{idx+1}/{len(FREQ_SPECS)}] {target}Hz  note={note} FC={fc} FF={ff}  (ETA {eta/60:.1f}min)")

            setup_voice(midi, note, fc, ff)
            mono = record_steady(midi, cap, note, dur=5.0)
            kill_notes(midi)

            carrier, am = measure_hilbert_am(mono)
            print(f"  carrier={carrier:.1f}Hz  AM={am*100:.3f}%")

            rows.append({
                "target": target, "note": note, "fc": fc, "ff": ff,
                "carrier": f"{carrier:.2f}", "am": f"{am:.8f}",
            })

    finally:
        kill_notes(midi)
        midi.close()

    # Save CSV
    with open(OUTPUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {len(rows)} rows to {OUTPUT_CSV}")

    # Fit model
    freqs_m = np.array([float(r["carrier"]) for r in rows])
    am_m = np.array([float(r["am"]) for r in rows])

    try:
        popt, pcov = curve_fit(am_model, freqs_m, am_m, p0=[53310], bounds=(40000, 70000))
        fs = popt[0]
        fs_err = np.sqrt(pcov[0][0])
        am_pred = am_model(freqs_m, fs)
        ss_res = np.sum((am_m - am_pred) ** 2)
        ss_tot = np.sum((am_m - np.mean(am_m)) ** 2)
        r2 = 1 - ss_res / ss_tot

        print(f"\n{'=' * 60}")
        print(f"Fitted fs = {fs:.1f} +/- {fs_err:.1f} Hz")
        print(f"R^2 = {r2:.8f}")
        print(f"{'=' * 60}")

        for c in [44100, 48000, 49096, 50000, 53000, 53310, 55000, 60000]:
            ap = am_model(freqs_m, c)
            ss = np.sum((am_m - ap) ** 2)
            r2c = 1 - ss / ss_tot
            print(f"  fs={c:6d}: R^2={r2c:.8f}")

        # Residual analysis
        residuals = (am_m - am_pred) * 100  # in percent
        print(f"\nResiduals (measured - fitted, in %):")
        print(f"  Mean: {np.mean(residuals):.4f}%")
        print(f"  Std:  {np.std(residuals):.4f}%")
        print(f"  Max:  {np.max(np.abs(residuals)):.4f}%")

    except Exception as e:
        print(f"\nFit failed: {e}")


if __name__ == "__main__":
    main()
