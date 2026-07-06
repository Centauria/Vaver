"""FM-1 AM Depth vs Carrier Frequency -- Internal Sample Rate Investigation.

Records steady-state sine waves at 10 frequencies (1k-10kHz), measures
FFT sideband depth, and fits the theoretical formula:
    m(f) = (1 - cos(pi * f / fs_internal)) / 2

to determine FM-1's internal sample rate (suspected 49096 Hz, DX7 native).

Usage:
    uv run python scripts/test_am_depth.py
    uv run python scripts/test_am_depth.py --dry-run
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
from scipy.io import wavfile
from scipy.optimize import curve_fit

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from vaver.audio.capture import AudioCapture
from vaver.audio.device import find_fm1_audio
from vaver.midi.port import MidiPort

SR = 44100
OUTPUT_DIR = "results/eg_calibration"
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "am_depth_results.csv")

_OP6 = 105
_P = {
    "r1": 0, "r2": 1, "r3": 2, "r4": 3,
    "l1": 4, "l2": 5, "l3": 6, "l4": 7,
    "ol": 16, "fc": 18, "ff": 19,
}

# (target_hz, midi_note, freq_coarse, freq_fine) -- error < 0.5 Hz
FREQ_SPECS = [
    (1000,  37, 13, 11),   # C#2, 999.9 Hz
    (2000,  37, 26, 11),   # C#2, 1999.9 Hz
    (3000,  39, 29, 33),   # D#2, 3000.0 Hz
    (4000,  49, 26, 11),   # C#3, 3999.7 Hz
    (5000,  44, 28, 72),   # G#2, 5000.3 Hz
    (6000,  51, 29, 33),   # D#3, 6000.1 Hz
    (7000,  54, 22, 72),   # F#3, 7000.3 Hz
    (8000,  61, 26, 11),   # C#4, 7999.5 Hz
    (9000,  60, 20, 72),   # C4,  8999.9 Hz
    (10000, 56, 28, 72),   # G#3, 10000.5 Hz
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


def measure_am(mono, sr=SR):
    n = len(mono)
    seg = mono[n // 4:3 * n // 4]
    N = len(seg)
    fft_mag = np.abs(np.fft.rfft(seg))
    freqs = np.fft.rfftfreq(N, 1.0 / sr)
    dc_skip = max(1, int(100 * N / sr))
    ci = dc_skip + np.argmax(fft_mag[dc_skip:])
    cf = freqs[ci]
    cm = fft_mag[ci]
    sb_lo = max(0, int((cf - 200) * N / sr))
    sb_hi = min(len(fft_mag), int((cf + 200) * N / sr))
    sb_ex_lo = max(0, int((cf - 50) * N / sr))
    sb_ex_hi = min(len(fft_mag), int((cf + 50) * N / sr))
    sb = fft_mag.copy()
    sb[sb_ex_lo:sb_ex_hi + 1] = 0
    sb_pow = np.sum(sb[sb_lo:sb_hi + 1] ** 2)
    am = np.sqrt(2 * sb_pow / cm ** 2) if cm > 0 and sb_pow > 0 else 0.0
    am_db = 20 * np.log10(max(am, 1e-10))
    sb_peak = sb_lo + np.argmax(sb[sb_lo:sb_hi + 1])
    sb_off = abs(freqs[sb_peak] - cf)
    return cf, am, am_db, sb_off


def am_model(f, fs):
    return (1 - np.cos(np.pi * f / fs)) / 2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        print("Dry run -- would record these frequencies:")
        for t, n, fc, ff in FREQ_SPECS:
            b = 440 * (2 ** ((n - 69) / 12))
            a = b * fc * (100 + ff) / 100
            print(f"  {t:6d} Hz  note={n:3d} FC={fc:2d} FF={ff:2d}  actual={a:.1f} Hz")
        return

    midi, cap = setup_hw()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    rows = []

    try:
        cap.start()
        time.sleep(1.0)
        cap.flush()
        cap.stop()

        for idx, (t, n, fc, ff) in enumerate(FREQ_SPECS):
            print(f"\n[{idx + 1}/{len(FREQ_SPECS)}] {t} Hz  note={n} FC={fc} FF={ff}")
            setup_voice(midi, n, fc, ff)
            mono = record_steady(midi, cap, n)
            kill_notes(midi)

            wav_path = os.path.join(OUTPUT_DIR, f"am_test_{t:05d}hz.wav")
            wavfile.write(wav_path, SR, (mono * 32767).astype(np.int16))

            cf, am, am_db, sb = measure_am(mono)
            print(f"  Carrier={cf:.1f} Hz  AM={am:.6f} ({am_db:.1f} dB)  SB offset={sb:.1f} Hz")
            rows.append({
                "target": t, "note": n, "fc": fc, "ff": ff,
                "carrier": f"{cf:.2f}", "am": f"{am:.8f}",
                "am_db": f"{am_db:.2f}", "sb_off": f"{sb:.2f}",
            })
    finally:
        kill_notes(midi)
        midi.close()

    with open(OUTPUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {len(rows)} rows to {OUTPUT_CSV}")

    # Fit theoretical model
    freqs_m = np.array([float(r["carrier"]) for r in rows])
    am_m = np.array([float(r["am"]) for r in rows])

    try:
        popt, pcov = curve_fit(am_model, freqs_m, am_m, p0=[49096], bounds=(30000, 70000))
        fs = popt[0]
        err = np.sqrt(pcov[0][0])
        am_pred = am_model(freqs_m, fs)
        ss_res = np.sum((am_m - am_pred) ** 2)
        ss_tot = np.sum((am_m - np.mean(am_m)) ** 2)
        r2 = 1 - ss_res / ss_tot

        print(f"\n{'=' * 60}")
        print(f"Fitted fs = {fs:.1f} +/- {err:.1f} Hz   R^2 = {r2:.6f}")
        print(f"{'=' * 60}")

        for c in [44100, 48000, 49096, 50000]:
            ap = am_model(freqs_m, c)
            sr_ = np.sum((am_m - ap) ** 2)
            r2c = 1 - sr_ / ss_tot
            tag = " <-- FIT" if abs(c - fs) < 500 else ""
            print(f"  fs={c}: R^2={r2c:.6f}{tag}")

    except Exception as e:
        print(f"\nFit failed: {e}")


if __name__ == "__main__":
    main()
