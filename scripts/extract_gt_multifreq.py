"""Multi-frequency g(t) extraction — test if AM shape is universal.

Records 30s at 500Hz, 2kHz, 8kHz, 15kHz, extracts the gain function g(t)
from the Hilbert envelope, and compares spectral shapes across frequencies.

If g(t) shape (spectral distribution, not amplitude) is the same for all
carrier frequencies, the AM mechanism is universal and one calibration
suffices. If it varies, the mechanism is frequency-dependent.

Usage:
    uv run python scripts/extract_gt_multifreq.py
    uv run python scripts/extract_gt_multifreq.py --dry-run
"""
import argparse
import csv
import os
import sys
import time
import numpy as np
from scipy.io import wavfile
from scipy.signal import hilbert, butter, filtfilt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from vaver.audio.capture import AudioCapture
from vaver.audio.device import find_fm1_audio
from vaver.midi.port import MidiPort

SR = 44100
OUTPUT_DIR = "results/eg_calibration"
DURATION = 30.0  # seconds per frequency

TARGETS = [
    (500, "500 Hz"),
    (2000, "2 kHz"),
    (8000, "8 kHz"),
    (15000, "15 kHz"),
]

OP6 = 105
P = {"r1": 0, "r2": 1, "r3": 2, "r4": 3, "l1": 4, "l2": 5, "l3": 6, "l4": 7,
     "ol": 16, "fc": 18, "ff": 19}


def midi_note_freq(note):
    return 440.0 * (2.0 ** ((note - 69) / 12.0))


def freq_to_params(target_hz):
    best, best_err = None, 1e9
    for note in range(48, 85):
        base = midi_note_freq(note)
        for fc in range(1, 32):
            ratio = target_hz / (base * fc)
            if ratio < 1.0 or ratio > 2.0:
                continue
            ff = int(round((ratio - 1.0) * 100))
            ff = max(0, min(99, ff))
            actual = base * fc * (100 + ff) / 100.0
            err = abs(actual - target_hz)
            if err < best_err:
                best_err = err
                best = (note, fc, ff, actual)
    return best


def setup_hw():
    fm1_in, _ = find_fm1_audio()
    audio_dev = fm1_in.index if fm1_in else None
    midi = MidiPort(channel=1)
    midi.open_output(None)
    print(f"Audio: idx={audio_dev}, MIDI: {midi._output.name}")
    return midi, audio_dev


def midi_retry(fn, *a, retries=5, **kw):
    for i in range(retries):
        try:
            return fn(*a, **kw)
        except Exception:
            if i < retries - 1:
                time.sleep(1.0 + i)
                continue
            raise


def send_param(midi, off, val):
    midi_retry(midi.send_dx7_param, OP6 + off, val)
    time.sleep(0.5)


def kill_notes(midi):
    try: midi_retry(midi.send_pc, 0)
    except: time.sleep(0.5)
    time.sleep(1.0)
    try: midi_retry(midi.send_pc, 127)
    except: time.sleep(0.5)
    time.sleep(3.0)


def setup_voice(midi, fc, ff, ol=99):
    kill_notes(midi)
    time.sleep(1.0)
    for off, val in [(P["r1"], 99), (P["l1"], 99), (P["r2"], 0), (P["l2"], 99),
                     (P["r3"], 0), (P["l3"], 99), (P["r4"], 0), (P["l4"], 0),
                     (P["ol"], ol), (P["fc"], fc), (P["ff"], ff)]:
        send_param(midi, off, val)


def record(midi, audio_dev, note, dur):
    cap = AudioCapture(device_index=audio_dev, sample_rate=SR, channels=2,
                       dtype="int16")
    cap.start()
    time.sleep(0.5)
    cap.flush()
    midi_retry(midi.send_note_on, note, 100)
    time.sleep(dur)
    frames = cap.stop()
    try: midi_retry(midi.send_note_off, note)
    except: pass

    mono = frames.astype(np.float64)
    if mono.ndim > 1:
        mono = mono.mean(axis=1)
    mono = mono / 32768.0
    return mono


def extract_gain(mono, skip_start=2.0, skip_end=2.0):
    """Extract normalized gain function g(t) from recording."""
    seg = mono[int(skip_start * SR):int(len(mono) - skip_end * SR)]
    seg -= seg.mean()
    env = np.abs(hilbert(seg))
    gain = env / env.mean()  # g(t) normalized around 1.0
    return gain, seg


def gain_spectrum(gain):
    """Compute spectrum of g(t) - 1 (the modulation, not the DC)."""
    g = gain - 1.0
    N = len(g)
    ef = np.abs(np.fft.rfft(g * np.hanning(N)))
    efr = np.fft.rfftfreq(N, 1 / SR)
    ef[0] = 0
    return efr, ef


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="Print plan without recording")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if args.dry_run:
        print("=== Dry run ===\n")
        for target_hz, label in TARGETS:
            note, fc, ff, actual = freq_to_params(target_hz)
            print(f"{label}: target={target_hz}Hz -> note={note} FC={fc} FF={ff} "
                  f"actual={actual:.1f}Hz  dur={DURATION}s")
        total = len(TARGETS) * (DURATION + 10)
        print(f"\nTotal est time: {total:.0f}s ({total/60:.1f} min)")
        return

    midi, audio_dev = setup_hw()

    results = []

    try:
        for target_hz, label in TARGETS:
            note, fc, ff, actual = freq_to_params(target_hz)
            print(f"\n{'='*60}")
            print(f"Recording: {label} (actual={actual:.1f} Hz)")
            print(f"  note={note} FC={fc} FF={ff}")
            print(f"  Duration: {DURATION}s")
            print(f"{'='*60}")

            setup_voice(midi, fc, ff, ol=99)
            print("  Recording...", end=" ", flush=True)
            mono = record(midi, audio_dev, note, DURATION)
            kill_notes(midi)
            print(f"{len(mono)} samples ok")

            # Save raw WAV
            wav_path = os.path.join(OUTPUT_DIR,
                                    f"gt_{int(target_hz)}hz.wav")
            wavfile.write(wav_path, SR, (mono * 32767).astype(np.int16))
            print(f"  Saved: {wav_path}")

            # Extract g(t)
            gain, seg = extract_gain(mono)
            am_depth = np.std(gain) / np.mean(gain) * 100
            print(f"  Hilbert AM = {am_depth:.2f}%")

            # Compute gain spectrum
            efr, ef = gain_spectrum(gain)
            # Save spectrum CSV
            csv_path = os.path.join(OUTPUT_DIR,
                                    f"gt_{int(target_hz)}hz_gain_spectrum.csv")
            with open(csv_path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["freq_hz", "magnitude"])
                for i in range(len(efr)):
                    if efr[i] < 100:
                        w.writerow([f"{efr[i]:.4f}", f"{ef[i]:.6f}"])
            print(f"  Saved gain spectrum: {csv_path}")

            results.append({
                "target_hz": target_hz,
                "actual_hz": f"{actual:.2f}",
                "am_depth_pct": f"{am_depth:.4f}",
                "wav": wav_path,
                "csv": csv_path,
            })

            print("  Done.")

    finally:
        kill_notes(midi)
        midi.close()

    # Print summary
    print(f"\n{'='*60}")
    print("SUMMARY: g(t) spectral shape across frequencies")
    print(f"{'='*60}")
    print(f"{'Target':>10s} {'AM%':>8s} {'Ratio vs 8kHz':>15s}")
    for r, (t, _) in zip(results, TARGETS):
        baseline_am = float(results[2][1])  # 8kHz AM
        cur_am = float(r["am_depth_pct"])
        ratio = cur_am / baseline_am if baseline_am > 0 else 1
        print(f"{r['target_hz']:>7d} Hz {r['am_depth_pct']:>7s}% "
              f"{ratio:>14.3f}x")

    # Compare spectral shapes
    if len(results) >= 2:
        print(f"\n--- Envelope spectrum shape comparison ---")
        # Load all spectra, normalize to unit max
        spectra = {}
        for r in results:
            efr, ef = [], []
            csv_file = r["csv"]
            with open(csv_file) as f:
                reader = csv.reader(f)
                next(reader)
                for row in reader:
                    efr.append(float(row[0]))
                    ef.append(float(row[1]))
            efr = np.array(efr); ef = np.array(ef)
            ef_norm = ef / ef.max()
            spectra[int(r["target_hz"])] = (efr, ef_norm)

        # Correlation between 8kHz and others
        ref_efr, ref_ef = spectra[8000]
        from scipy.interpolate import interp1d
        cf = np.linspace(1, 40, 500)
        ref_i = interp1d(ref_efr, ref_ef, bounds_error=False,
                         fill_value=0)(cf)

        for target_hz in [500, 2000, 15000]:
            if target_hz not in spectra:
                continue
            efr_t, ef_t = spectra[target_hz]
            tmp_i = interp1d(efr_t, ef_t, bounds_error=False,
                             fill_value=0)(cf)
            corr = np.corrcoef(ref_i, tmp_i)[0, 1]
            print(f"  g(t) spectrum corr 8kHz vs {target_hz}Hz: r = {corr:.4f}")
            if corr > 0.90:
                print(f"    -> SHAPE IS UNIVERSAL (corr>0.9)")
            elif corr > 0.70:
                print(f"    -> SHAPE MOSTLY PRESERVED (corr>0.7)")
            else:
                print(f"    -> SHAPE DIFFERS (corr<0.7) — g(t) is frequency-dependent")

    print(f"\nAll outputs in: {OUTPUT_DIR}/")
    print("Done.")


if __name__ == "__main__":
    main()
