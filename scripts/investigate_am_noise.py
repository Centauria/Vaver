"""FM-1 AM Noise Investigation — Comprehensive Experiments.

Investigates the source of ~5.3% AM noise at 8kHz (independent of output
sample rate). Runs multiple experiments to distinguish hardware-specific
effects from measurement artifacts.

Experiments:
  A. Frequency sweep (500-10kHz) — HW + SIM comparison
  B. Output level dependency (OL=20/50/99) — HW + SIM
  C. Algorithm dependency (Algo 32 vs Algo 1) — HW + SIM
  D. Time stability (30s at 8kHz) — HW + SIM

Key insight: If SIM shows the same AM pattern, it's inherent to the FM
engine/measurement method. If SIM shows zero AM, it's hardware-specific.

Usage:
    uv run python scripts/investigate_am_noise.py --dry-run
    uv run python scripts/investigate_am_noise.py --experiments all
    uv run python scripts/investigate_am_noise.py --experiments freq,level
    uv run python scripts/investigate_am_noise.py --experiments sim-only  # SIM only (no HW)
"""
import argparse
import csv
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
from vaver.test.sysex_params import DX7Synth, load_yaml_voice, set_voice_param

SR = 44100
OUTPUT_DIR = "results/eg_calibration"
YAML_VOICE = "128 SINE.yaml"

_OP6 = 105
_P = {"r1": 0, "r2": 1, "r3": 2, "r4": 3, "l1": 4, "l2": 5, "l3": 6, "l4": 7,
      "ol": 16, "fc": 18, "ff": 19}


def measure_am_depth(mono, sr=SR, trim=0.25):
    """Measure AM depth using Hilbert envelope, trimming start/end."""
    n = len(mono)
    i0 = int(n * trim)
    i1 = int(n * (1 - trim))
    seg = mono[i0:i1]
    env = np.abs(hilbert(seg))
    mean_env = np.mean(env)
    std_env = np.std(env)
    return std_env / mean_env if mean_env > 0 else 0.0


def measure_am_spectrum(mono, sr=SR, trim=0.20):
    """Return AM envelope spectrum (freqs, magnitudes) for debug."""
    n = len(mono)
    i0 = int(n * trim)
    i1 = int(n * (1 - trim))
    seg = mono[i0:i1]
    env = np.abs(hilbert(seg))
    env = env - np.mean(env)
    N = len(env)
    from scipy.signal import windows
    win = windows.blackmanharris(N)
    env_win = env * win
    n_fft = 2**int(np.ceil(np.log2(N)))
    if n_fft < 2**18:
        n_fft = 2**18
    padded = np.zeros(n_fft)
    padded[:N] = env_win
    spec = np.abs(np.fft.rfft(padded))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    return freqs, spec


# ---------------------------------------------------------------------------
# Hardware helpers
# ---------------------------------------------------------------------------

def setup_hw():
    fm1_in, _ = find_fm1_audio()
    audio_dev = fm1_in.index if fm1_in else None
    midi = MidiPort(channel=1)
    midi.open_output(None)
    print(f"  Audio: idx={audio_dev}, MIDI: {midi._output.name}")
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


def record_hw(midi, audio_dev, note, dur):
    cap = AudioCapture(device_index=audio_dev, sample_rate=SR, channels=2, dtype="int16")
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


# ---------------------------------------------------------------------------
# Simulator helpers
# ---------------------------------------------------------------------------

def render_sim(note, fc, ff, ol=99, dur=5.0, algo=32):
    """Render with simulator using same voice config as HW."""
    voice = load_yaml_voice(YAML_VOICE)
    # Set algorithm
    set_voice_param(voice, 134, algo)
    # Configure OP6 only (others silent)
    for op_idx in range(6):
        dx7_op = op_idx + 1
        base = _OP_BASE[dx7_op]
        if dx7_op == 6:
            set_voice_param(voice, base + 0, 99)   # R1
            set_voice_param(voice, base + 1, 0)     # R2
            set_voice_param(voice, base + 2, 0)     # R3
            set_voice_param(voice, base + 3, 0)     # R4
            set_voice_param(voice, base + 4, 99)    # L1
            set_voice_param(voice, base + 5, 99)    # L2
            set_voice_param(voice, base + 6, 99)    # L3
            set_voice_param(voice, base + 7, 0)     # L4
            set_voice_param(voice, base + 16, ol)   # Out Level
            set_voice_param(voice, base + 18, fc)   # FreqCoarse
            set_voice_param(voice, base + 19, ff)   # FreqFine
        else:
            set_voice_param(voice, base + 16, 0)    # Out Level = 0 (silent)

    synth = DX7Synth(voice)
    audio = synth.render(
        midinote=note, velocity=100, duration=dur, sr=SR,
        output_gain=0.08, note_off_time=dur - 0.5,
    )
    return audio


# _OP_BASE mapping (DX7 OP number → voice byte offset)
_OP_BASE = {
    1: 0,   2: 7,   3: 14,  4: 21,  5: 28,  6: 35,
}


# ---------------------------------------------------------------------------
# Frequency specs (note, fc, ff → approximate Hz)
# ---------------------------------------------------------------------------

FREQ_SPECS = [
    (500,   46, 3, 43),
    (1000,  37, 13, 11),
    (2000,  37, 26, 11),
    (4000,  49, 26, 11),
    (6000,  60, 16, 37),
    (8000,  61, 26, 11),
    (10000, 56, 28, 72),
]


def approx_freq(note, fc, ff):
    return 440 * (2 ** ((note - 69) / 12)) * fc * (100 + ff) / 100


# ---------------------------------------------------------------------------
# Experiment A: Frequency sweep
# ---------------------------------------------------------------------------

def experiment_freq_hw(midi, audio_dev):
    """HW frequency sweep: measure AM at each frequency."""
    results = []
    for idx, (target, note, fc, ff) in enumerate(FREQ_SPECS):
        hz = approx_freq(note, fc, ff)
        print(f"  [{idx+1}/{len(FREQ_SPECS)}] {hz:.0f} Hz (note={note} FC={fc} FF={ff})...", end=" ", flush=True)
        setup_voice(midi, note, fc, ff)
        mono = record_hw(midi, audio_dev, note, 5.0)
        am = measure_am_depth(mono)
        print(f"AM = {am*100:.3f}%")
        results.append({"source": "hw", "target_hz": target, "carrier_hz": f"{hz:.1f}",
                        "am_pct": f"{am*100:.4f}", "ol": 99, "algo": 32})
        wavfile.write(os.path.join(OUTPUT_DIR, f"am_freq_{target}hz_hw.wav"),
                      SR, (mono * 32767).astype(np.int16))
    return results


def experiment_freq_sim():
    """SIM frequency sweep: measure AM at each frequency."""
    results = []
    for idx, (target, note, fc, ff) in enumerate(FREQ_SPECS):
        hz = approx_freq(note, fc, ff)
        print(f"  [{idx+1}/{len(FREQ_SPECS)}] {hz:.0f} Hz (SIM)...", end=" ", flush=True)
        mono = render_sim(note, fc, ff, ol=99, dur=5.0)
        am = measure_am_depth(mono)
        print(f"AM = {am*100:.4f}%")
        results.append({"source": "sim", "target_hz": target, "carrier_hz": f"{hz:.1f}",
                        "am_pct": f"{am*100:.4f}", "ol": 99, "algo": 32})
        wavfile.write(os.path.join(OUTPUT_DIR, f"am_freq_{target}hz_sim.wav"),
                      SR, (mono * 32767).astype(np.int16))
    return results


# ---------------------------------------------------------------------------
# Experiment B: Output level dependency
# ---------------------------------------------------------------------------

OL_VALUES = [20, 50, 99]
TEST_NOTE_OL = 61   # C4
TEST_FC_OL = 26
TEST_FF_OL = 11     # ~8kHz


def experiment_level_hw(midi, audio_dev):
    """HW output level sweep at 8kHz."""
    results = []
    for ol in OL_VALUES:
        print(f"  OL={ol}...", end=" ", flush=True)
        setup_voice(midi, TEST_NOTE_OL, TEST_FC_OL, TEST_FF_OL, ol=ol)
        mono = record_hw(midi, audio_dev, TEST_NOTE_OL, 5.0)
        am = measure_am_depth(mono)
        rms = np.sqrt(np.mean(mono**2))
        print(f"AM = {am*100:.3f}%  RMS = {rms:.6f}")
        results.append({"source": "hw", "target_hz": 8000, "carrier_hz": "~8000",
                        "am_pct": f"{am*100:.4f}", "ol": ol, "algo": 32, "rms": f"{rms:.6f}"})
        wavfile.write(os.path.join(OUTPUT_DIR, f"am_ol{ol}_hw.wav"),
                      SR, (mono * 32767).astype(np.int16))
    return results


def experiment_level_sim():
    """SIM output level sweep at 8kHz."""
    results = []
    for ol in OL_VALUES:
        print(f"  OL={ol} (SIM)...", end=" ", flush=True)
        mono = render_sim(TEST_NOTE_OL, TEST_FC_OL, TEST_FF_OL, ol=ol, dur=5.0)
        am = measure_am_depth(mono)
        rms = np.sqrt(np.mean(mono**2))
        print(f"AM = {am*100:.4f}%  RMS = {rms:.6f}")
        results.append({"source": "sim", "target_hz": 8000, "carrier_hz": "~8000",
                        "am_pct": f"{am*100:.4f}", "ol": ol, "algo": 32, "rms": f"{rms:.6f}"})
        wavfile.write(os.path.join(OUTPUT_DIR, f"am_ol{ol}_sim.wav"),
                      SR, (mono * 32767).astype(np.int16))
    return results


# ---------------------------------------------------------------------------
# Experiment C: Algorithm dependency
# ---------------------------------------------------------------------------

ALGO_SPECS = [
    (32, "Single OP (OP6 only, algo 32)"),
    (1,  "6-OP chain (algo 1)"),
]


def experiment_algo_hw(midi, audio_dev):
    """HW algorithm comparison."""
    results = []
    for algo, desc in ALGO_SPECS:
        print(f"  Algo {algo}: {desc}...", end=" ", flush=True)
        voice = load_yaml_voice(YAML_VOICE)
        # Override algorithm
        set_voice_param(voice, 134, algo)
        # Ensure OP6 is the primary sounding operator
        # For algo 1, all 6 OPs are active; for algo 32, only OP6
        # We'll use the 128 SINE yaml as-is (OP6 OL=99, others OL=0)
        # Send via MIDI: load preset, set algo
        kill_notes(midi)
        time.sleep(1.0)
        _midi_retry(midi.send_pc, 127)
        time.sleep(1.0)
        # Send algo param
        _midi_retry(midi.send_dx7_param, 134, algo)
        time.sleep(0.5)
        # Set OP6 envelope for sustained tone
        for off, val in [(_P["r1"], 99), (_P["l1"], 99), (_P["r2"], 0), (_P["l2"], 99),
                         (_P["r3"], 0), (_P["l3"], 99), (_P["r4"], 0), (_P["l4"], 0),
                         (_P["ol"], 99), (_P["fc"], 26), (_P["ff"], 11)]:
            sp(midi, off, val)
        mono = record_hw(midi, audio_dev, 61, 5.0)
        am = measure_am_depth(mono)
        print(f"AM = {am*100:.3f}%")
        results.append({"source": "hw", "target_hz": 8000, "carrier_hz": "~8000",
                        "am_pct": f"{am*100:.4f}", "ol": 99, "algo": algo})
        wavfile.write(os.path.join(OUTPUT_DIR, f"am_algo{algo}_hw.wav"),
                      SR, (mono * 32767).astype(np.int16))
    return results


def experiment_algo_sim():
    """SIM algorithm comparison."""
    results = []
    for algo, desc in ALGO_SPECS:
        print(f"  Algo {algo}: {desc} (SIM)...", end=" ", flush=True)
        mono = render_sim(61, 26, 11, ol=99, dur=5.0, algo=algo)
        am = measure_am_depth(mono)
        print(f"AM = {am*100:.4f}%")
        results.append({"source": "sim", "target_hz": 8000, "carrier_hz": "~8000",
                        "am_pct": f"{am*100:.4f}", "ol": 99, "algo": algo})
        wavfile.write(os.path.join(OUTPUT_DIR, f"am_algo{algo}_sim.wav"),
                      SR, (mono * 32767).astype(np.int16))
    return results


# ---------------------------------------------------------------------------
# Experiment D: Time stability
# ---------------------------------------------------------------------------

def experiment_time_hw(midi, audio_dev):
    """HW time stability: 30s recording, analyze AM in 5s windows."""
    print(f"  Recording 30s at 8kHz...", end=" ", flush=True)
    setup_voice(midi, 61, 26, 11)
    mono = record_hw(midi, audio_dev, 61, 30.0)
    wavfile.write(os.path.join(OUTPUT_DIR, "am_time_30s_hw.wav"),
                  SR, (mono * 32767).astype(np.int16))

    # Analyze in 5s windows
    win_dur = 5.0
    win_samples = int(SR * win_dur)
    n_windows = len(mono) // win_samples
    results = []
    for i in range(n_windows):
        seg = mono[i * win_samples:(i + 1) * win_samples]
        am = measure_am_depth(seg, trim=0.1)
        t_sec = i * win_dur + win_dur / 2
        print(f"    t={t_sec:.1f}s: AM = {am*100:.3f}%")
        results.append({"source": "hw", "time_s": f"{t_sec:.1f}", "am_pct": f"{am*100:.4f}"})
    return results


def experiment_time_sim():
    """SIM time stability: 30s recording, analyze AM in 5s windows."""
    print(f"  Rendering 30s SIM...", end=" ", flush=True)
    mono = render_sim(61, 26, 11, ol=99, dur=30.0)
    wavfile.write(os.path.join(OUTPUT_DIR, "am_time_30s_sim.wav"),
                  SR, (mono * 32767).astype(np.int16))

    win_dur = 5.0
    win_samples = int(SR * win_dur)
    n_windows = len(mono) // win_samples
    results = []
    for i in range(n_windows):
        seg = mono[i * win_samples:(i + 1) * win_samples]
        am = measure_am_depth(seg, trim=0.1)
        t_sec = i * win_dur + win_dur / 2
        print(f"    t={t_sec:.1f}s (SIM): AM = {am*100:.4f}%")
        results.append({"source": "sim", "time_s": f"{t_sec:.1f}", "am_pct": f"{am*100:.4f}"})
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="FM-1 AM noise investigation")
    parser.add_argument("--experiments", type=str, default="all",
                        help="Comma-separated: freq,level,algo,time,all,sim-only")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print plan without recording")
    args = parser.parse_args()

    exps = set(args.experiments.split(","))
    run_hw = "sim-only" not in exps
    run_sim = True  # always run SIM as control
    if "all" in exps:
        exps = {"freq", "level", "algo", "time"}

    print("=" * 60)
    print("FM-1 AM Noise Investigation")
    print("=" * 60)
    print(f"Experiments: {sorted(exps)}")
    print(f"Run HW: {run_hw}, Run SIM: {run_sim}")
    print(f"Output: {OUTPUT_DIR}/")
    print()

    if args.dry_run:
        print("Dry run — planned experiments:")
        if "freq" in exps:
            print(f"  A. Frequency sweep: {len(FREQ_SPECS)} points (500-10kHz)")
            print(f"     HW: ~{len(FREQ_SPECS) * 15}s, SIM: ~{len(FREQ_SPECS) * 2}s")
        if "level" in exps:
            print(f"  B. Output level: OL={OL_VALUES} at 8kHz")
        if "algo" in exps:
            print(f"  C. Algorithm: {[a for a, _ in ALGO_SPECS]}")
        if "time" in exps:
            print(f"  D. Time stability: 30s at 8kHz")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_rows = []
    time_rows = []

    # Setup HW if needed
    midi, audio_dev = None, None
    if run_hw:
        midi, audio_dev = setup_hw()

    try:
        # --- Experiment A: Frequency sweep ---
        if "freq" in exps:
            print(f"\n{'='*60}")
            print("A. Frequency Sweep (500-10kHz)")
            print(f"{'='*60}")
            if run_hw:
                print("  HW:")
                rows = experiment_freq_hw(midi, audio_dev)
                all_rows.extend(rows)
            if run_sim:
                print("  SIM:")
                rows = experiment_freq_sim()
                all_rows.extend(rows)

        # --- Experiment B: Output level ---
        if "level" in exps:
            print(f"\n{'='*60}")
            print("B. Output Level Dependency (8kHz)")
            print(f"{'='*60}")
            if run_hw:
                print("  HW:")
                rows = experiment_level_hw(midi, audio_dev)
                all_rows.extend(rows)
            if run_sim:
                print("  SIM:")
                rows = experiment_level_sim()
                all_rows.extend(rows)

        # --- Experiment C: Algorithm ---
        if "algo" in exps:
            print(f"\n{'='*60}")
            print("C. Algorithm Dependency (8kHz)")
            print(f"{'='*60}")
            if run_hw:
                print("  HW:")
                rows = experiment_algo_hw(midi, audio_dev)
                all_rows.extend(rows)
            if run_sim:
                print("  SIM:")
                rows = experiment_algo_sim()
                all_rows.extend(rows)

        # --- Experiment D: Time stability ---
        if "time" in exps:
            print(f"\n{'='*60}")
            print("D. Time Stability (30s at 8kHz)")
            print(f"{'='*60}")
            if run_hw:
                print("  HW:")
                rows = experiment_time_hw(midi, audio_dev)
                time_rows.extend(rows)
            if run_sim:
                print("  SIM:")
                rows = experiment_time_sim()
                time_rows.extend(rows)

    finally:
        if midi:
            kill_notes(midi)
            midi.close()

    # --- Save results ---
    if all_rows:
        csv_path = os.path.join(OUTPUT_DIR, "am_investigation.csv")
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=all_rows[0].keys())
            w.writeheader()
            w.writerows(all_rows)
        print(f"\nSaved {len(all_rows)} rows to {csv_path}")

    if time_rows:
        csv_path = os.path.join(OUTPUT_DIR, "am_time_stability.csv")
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=time_rows[0].keys())
            w.writeheader()
            w.writerows(time_rows)
        print(f"Saved {len(time_rows)} rows to {csv_path}")

    # --- Analysis ---
    print(f"\n{'='*60}")
    print("ANALYSIS")
    print(f"{'='*60}")

    if all_rows:
        hw_rows = [r for r in all_rows if r["source"] == "hw"]
        sim_rows = [r for r in all_rows if r["source"] == "sim"]

        if hw_rows and sim_rows:
            # Match by experiment condition
            print("\nHW vs SIM comparison:")
            print(f"  {'Condition':<30s} {'HW AM%':>10s} {'SIM AM%':>10s} {'Ratio':>10s}")
            print(f"  {'-'*60}")
            for h, s in zip(hw_rows, sim_rows):
                hw_am = float(h["am_pct"])
                sim_am = float(s["am_pct"])
                ratio = hw_am / sim_am if sim_am > 0 else float("inf")
                cond = f"target={h.get('target_hz','')} ol={h.get('ol','')} algo={h.get('algo','')}"
                print(f"  {cond:<30s} {hw_am:>10.4f} {sim_am:>10.4f} {ratio:>10.2f}")

    if time_rows:
        hw_time = [r for r in time_rows if r["source"] == "hw"]
        sim_time = [r for r in time_rows if r["source"] == "sim"]
        if hw_time:
            ams = [float(r["am_pct"]) for r in hw_time]
            print(f"\nTime stability (HW): mean={np.mean(ams):.4f}% std={np.std(ams):.4f}%")
        if sim_time:
            ams = [float(r["am_pct"]) for r in sim_time]
            print(f"Time stability (SIM): mean={np.mean(ams):.4f}% std={np.std(ams):.4f}%")


if __name__ == "__main__":
    main()
