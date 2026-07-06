"""Export HW vs SIM comparison samples for manual review.

Generates multiple variants of the 128 SINE preset with different EG
settings so that each ADSR phase is clearly visible.  Records the
hardware output and renders the simulator equivalent, saving both as
WAV files.

Usage:
    uv run python scripts/export_samples.py
    uv run python scripts/export_samples.py --configs attack,decay1
    uv run python scripts/export_samples.py --note-off 2.0
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import sys
import time

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from vaver.audio.capture import AudioCapture
from vaver.audio.device import find_fm1_audio
from vaver.midi.port import MidiPort
from vaver.test.sysex_params import DX7Synth, load_yaml_voice, yaml_to_voice

# ── Constants ────────────────────────────────────────────────────────────────

SR = 44100
NOTE = 60        # C4
VELOCITY = 100
NOTE_OFF_TIME = 1.5   # seconds after note-on
DURATION = 4.0         # total recording duration (seconds)

OUTPUT_DIR = "results/compare_samples"
BASE_YAML = os.path.join(os.path.dirname(__file__), "..", "128 SINE.yaml")

OP6_BASE = 105  # DX7 param base for screen OP1 (= OP6 in DX7 numbering)

# Recording durations per configuration
REC_DURATIONS = {
    "attack_slow": 8.0,
    "decay1_show": 5.0,
    "decay2_show": 5.0,
    "release_show": 6.0,
    "full_adsr": 4.0,
    "fast_attack": 3.0,
}

# ── Configurations ──────────────────────────────────────────────────────────
# Each config overrides OP6 EG parameters relative to the base 128 SINE.
# Base 128 SINE OP6: R1=99, R2=10, R3=27, R4=71, L1=99, L2=88, L3=0, L4=0, OL=99

CONFIGS = {
    "attack_slow": {
        "desc": "Slow attack (R1=25, L1=99, R2=0, L2=99) — clear attack ramp, no decay",
        "note_off_time": 3.0,
        "duration": 6.0,
        "op6": {"Rate 1": 25, "Level 1": 99, "Rate 2": 0, "Level 2": 99, "Rate 3": 0, "Level 3": 99, "Rate 4": 0, "Level 4": 99},
    },
    "attack_instant": {
        "desc": "Instant attack (R1=99, L1=99, R2=0, L2=99) — R1=99 overshoot settling",
        "note_off_time": 3.0,
        "duration": 6.0,
        "op6": {"Rate 1": 99, "Level 1": 99, "Rate 2": 0, "Level 2": 99, "Rate 3": 0, "Level 3": 99, "Rate 4": 0, "Level 4": 99},
    },
    "no_attack": {
        "desc": "No attack (R1=0, L1=99, R2=0, L2=99) — direct jump to peak",
        "note_off_time": 3.0,
        "duration": 6.0,
        "op6": {"Rate 1": 0, "Level 1": 99, "Rate 2": 0, "Level 2": 99, "Rate 3": 0, "Level 3": 99, "Rate 4": 0, "Level 4": 99},
    },
    "decay1_show": {
        "desc": "Decay1 visible (R1=40, R2=30, L2=50, R3=0, L3=50) — fast attack, then decay1 to sustain",
        "note_off_time": 2.5,
        "duration": 4.0,
        "op6": {"Rate 1": 40, "Level 1": 99, "Rate 2": 30, "Level 2": 50, "Rate 3": 0, "Level 3": 50, "Rate 4": 0, "Level 4": 50},
    },
    "decay2_show": {
        "desc": "Decay2 visible (R1=40, R2=0, L2=99, R3=35, L3=30) — fast attack, hold, then decay2",
        "note_off_time": 2.5,
        "duration": 4.0,
        "op6": {"Rate 1": 40, "Level 1": 99, "Rate 2": 0, "Level 2": 99, "Rate 3": 35, "Level 3": 30, "Rate 4": 0, "Level 4": 30},
    },
    "release_show": {
        "desc": "Release visible (R1=40, R2=0, L2=99, R3=0, L3=99, R4=35, L4=0) — fast attack, long sustain, then release",
        "note_off_time": 2.0,
        "duration": 5.0,
        "op6": {"Rate 1": 40, "Level 1": 99, "Rate 2": 0, "Level 2": 99, "Rate 3": 0, "Level 3": 99, "Rate 4": 35, "Level 4": 0},
    },
    "release_slow_to_zero": {
        "desc": "Slow release to zero (R1=40, R2=0, L2=99, R3=0, L3=99, R4=20, L4=0) — L=0 special behavior",
        "note_off_time": 2.0,
        "duration": 6.0,
        "op6": {"Rate 1": 40, "Level 1": 99, "Rate 2": 0, "Level 2": 99, "Rate 3": 0, "Level 3": 99, "Rate 4": 20, "Level 4": 0},
    },
    "release_fast": {
        "desc": "Fast release (R1=40, R2=0, L2=99, R3=0, L3=99, R4=71, L4=0) — R4=71 T10=29ms",
        "note_off_time": 2.0,
        "duration": 5.0,
        "op6": {"Rate 1": 40, "Level 1": 99, "Rate 2": 0, "Level 2": 99, "Rate 3": 0, "Level 3": 99, "Rate 4": 71, "Level 4": 0},
    },
    "r2_l2_low": {
        "desc": "R2=20 L2=25 — low level decay1 (R2 L2 dependency)",
        "note_off_time": 2.5,
        "duration": 5.0,
        "op6": {"Rate 1": 40, "Level 1": 99, "Rate 2": 20, "Level 2": 25, "Rate 3": 0, "Level 3": 25, "Rate 4": 0, "Level 4": 25},
    },
    "r2_l2_high": {
        "desc": "R2=20 L2=75 — high level decay1 (R2 L2 dependency)",
        "note_off_time": 2.5,
        "duration": 5.0,
        "op6": {"Rate 1": 40, "Level 1": 99, "Rate 2": 20, "Level 2": 75, "Rate 3": 0, "Level 3": 75, "Rate 4": 0, "Level 4": 75},
    },
    "full_adsr": {
        "desc": "Full ADSR (R1=30, L1=99, R2=40, L2=70, R3=30, L3=50, R4=40, L4=0)",
        "note_off_time": 2.0,
        "duration": 4.5,
        "op6": {"Rate 1": 30, "Level 1": 99, "Rate 2": 40, "Level 2": 70, "Rate 3": 30, "Level 3": 50, "Rate 4": 40, "Level 4": 0},
    },
    "fast_attack": {
        "desc": "Fast attack + decay (R1=70, R2=50, L2=50, R3=50, L3=25) — quick but visible",
        "note_off_time": 1.5,
        "duration": 3.5,
        "op6": {"Rate 1": 70, "Level 1": 99, "Rate 2": 50, "Level 2": 50, "Rate 3": 50, "Level 3": 25, "Rate 4": 0, "Level 4": 25},
    },
}


def _config_to_filename(cfg: dict) -> str:
    """Generate filename from EG parameters."""
    op = cfg["op6"]
    parts = [
        f"R1={op.get('Rate 1', 0)}",
        f"L1={op.get('Level 1', 0)}",
        f"R2={op.get('Rate 2', 0)}",
        f"L2={op.get('Level 2', 0)}",
        f"R3={op.get('Rate 3', 0)}",
        f"L3={op.get('Level 3', 0)}",
        f"R4={op.get('Rate 4', 0)}",
        f"L4={op.get('Level 4', 0)}",
    ]
    return "_".join(parts)


# ── YAML helpers ─────────────────────────────────────────────────────────────

def load_base_voice() -> dict:
    with open(BASE_YAML, "r") as fh:
        data = yaml.safe_load(fh)
    return data


def apply_overrides(base: dict, op_key: str, overrides: dict) -> dict:
    """Deep-copy base and apply parameter overrides to one operator."""
    out = copy.deepcopy(base)
    op = out[op_key]
    for k, v in overrides.items():
        op[k] = v
    return out


def save_temp_yaml(voice: dict, name: str) -> str:
    os.makedirs("tmp", exist_ok=True)
    path = os.path.join("tmp", f"{name}.yaml")
    with open(path, "w") as fh:
        yaml.dump(voice, fh, default_flow_style=False, sort_keys=False)
    return path


# ── MIDI helpers ─────────────────────────────────────────────────────────────

_OP6_OFFSETS = {
    "Rate 1": 0, "Rate 2": 1, "Rate 3": 2, "Rate 4": 3,
    "Level 1": 4, "Level 2": 5, "Level 3": 6, "Level 4": 7,
    "BreakPoint": 8, "L Depth": 9, "R Depth": 10,
    "L Curve": 11, "R Curve": 12, "Detune": 13,
    "A ModSense": 14, "KeyVelocity": 15, "Out Level": 16,
    "OscMode": 17, "FreqCoarse": 18, "FreqFine": 19, "RateScale": 20,
}


def midi_retry(fn, *args, retries=5, **kwargs):
    for attempt in range(retries):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            msg = str(e)
            if "MidiOut" in msg or "sendMessage" in msg or "SystemError" in msg:
                if attempt < retries - 1:
                    time.sleep(1.0 * (attempt + 1))
                    continue
            raise


def send_dx7_params(midi, op_base, eg_params, delay=0.35):
    """Send EG parameter overrides for one operator."""
    for name, value in eg_params.items():
        offset = _OP6_OFFSETS[name]
        midi_retry(midi.send_dx7_param, op_base + offset, value)
        time.sleep(delay)


def kill_notes(midi):
    try:
        midi_retry(midi.send_pc, 0)
    except Exception:
        time.sleep(0.5)
    time.sleep(1.0)
    try:
        midi_retry(midi.send_pc, 127)
    except Exception:
        time.sleep(0.5)
    time.sleep(3.0)


def send_note_on(midi, note=NOTE, vel=VELOCITY):
    midi_retry(midi.send_note_on, note, vel)


def send_note_off(midi, note=NOTE):
    try:
        midi_retry(midi.send_note_off, note)
    except Exception:
        pass


# ── Audio ────────────────────────────────────────────────────────────────────

def to_mono_f64(frames):
    mono = frames.astype(np.float64).mean(axis=1)
    return mono / 32768.0


def rms_envelope(mono, window_ms=1.0, sr=SR):
    win = max(1, int(window_ms / 1000 * sr))
    if win % 2 == 0:
        win += 1
    padded = np.pad(np.abs(mono), win // 2, mode="reflect")
    squared = padded ** 2
    kernel = np.ones(win) / win
    return np.sqrt(np.convolve(squared, kernel, mode="valid"))


def stereo_to_mono_int16(frames):
    """Mix stereo int16 frames to mono int16 by averaging channels."""
    mono_f64 = frames.astype(np.float64).mean(axis=1)
    return np.clip(mono_f64, -32768, 32767).astype(np.int16)


def record_hw(midi, cap, duration, note_off_time):
    cap.start()
    time.sleep(0.05)
    send_note_on(midi)

    if note_off_time is not None and note_off_time < duration:
        time.sleep(note_off_time)
        send_note_off(midi)
        time.sleep(max(0, duration - note_off_time - 0.05))
    else:
        time.sleep(duration - 0.05)

    time.sleep(0.1)
    frames = cap.stop()
    send_note_off(midi)
    return frames


def save_wav(path, audio_int16):
    from scipy.io import wavfile
    os.makedirs(os.path.dirname(path), exist_ok=True)
    wavfile.write(path, SR, audio_int16)


# ── Simulator ───────────────────────────────────────────────────────────────

def render_sim_wav(yaml_path, duration, note_off_time, scale=1.0):
    voice = load_yaml_voice(yaml_path)
    synth = DX7Synth(voice)
    audio = synth.render(NOTE, VELOCITY, duration=duration, sr=SR,
                         output_gain=1.0, note_off_time=note_off_time)
    peak = float(np.max(np.abs(audio)))
    scaled = audio * scale * 32767
    return scaled.astype(np.int16), peak


# ── Main ─────────────────────────────────────────────────────────────────────

def run():
    ap = argparse.ArgumentParser(description="Export HW vs SIM comparison samples")
    ap.add_argument("--configs", default=None,
                    help="Comma-separated config names (default: all)")
    ap.add_argument("--note-off", type=float, default=None,
                    help="Override note_off_time (seconds)")
    ap.add_argument("--duration", type=float, default=None,
                    help="Override total duration (seconds)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    configs = CONFIGS
    if args.configs:
        selected = {k.strip(): v for k, v in CONFIGS.items()
                    if k.strip() in [x.strip() for x in args.configs.split(",")]}
        if not selected:
            print(f"No matching configs. Available: {list(CONFIGS.keys())}")
            return
        configs = selected

    if args.dry_run:
        print("Dry-run mode — no hardware interaction")
        for name, cfg in configs.items():
            print(f"\n{name}: {cfg['desc']}")
            print(f"  OP6 overrides: {cfg['op6']}")
            print(f"  note_off={cfg['note_off_time']}s, duration={cfg['duration']}s")
        return

    # ── Init hardware ──────────────────────────────────────────────────────
    print("Initializing hardware...")
    midi = MidiPort()

    # MIDI output
    fm1_midi_ports = midi.find_fm1_ports()
    midi_out_name = None
    if fm1_midi_ports["outputs"]:
        midi_out_name = fm1_midi_ports["outputs"][0]
    midi.open_output(midi_out_name)
    print(f"  MIDI out: {midi._output.name if midi._output else 'None'}")

    # Audio input
    fm1_in, _ = find_fm1_audio()
    cap = AudioCapture(device_index=fm1_in.index if fm1_in else None,
                       sample_rate=SR, channels=2, dtype="int16")
    if fm1_in:
        print(f"  Audio in: idx={fm1_in.index} '{fm1_in.name}'")
    else:
        print("  WARNING: No FM-1 audio detected")

    # ── Load base voice ────────────────────────────────────────────────────
    base = load_base_voice()

    for name, cfg in configs.items():
        print(f"\n{'='*60}")
        print(f"Config: {name}")
        print(f"  {cfg['desc']}")
        print(f"{'='*60}")

        # Apply overrides to OP6
        voice = apply_overrides(base, "OP6", cfg["op6"])
        fname = _config_to_filename(cfg)
        yaml_path = save_temp_yaml(voice, fname)
        print(f"  Saved: {yaml_path}")

        nof = args.note_off if args.note_off is not None else cfg["note_off_time"]
        dur = args.duration if args.duration is not None else cfg["duration"]

        # ── HW recording ──────────────────────────────────────────────────
        print(f"  Recording HW ({dur}s, note_off={nof}s)...")
        kill_notes(midi)
        send_dx7_params(midi, OP6_BASE, cfg["op6"])
        hw_frames = record_hw(midi, cap, dur, nof)
        hw_mono = to_mono_f64(hw_frames)
        hw_peak = float(np.max(np.abs(hw_mono)))
        
        # Mix stereo to mono for saved file (easy human comparison)
        hw_frames_mono = stereo_to_mono_int16(hw_frames)
        hw_path = os.path.join(OUTPUT_DIR, f"{fname}_hw.wav")
        save_wav(hw_path, hw_frames_mono)
        print(f"  Saved HW: {hw_path}  peak={hw_peak:.6f}")

        # ── SIM rendering ─────────────────────────────────────────────────
        print(f"  Rendering SIM...")
        sim_int16_raw, sim_peak = render_sim_wav(yaml_path, dur, nof, scale=1.0)
        scale = hw_peak / max(sim_peak, 1e-10)
        sim_int16, _ = render_sim_wav(yaml_path, dur, nof, scale=scale)
        sim_path = os.path.join(OUTPUT_DIR, f"{fname}_sim.wav")
        save_wav(sim_path, sim_int16)
        print(f"  Saved SIM: {sim_path}  peak={sim_peak:.6f}  scale={scale:.2f}")

        # ── Quick comparison ──────────────────────────────────────────────
        hw_env = rms_envelope(hw_mono, window_ms=5.0)
        sim_mono = sim_int16.astype(np.float64) / 32768.0
        sim_env = rms_envelope(sim_mono, window_ms=5.0)

        def find_onset(env):
            noise_seg = env[:int(0.05 * SR)]
            noise_floor = float(np.percentile(noise_seg, 95)) if len(noise_seg) > 0 else 1e-8
            threshold = noise_floor * 20
            above = np.where(env > threshold)[0]
            return int(above[0]) if len(above) > 0 else 0

        hw_onset = find_onset(hw_env)
        sim_onset = find_onset(sim_env)
        hw_pk = float(np.max(hw_env[hw_onset:hw_onset + int(0.3 * SR)]))
        sim_pk = float(np.max(sim_env[sim_onset:sim_onset + int(0.3 * SR)]))

        print(f"\n  {'t_ms':>6}  {'HW':>8}  {'SIM':>8}  {'diff':>8}")
        for t_ms in [0, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 1500, 2000]:
            hw_idx = hw_onset + int(t_ms / 1000 * SR)
            sim_idx = sim_onset + int(t_ms / 1000 * SR)
            hw_val = hw_env[hw_idx] / max(hw_pk, 1e-10) if hw_idx < len(hw_env) else 0.0
            sim_val = sim_env[sim_idx] / max(sim_pk, 1e-10) if sim_idx < len(sim_env) else 0.0
            diff = hw_val - sim_val
            if abs(hw_val) > 1e-6 or abs(sim_val) > 1e-6:
                print(f"  {t_ms:5d}   {hw_val:+.4f}   {sim_val:+.4f}   {diff:+.4f}")

    # ── Cleanup ────────────────────────────────────────────────────────────
    if hasattr(cap, 'close') and callable(cap.close):
        cap.close()
    if midi._output is not None:
        midi._output.close()
    if midi._input is not None:
        midi._input.close()
    print(f"\nAll samples saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    run()
