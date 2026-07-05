"""Record FM-1 HW envelope shape experiments for direct SIM comparison.

Records specific parameter combinations that isolate attack, decay, and
release shapes. Each experiment is designed for direct comparison with
DX7Synth.render() output.

Usage:
  uv run python scripts/capture_shape_experiments.py
  uv run python scripts/capture_shape_experiments.py --midi-device "FM-1 Midi 4"

Experiments:
  1. attack_fast  — R1=99 L1=99 R2=0 L2=99  (0.5s, fast attack + sustain)
  2. attack_med   — R1=50 L1=99 R2=0 L2=99  (0.5s, medium attack + sustain)
  3. attack_lowlv — R1=99 L1=50 R2=0 L2=50  (0.5s, fast attack + low sustain)
  4. decay_r2_10  — R1=99 L1=99 R2=10 L2=0 R3=0 L3=0  (10s, full decay)
  5. decay_r2_50  — R1=99 L1=99 R2=50 L2=0 R3=0 L3=0  (5s, full decay)
  6. release_r4_71 — R1=99 L1=99 R2=0 L2=99 R4=71 (3s, note_off@1.0s)
  7. release_r4_50 — R1=99 L1=99 R2=0 L2=99 R4=50 (3s, note_off@1.0s)
  8. all          — Run all experiments
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

# Lazy HW imports
_AudioCapture = None
_find_fm1_audio = None
_MidiPort = None


def _init_hw():
    global _AudioCapture, _find_fm1_audio, _MidiPort
    if _AudioCapture is None:
        from vaver.audio.capture import AudioCapture as AC
        from vaver.audio.device import find_fm1_audio as ffa
        from vaver.midi.port import MidiPort as MP
        _AudioCapture = AC
        _find_fm1_audio = ffa
        _MidiPort = MP


SR = 44100
NOTE = 60
VELOCITY = 100
OUTPUT_DIR = "results/shape_experiments"

# OP6 base offset
_OP6 = 105
_P = {"r1": 0, "r2": 1, "r3": 2, "r4": 3,
      "l1": 4, "l2": 5, "l3": 6, "l4": 7, "ol": 16}


def _midi_retry(fn, *args, retries=3, **kwargs):
    for attempt in range(retries):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            if "MidiOut" in str(e) or "sendMessage" in str(e):
                if attempt < retries - 1:
                    time.sleep(0.5)
                    continue
            raise


def kill_notes(midi):
    _midi_retry(midi.send_pc, 0)
    time.sleep(0.8)
    _midi_retry(midi.send_pc, 127)
    time.sleep(2.5)


def sp(midi, offset, value, delay=0.30):
    _midi_retry(midi.send_dx7_param, _OP6 + offset, value)
    time.sleep(delay)


def send_params(midi, params):
    for offset, value in params.items():
        sp(midi, offset, value)


def record(midi, cap, duration, note_off_time=None):
    """Record audio. Returns int16 frames."""
    cap.start()
    time.sleep(0.05)
    _midi_retry(midi.send_note_on, NOTE, VELOCITY)

    if note_off_time is not None:
        time.sleep(note_off_time)
        _midi_retry(midi.send_note_off, NOTE)
        remaining = max(0, duration - note_off_time - 0.05)
        time.sleep(remaining)
    else:
        time.sleep(duration - 0.05)

    time.sleep(0.1)
    frames = cap.stop()
    try:
        _midi_retry(midi.send_note_off, NOTE)
    except Exception:
        pass
    return frames


def save_wav(cap, frames, filename):
    path = os.path.join(OUTPUT_DIR, filename)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    cap.save(path=path, frames=frames)
    return path


# ── Experiment definitions ──────────────────────────────────────────────────

EXPERIMENTS = {
    "attack_fast": {
        "desc": "R1=99 L1=99 fast attack + sustain",
        "params": {"r1": 99, "l1": 99, "r2": 0, "l2": 99, "ol": 99},
        "duration": 0.5,
        "note_off": None,
    },
    "attack_med": {
        "desc": "R1=50 L1=99 medium attack + sustain",
        "params": {"r1": 50, "l1": 99, "r2": 0, "l2": 99, "ol": 99},
        "duration": 1.0,
        "note_off": None,
    },
    "attack_lowlv": {
        "desc": "R1=99 L1=50 fast attack + low sustain",
        "params": {"r1": 99, "l1": 50, "r2": 0, "l2": 50, "ol": 99},
        "duration": 0.5,
        "note_off": None,
    },
    "decay_r2_10": {
        "desc": "R2=10 decay from peak to 0 (128 SINE value)",
        "params": {"r1": 99, "l1": 99, "r2": 10, "l2": 0,
                   "r3": 0, "l3": 0, "ol": 99},
        "duration": 10.0,
        "note_off": None,
    },
    "decay_r2_50": {
        "desc": "R2=50 faster decay from peak to 0",
        "params": {"r1": 99, "l1": 99, "r2": 50, "l2": 0,
                   "r3": 0, "l3": 0, "ol": 99},
        "duration": 4.0,
        "note_off": None,
    },
    "release_r4_71": {
        "desc": "R4=71 release from sustain (128 SINE value)",
        "params": {"r1": 99, "l1": 99, "r2": 0, "l2": 99,
                   "r4": 71, "ol": 99},
        "duration": 3.0,
        "note_off": 1.0,
    },
    "release_r4_50": {
        "desc": "R4=50 release from sustain",
        "params": {"r1": 99, "l1": 99, "r2": 0, "l2": 99,
                   "r4": 50, "ol": 99},
        "duration": 3.0,
        "note_off": 1.0,
    },
}


def run_experiment(midi, cap, name, cfg):
    """Run one experiment, save WAV, return path."""
    print(f"\n  [{name}] {cfg['desc']}")
    kill_notes(midi)
    send_params(midi, {_P[k]: v for k, v in cfg["params"].items()})
    frames = record(midi, cap, duration=cfg["duration"],
                    note_off_time=cfg.get("note_off"))
    path = save_wav(cap, frames, f"hw_{name}.wav")
    print(f"    Saved: {path}  ({len(frames)} samples)")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--midi-device", "-m", default=None)
    ap.add_argument("--audio-device", "-a", default=None, type=int)
    ap.add_argument("--experiment", choices=list(EXPERIMENTS.keys()) + ["all"],
                    default="all")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        for name, cfg in EXPERIMENTS.items():
            print(f"  {name}: {cfg['desc']} ({cfg['duration']}s)")
        return

    print("FM-1 Shape Experiments")
    print("=" * 60)
    _init_hw()

    audio_dev = args.audio_device
    if audio_dev is None:
        fm1_in, _ = _find_fm1_audio()
        if fm1_in:
            audio_dev = fm1_in.index
            print(f"Auto-detected FM1 audio: idx={audio_dev}")
        else:
            print("WARNING: no FM-1 audio, using default")

    cap = _AudioCapture(device_index=audio_dev, sample_rate=SR,
                        channels=2, dtype="int16")

    with _MidiPort(channel=1) as midi:
        midi.open_output(args.midi_device)

        exps = list(EXPERIMENTS.items()) if args.experiment == "all" \
            else [(args.experiment, EXPERIMENTS[args.experiment])]

        for name, cfg in exps:
            run_experiment(midi, cap, name, cfg)

    print(f"\nDone. All files in {OUTPUT_DIR}/")
    print("To render SIM equivalents:")
    print("  uv run python scripts/render_shape_experiments.py")


if __name__ == "__main__":
    main()
