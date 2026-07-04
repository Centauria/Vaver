"""Record hardware curve comparison audio from FM-1.

For each curve type (-LN, -EX, +LN, +EX) and note (C3, C5):
  1. Load preset 128 SINE via PC#127
  2. Modify OP6 params (OutLevel, RDepth, RCurve)
  3. Record hardware audio while playing the note
  4. Save WAV to results/curves/hw_ol{ol}_rd{rd}/

Usage:
  uv run python scripts/record_curves_hw.py
  uv run python scripts/record_curves_hw.py --out-level 99 --r-depth 30
"""
import os
import sys
import time
import argparse
import wave

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from vaver.midi.port import MidiPort
from vaver.audio.capture import AudioCapture
from vaver.audio.device import find_fm1_audio
from vaver.test.sysex_params import load_yaml_voice, _OP_BASE


def kill_notes(midi: MidiPort, pause: float = 0.3) -> None:
    midi.send_pc(0)
    time.sleep(pause)
    midi.send_pc(127)
    time.sleep(2.0)


def record_note(
    midi: MidiPort,
    capture: AudioCapture,
    note: int,
    velocity: int,
    note_off_time: float,
    total_duration: float,
) -> np.ndarray:
    """Record a single note with attack + sustain + release."""
    capture.start()
    time.sleep(0.05)
    midi.send_note_on(note, velocity)

    note_off_triggered = False
    start = time.time()
    while True:
        elapsed = time.time() - start
        if not note_off_triggered and note_off_time is not None and elapsed >= note_off_time:
            midi.send_note_off(note)
            note_off_triggered = True
        if elapsed >= total_duration:
            break
        time.sleep(0.01)

    if not note_off_triggered:
        midi.send_note_off(note)

    time.sleep(0.1)
    frames = capture.stop()
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description="Record FM-1 hardware curve test audio")
    parser.add_argument("--out-level", type=int, default=50, help="OP6 Out Level (0-99)")
    parser.add_argument("--r-depth", type=int, default=30, help="OP6 R Depth (0-99)")
    parser.add_argument("--midi-device", "-m", default=None)
    parser.add_argument("--audio-device", "-a", default=None, type=int)
    parser.add_argument("--sr", type=int, default=44100)
    parser.add_argument("--duration", type=float, default=2.5)
    parser.add_argument("--note-off-time", type=float, default=0.7)
    parser.add_argument("--r1", type=int, default=50, help="OP6 Rate 1 (0-99)")
    parser.add_argument("--l1", type=int, default=99, help="OP6 Level 1 (0-99)")
    parser.add_argument("--r2", type=int, default=99, help="OP6 Rate 2 (0-99)")
    parser.add_argument("--l2", type=int, default=0, help="OP6 Level 2 (0-99)")
    parser.add_argument("--r3", type=int, default=0, help="OP6 Rate 3 (0-99)")
    parser.add_argument("--l3", type=int, default=0, help="OP6 Level 3 (0-99)")
    parser.add_argument("--r4", type=int, default=0, help="OP6 Rate 4 (0-99)")
    parser.add_argument("--l4", type=int, default=0, help="OP6 Level 4 (0-99)")
    args = parser.parse_args()

    curve_names = ["nLN", "nEX", "pLN", "pEX"]
    curve_values = [0, 1, 2, 3]
    notes = [("C3", 48), ("C5", 72)]

    yaml_path = os.path.join(os.path.dirname(__file__), "..", "128 SINE.yaml")
    yaml_path = os.path.normpath(yaml_path)

    out_dir = os.path.join(
        os.path.dirname(__file__), "..", "results", "curves",
        f"hw_ol{args.out_level}_rd{args.r_depth}"
    )
    os.makedirs(out_dir, exist_ok=True)

    audio_dev = args.audio_device
    if audio_dev is None:
        fm1_audio_in, _ = find_fm1_audio()
        if fm1_audio_in:
            audio_dev = fm1_audio_in.index
            print(f"Auto-detected FM1 audio input: idx={audio_dev}")
        else:
            print("WARNING: No FM1 audio found, using default device")

    capture = AudioCapture(
        device_index=audio_dev,
        sample_rate=args.sr,
        channels=2,
        dtype="int16",
    )

    with MidiPort(channel=1) as midi:
        midi.open_output(args.midi_device)

        for curve_name, curve_val in zip(curve_names, curve_values):
            for note_name, midinote in notes:
                filename = f"{curve_name}_{note_name}.wav"
                filepath = os.path.join(out_dir, filename)

                print(f"\n--- Recording {filename} ---")

                kill_notes(midi, pause=0.5)

                voice = load_yaml_voice(yaml_path)
                dx7_op1_base = _OP_BASE[1]  # OP6 = screen OP6 = DX7 OP1
                base = dx7_op1_base

                # Envelope params (make attack visible: slow rise, fast decay to silence)
                midi.send_dx7_param(base + 0, args.r1)   # R1
                time.sleep(0.35)
                midi.send_dx7_param(base + 4, args.l1)   # L1
                time.sleep(0.35)
                midi.send_dx7_param(base + 1, args.r2)   # R2
                time.sleep(0.35)
                midi.send_dx7_param(base + 5, args.l2)   # L2
                time.sleep(0.35)
                midi.send_dx7_param(base + 2, args.r3)   # R3
                time.sleep(0.35)
                midi.send_dx7_param(base + 6, args.l3)   # L3
                time.sleep(0.35)
                midi.send_dx7_param(base + 3, args.r4)   # R4
                time.sleep(0.35)
                midi.send_dx7_param(base + 7, args.l4)   # L4
                time.sleep(0.35)

                # Level scaling params
                midi.send_dx7_param(base + 16, args.out_level)  # Out Level
                time.sleep(0.35)
                midi.send_dx7_param(base + 10, args.r_depth)    # R Depth
                time.sleep(0.35)
                midi.send_dx7_param(base + 12, curve_val)       # R Curve
                time.sleep(0.35)
                midi.send_dx7_param(base + 11, 0)               # L Curve
                time.sleep(0.35)
                midi.send_dx7_param(base + 20, 0)               # RateScale
                time.sleep(0.5)

                print(f"  Env: R1={args.r1} L1={args.l1} R2={args.r2} L2={args.l2} "
                      f"R3={args.r3} L3={args.l3} R4={args.r4} L4={args.l4}")
                print(f"  Level: OL={args.out_level} RD={args.r_depth} RCurve={curve_val}")
                print(f"  Recording {args.duration}s...")

                frames = record_note(
                    midi, capture,
                    note=midinote, velocity=100,
                    note_off_time=args.note_off_time,
                    total_duration=args.duration,
                )

                capture.save(path=filepath, frames=frames)
                peak = float(np.max(np.abs(frames))) if frames.size > 0 else 0.0
                print(f"  Saved: {filepath}  peak={peak:.0f}")

    print(f"\nDone. Files in {out_dir}/")


if __name__ == "__main__":
    main()
