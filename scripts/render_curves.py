"""Render curve comparison WAV files for listening tests.

Measures the 4 L/R Curve types (-LN, -EX, +LN, +EX) by rendering
C3 and C5 notes with different R Curve settings on OP6.

Configuration:
  - Voice: 128 SINE.yaml
  - OP6 (screen OP6, DX7 OP1): OutLevel=50 or 99, RDepth=30, RCurve=0/1/2/3
  - BreakPoint=A-1 (ensures C3/C5 are in the R-side region)
  - RateScale=0 (excludes note-dependent timing variation)
  - Envelope: R1=50, L1=99, R2=99, L2=0, R3=0, L3=0, R4=0, L4=0
    (clear attack peak visible in waveform)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from vaver.test.sysex_params import load_yaml_voice, DX7Synth, _OP_BASE, _scale_outlevel


def render_curves(out_level: int, r_depth: int, out_dir: str,
                  r1: int = 50, l1: int = 99, r2: int = 99, l2: int = 0,
                  r3: int = 0, l3: int = 0, r4: int = 0, l4: int = 0) -> None:
    """Render 8 WAV files for a given OutLevel setting."""
    os.makedirs(out_dir, exist_ok=True)

    curve_names = ["nLN", "nEX", "pLN", "pEX"]
    curve_values = [0, 1, 2, 3]
    notes = [
        ("C3", 48),
        ("C5", 72),
    ]

    for curve_name, curve_val in zip(curve_names, curve_values):
        for note_name, midinote in notes:
            voice = load_yaml_voice(os.path.join(os.path.dirname(__file__), "..", "128 SINE.yaml"))

            # Modify OP6 (screen OP6 = DX7 OP1, base=105)
            dx7_op1_base = _OP_BASE[1]  # = 105
            voice[dx7_op1_base + 0] = r1
            voice[dx7_op1_base + 4] = l1
            voice[dx7_op1_base + 1] = r2
            voice[dx7_op1_base + 5] = l2
            voice[dx7_op1_base + 2] = r3
            voice[dx7_op1_base + 6] = l3
            voice[dx7_op1_base + 3] = r4
            voice[dx7_op1_base + 7] = l4
            voice[dx7_op1_base + 16] = out_level & 0x7F  # Out Level
            voice[dx7_op1_base + 10] = r_depth & 0x7F    # R Depth
            voice[dx7_op1_base + 12] = curve_val & 0x03  # R Curve
            voice[dx7_op1_base + 11] = 0 & 0x03          # L Curve
            voice[dx7_op1_base + 20] = 0 & 0x07          # RateScale

            synth = DX7Synth(voice)
            audio = synth.render(
                midinote=midinote,
                velocity=100,
                duration=2.0,
                sr=44100,
                output_gain=0.08,
                note_off_time=0.7,
            )

            stereo = np.column_stack([audio, audio]).astype(np.float32)
            filename = f"{curve_name}_{note_name}.wav"
            filepath = os.path.join(out_dir, filename)

            import wave
            with wave.open(filepath, "w") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(4)
                wf.setframerate(44100)
                wf.writeframes(stereo.tobytes())

            peak = float(np.max(np.abs(audio)))
            rms = float(np.sqrt(np.mean(audio ** 2)))
            print(f"  {filename}: peak={peak:.4f} rms={rms:.4f}")


if __name__ == "__main__":
    base_dir = os.path.join(os.path.dirname(__file__), "..", "results", "curves")
    base_dir = os.path.normpath(base_dir)

    print("=== OutLevel=50, RDepth=30 ===")
    render_curves(out_level=50, r_depth=30, out_dir=os.path.join(base_dir, "ol50_rd30"),
                  r1=50, l1=99, r2=99, l2=0, r3=0, l3=0, r4=0, l4=0)

    print("\n=== OutLevel=99, RDepth=30 ===")
    render_curves(out_level=99, r_depth=30, out_dir=os.path.join(base_dir, "ol99_rd30"),
                  r1=50, l1=99, r2=99, l2=0, r3=0, l3=0, r4=0, l4=0)

    print(f"\nDone. Files saved to {base_dir}/")
