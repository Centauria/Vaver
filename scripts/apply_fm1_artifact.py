"""Apply FM-1 hardware artifacts to flat-envelope DX7Synth renders.

Usage:
    uv run python scripts/apply_fm1_artifact.py
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from scipy.io import wavfile
from scipy.signal import hilbert
from vaver.test.sysex_params import DX7Synth, load_yaml_voice

SR = 44100
GT_PATH = "results/eg_calibration/gt_template_8khz_100hz.npy"
OUTPUT_DIR = "results/eg_calibration"


def load_gain_template():
    return np.load(GT_PATH)


def interpolate_gain(gain_100hz, duration_s, sr=SR):
    n_100hz = len(gain_100hz)
    t_100hz = np.arange(n_100hz) / 100.0
    n_out = int(duration_s * sr)
    t_out = np.arange(n_out) / sr
    return np.interp(t_out, t_100hz, gain_100hz)


def make_flat_envelope_voice(base_voice, op_base, fc, ff):
    """Create a voice with flat sustain (no decay, no release) for steady-state test.

    op_base: DX7 param offset for the operator (OP6 = 105, OP1 = 0, etc.)
    """
    v = bytearray(base_voice)
    # Flat envelope: R1=99, L1=99 (instant attack to max)
    # R2=0, L2=99 (no decay1)
    # R3=0, L3=99 (no decay2)
    # R4=0, L4=0  (no release — hold forever until note_off forces it)
    # Actually, for truly flat: L4 should match L3 for release to work
    offsets = {0: 99, 1: 0, 2: 0, 3: 0, 4: 99, 5: 99, 6: 99, 7: 99,
               16: 99, 18: fc, 19: ff}
    for off, val in offsets.items():
        v[op_base + off] = val
    return v


def apply_fm1_artifacts(audio, gain_100hz, carrier_freq_hz, sr=SR):
    n = len(audio)
    dur = n / sr

    gain = interpolate_gain(gain_100hz, dur, sr)
    scale = (carrier_freq_hz / 8000.0) ** 2.347
    am_mod = 1.0 + (gain - 1.0) * scale
    audio = audio * am_mod

    # g(t) already captures all AM components (block processing + LUT quantization
    # + all other sources). No separate LUT/FM layers needed.

    return audio


def measure_am(audio, sr=SR):
    """Measure Hilbert AM on full sustain (skip first 0.3s attack)."""
    i0 = int(0.3 * sr)
    seg = audio[i0:]
    seg -= seg.mean()
    env = np.abs(hilbert(seg))
    return np.std(env) / np.mean(env) * 100


def main():
    print("=" * 60)
    print("FM-1 Artifact Application")
    print("=" * 60)

    g0 = load_gain_template()

    # Build flat-envelope test voices from 128 SINE base
    base = load_yaml_voice("128 SINE.yaml")
    OP6 = 105

    # Test: three carrier frequencies, flat envelope
    for label, note, fc, ff, expected in [
        ("8 kHz", 50, 30, 83, 8060),
        ("2 kHz", 49, 13, 11, 2000),
        ("500 Hz", 48, 2, 91, 500),
    ]:
        voice = make_flat_envelope_voice(base, OP6, fc, ff)
        synth = DX7Synth(voice)

        clean = synth.render(midinote=note, velocity=100, duration=2.0,
                             output_gain=0.08, note_off_time=None)
        artifact = apply_fm1_artifacts(clean.copy(), g0, expected)

        am_c = measure_am(clean)
        am_a = measure_am(artifact)
        am_exp = 5.34 * (expected / 8000) ** 2.347

        print(f"  {label:>6s} (~{expected:.0f} Hz): "
              f"clean={am_c:.3f}%  artifact={am_a:.3f}%  expected={am_exp:.3f}%")

        tag = label.split()[0]
        wavfile.write(f"{OUTPUT_DIR}/clean_{tag}khz.wav", SR,
                      (clean * 32767).astype(np.int16))
        wavfile.write(f"{OUTPUT_DIR}/artifact_{tag}khz.wav", SR,
                      (artifact * 32767).astype(np.int16))

    # Multi-OP: 001 PIANO 1, C4
    print(f"\n--- 001 PIANO 1, C4 ---")
    piano = load_yaml_voice("001 PIANO 1.yaml")
    synth = DX7Synth(piano)
    clean = synth.render(midinote=60, velocity=100, duration=3.0,
                         output_gain=0.3, note_off_time=2.0)
    carrier = 261.63
    artifact = apply_fm1_artifacts(clean.copy(), g0, carrier)

    # For piano, measure during sustain (t=0.3 to t=note_off)
    i0, i1 = int(0.3 * SR), int(2.0 * SR)
    seg_c = clean[i0:i1]; seg_c -= seg_c.mean()
    seg_a = artifact[i0:i1]; seg_a -= seg_a.mean()
    am_c = np.std(np.abs(hilbert(seg_c))) / np.mean(np.abs(hilbert(seg_c))) * 100
    am_a = np.std(np.abs(hilbert(seg_a))) / np.mean(np.abs(hilbert(seg_a))) * 100
    am_exp = 5.34 * (carrier / 8000) ** 2.347

    print(f"  Piano C4 ({carrier:.0f} Hz): "
          f"clean={am_c:.3f}%  artifact={am_a:.3f}%  expected={am_exp:.3f}%")
    wavfile.write(f"{OUTPUT_DIR}/clean_piano.wav", SR,
                  (clean * 32767).astype(np.int16))
    wavfile.write(f"{OUTPUT_DIR}/artifact_piano.wav", SR,
                  (artifact * 32767).astype(np.int16))

    # Generate comparison spectrogram data for envelope spectra
    print(f"\n--- Envelope spectrum summary ---")
    for label, wav_tag in [("8kHz", "8khz"), ("Piano C4", "piano")]:
        for variant in ["clean", "artifact"]:
            path = f"{OUTPUT_DIR}/{variant}_{wav_tag}.wav"
            _, data = wavfile.read(path)
            mono = data.astype(np.float64)
            if mono.ndim > 1: mono = mono.mean(axis=1)
            mono /= 32768.0; mono -= mono.mean()
            i0 = int(0.3 * SR)
            env = np.abs(hilbert(mono[i0:]))
            am = np.std(env) / np.mean(env) * 100
            print(f"  {label:>8s} {variant:>8s}: AM={am:.3f}%")

    print(f"\nDone. Output in {OUTPUT_DIR}/")
    print("To compare, listen to:")
    print("  clean_8khz.wav vs artifact_8khz.wav")
    print("  clean_piano.wav vs artifact_piano.wav")


if __name__ == "__main__":
    main()
