"""Quick SIM analysis — renders SIM for each validate config and compares with saved HW WAVs.

Usage:
  uv run python scripts/sim_analyze.py
"""
import os
import sys
import numpy as np
from scipy.io import wavfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from vaver.test.sysex_params import DX7Synth, load_yaml_voice

SR = 44100
COMPARE_DIR = os.path.join("results", "compare_samples")
VALIDATE_CONFIGS = {
    "attack_slow": {"op6": {"Rate 1": 25, "Rate 2": 0, "Level 2": 99, "Rate 3": 0, "Level 3": 99, "Rate 4": 0, "Level 4": 99}, "note_off_time": 3.0, "duration": 6.0},
    "attack_instant": {"op6": {"Rate 1": 99, "Level 1": 99, "Rate 2": 0, "Level 2": 99, "Rate 3": 0, "Level 3": 99, "Rate 4": 0, "Level 4": 99}, "note_off_time": 3.0, "duration": 6.0},
    "no_attack": {"op6": {"Rate 1": 0, "Level 1": 99, "Rate 2": 0, "Level 2": 99, "Rate 3": 0, "Level 3": 99, "Rate 4": 0, "Level 4": 99}, "note_off_time": 3.0, "duration": 6.0},
    "decay1_show": {"op6": {"Rate 1": 40, "Level 1": 99, "Rate 2": 30, "Level 2": 50, "Rate 3": 0, "Level 3": 50, "Rate 4": 0, "Level 4": 50}, "note_off_time": 2.5, "duration": 4.0},
    "decay2_show": {"op6": {"Rate 1": 40, "Level 1": 99, "Rate 2": 0, "Level 2": 99, "Rate 3": 35, "Level 3": 30, "Rate 4": 0, "Level 4": 30}, "note_off_time": 2.5, "duration": 4.0},
    "release_show": {"op6": {"Rate 1": 40, "Level 1": 99, "Rate 2": 0, "Level 2": 99, "Rate 3": 0, "Level 3": 99, "Rate 4": 35, "Level 4": 0}, "note_off_time": 2.0, "duration": 5.0},
    "release_slow_to_zero": {"op6": {"Rate 1": 40, "Level 1": 99, "Rate 2": 0, "Level 2": 99, "Rate 3": 0, "Level 3": 99, "Rate 4": 20, "Level 4": 0}, "note_off_time": 2.0, "duration": 6.0},
    "release_fast": {"op6": {"Rate 1": 40, "Level 1": 99, "Rate 2": 0, "Level 2": 99, "Rate 3": 0, "Level 3": 99, "Rate 4": 71, "Level 4": 0}, "note_off_time": 2.0, "duration": 5.0},
    "r2_l2_low": {"op6": {"Rate 1": 40, "Level 1": 99, "Rate 2": 20, "Level 2": 25, "Rate 3": 0, "Level 3": 25, "Rate 4": 0, "Level 4": 25}, "note_off_time": 2.5, "duration": 5.0},
    "r2_l2_high": {"op6": {"Rate 1": 40, "Level 1": 99, "Rate 2": 20, "Level 2": 75, "Rate 3": 0, "Level 3": 75, "Rate 4": 0, "Level 4": 75}, "note_off_time": 2.5, "duration": 5.0},
    "full_adsr": {"op6": {"Rate 1": 30, "Level 1": 99, "Rate 2": 40, "Level 2": 70, "Rate 3": 30, "Level 3": 50, "Rate 4": 40, "Level 4": 0}, "note_off_time": 2.0, "duration": 4.5},
    "fast_attack": {"op6": {"Rate 1": 70, "Level 1": 99, "Rate 2": 50, "Level 2": 50, "Rate 3": 50, "Level 3": 25, "Rate 4": 0, "Level 4": 25}, "note_off_time": 1.5, "duration": 3.5},
}


def load_yaml_voice_with_overrides(yaml_path, overrides):
    """Load yaml voice and apply OP6 overrides."""
    import yaml
    with open(yaml_path) as f:
        data = yaml.safe_load(f)
    for k, v in overrides.items():
        data["OP6"][k] = v
    # Save to temp and load
    import tempfile
    tmp = tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False, dir='.')
    yaml.dump(data, tmp)
    tmp.close()
    voice = load_yaml_voice(tmp.name)
    os.unlink(tmp.name)
    return voice


def rms_envelope(mono, window_ms=5.0, sr=SR):
    win = max(1, int(window_ms / 1000 * sr))
    if win % 2 == 0:
        win += 1
    padded = np.pad(np.abs(mono), win // 2, mode="reflect")
    squared = padded ** 2
    kernel = np.ones(win) / win
    return np.sqrt(np.convolve(squared, kernel, mode="valid"))


def find_onset(env):
    noise_seg = env[:int(0.05 * SR)]
    noise_floor = float(np.percentile(noise_seg, 95)) if len(noise_seg) > 0 else 1e-8
    threshold = max(noise_floor * 20, 1e-10)
    above = np.where(env > threshold)[0]
    return int(above[0]) if len(above) > 0 else 0


def config_to_filename(cfg):
    op6 = cfg["op6"]
    parts = []
    for key in ["Rate 1", "Level 1", "Rate 2", "Level 2", "Rate 3", "Level 3", "Rate 4", "Level 4"]:
        short = key.replace("Rate ", "R").replace("Level ", "L")
        val = op6.get(key, 0)  # default 0 matches calibrate_v2.py
        parts.append(f"{short}={val}")
    return "_".join(parts)


def main():
    yaml_path = "128 SINE.yaml"

    for name, cfg in VALIDATE_CONFIGS.items():
        fname = config_to_filename(cfg)
        hw_path = os.path.join(COMPARE_DIR, f"{fname}_hw.wav")
        sim_path_old = os.path.join(COMPARE_DIR, f"{fname}_sim.wav")

        if not os.path.exists(hw_path):
            print(f"SKIP {name}: no HW file {hw_path}")
            continue

        # Load HW
        _, hw_raw = wavfile.read(hw_path)
        hw_mono = hw_raw.astype(np.float64) / 32768.0
        if hw_mono.ndim > 1:
            hw_mono = hw_mono.mean(axis=1)

        # Render SIM
        voice = load_yaml_voice_with_overrides(yaml_path, cfg["op6"])
        synth = DX7Synth(voice)
        sim_audio = synth.render(60, 100, duration=cfg["duration"], sr=SR,
                                 output_gain=1.0, note_off_time=cfg["note_off_time"])
        sim_mono = sim_audio.astype(np.float64)

        hw_peak = float(np.max(np.abs(hw_mono)))
        sim_peak = float(np.max(np.abs(sim_mono)))

        # Envelope comparison
        hw_env = rms_envelope(hw_mono, window_ms=5.0)
        sim_env = rms_envelope(sim_mono, window_ms=5.0)

        hw_onset = find_onset(hw_env)
        sim_onset = find_onset(sim_env)
        hw_pk = float(np.max(hw_env[hw_onset:hw_onset + int(0.3 * SR)]))
        sim_pk = float(np.max(sim_env[sim_onset:sim_onset + int(0.3 * SR)]))

        scale = hw_peak / max(sim_peak, 1e-10)

        print(f"\n{'='*70}")
        print(f"{name} ({fname})")
        print(f"  HW peak={hw_peak:.6f}  SIM peak={sim_peak:.6f}  scale={scale:.2f}x")
        print(f"  {'t_ms':>6}  {'HW_norm':>8}  {'SIM_norm':>8}  {'diff':>8}")
        for t_ms in [0, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 1500, 2000]:
            hw_idx = hw_onset + int(t_ms / 1000 * SR)
            sim_idx = sim_onset + int(t_ms / 1000 * SR)
            hw_val = hw_env[hw_idx] / max(hw_pk, 1e-10) if hw_idx < len(hw_env) else 0.0
            sim_val = sim_env[sim_idx] / max(sim_pk, 1e-10) if sim_idx < len(sim_env) else 0.0
            diff = hw_val - sim_val
            if abs(hw_val) > 1e-6 or abs(sim_val) > 1e-6:
                print(f"  {t_ms:5d}   {hw_val:+.4f}   {sim_val:+.4f}   {diff:+.4f}")


if __name__ == "__main__":
    main()
