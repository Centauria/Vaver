"""Cross-correlation aligned HW vs SIM comparison."""
import os, sys, numpy as np
from scipy.io import wavfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from vaver.test.sysex_params import DX7Synth, load_yaml_voice
import tempfile, yaml

SR = 44100
COMPARE_DIR = "results/compare_samples"

def rms_env(mono, win_ms=1.0):
    win = max(1, int(win_ms / 1000 * SR))
    if win % 2 == 0: win += 1
    padded = np.pad(np.abs(mono), win // 2, mode="reflect")
    return np.sqrt(np.convolve(padded**2, np.ones(win)/win, mode="valid"))

def align_onsets(hw_env, sim_env):
    """Find offset to align SIM onset to HW onset via cross-correlation."""
    # Use first 500ms of both envelopes
    n = min(len(hw_env), len(sim_env), int(0.5 * SR))
    hw_seg = hw_env[:n]
    sim_seg = sim_env[:n]
    # Cross-correlate
    corr = np.correlate(hw_seg - np.mean(hw_seg), sim_seg - np.mean(sim_seg), mode='full')
    offset = np.argmax(corr) - (n - 1)
    return offset

configs = {
    "decay1_show": {"op6": {"Rate 1": 40, "Level 1": 99, "Rate 2": 30, "Level 2": 50, "Rate 3": 0, "Level 3": 50, "Rate 4": 0, "Level 4": 50}, "note_off_time": 2.5, "duration": 4.0},
    "fast_attack": {"op6": {"Rate 1": 70, "Level 1": 99, "Rate 2": 50, "Level 2": 50, "Rate 3": 50, "Level 3": 25, "Rate 4": 0, "Level 4": 25}, "note_off_time": 1.5, "duration": 3.5},
    "attack_instant": {"op6": {"Rate 1": 99, "Level 1": 99, "Rate 2": 0, "Level 2": 99, "Rate 3": 0, "Level 3": 99, "Rate 4": 0, "Level 4": 99}, "note_off_time": 3.0, "duration": 6.0},
    "release_show": {"op6": {"Rate 1": 40, "Level 1": 99, "Rate 2": 0, "Level 2": 99, "Rate 3": 0, "Level 3": 99, "Rate 4": 35, "Level 4": 0}, "note_off_time": 2.0, "duration": 5.0},
}

for name, cfg in configs.items():
    op6 = cfg["op6"]
    parts = [f"R1={op6.get('Rate 1',0)}", f"L1={op6.get('Level 1',0)}",
             f"R2={op6.get('Rate 2',0)}", f"L2={op6.get('Level 2',0)}",
             f"R3={op6.get('Rate 3',0)}", f"L3={op6.get('Level 3',0)}",
             f"R4={op6.get('Rate 4',0)}", f"L4={op6.get('Level 4',0)}"]
    fname = "_".join(parts)
    hw_path = os.path.join(COMPARE_DIR, f"{fname}_hw.wav")
    if not os.path.exists(hw_path):
        print(f"SKIP {name}")
        continue

    _, hw_raw = wavfile.read(hw_path)
    hw_mono = hw_raw.astype(np.float64).mean(axis=1) / 32768.0

    with open("128 SINE.yaml") as f:
        data = yaml.safe_load(f)
    for k, v in cfg["op6"].items():
        data["OP6"][k] = v
    tmp = tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False, dir='.')
    yaml.dump(data, tmp); tmp.close()
    voice = load_yaml_voice(tmp.name); os.unlink(tmp.name)
    synth = DX7Synth(voice)
    sim = synth.render(60, 100, duration=cfg["duration"], sr=SR, output_gain=1.0, note_off_time=cfg["note_off_time"]).astype(np.float64)

    hw_env = rms_env(hw_mono, 1.0)
    sim_env = rms_env(sim, 1.0)

    offset = align_onsets(hw_env, sim_env)
    print(f"\n{'='*60}")
    print(f"{name}: offset={offset} samples ({offset/SR*1000:.1f}ms)")

    # Aligned comparison
    hw_pk = float(np.max(hw_env))
    sim_pk = float(np.max(sim_env))
    print(f"  HW peak_env={hw_pk:.6f}  SIM peak_env={sim_pk:.6f}  ratio={hw_pk/sim_pk:.3f}")

    print(f"  {'t_ms':>6}  {'HW_env':>10}  {'SIM_env':>10}  {'HW/SIM':>8}")
    for t_ms in [0, 10, 20, 50, 100, 150, 200, 300, 400, 500, 750, 1000, 1500, 2000]:
        hw_idx = int(t_ms / 1000 * SR)
        sim_idx = hw_idx - offset  # align SIM to HW timeline
        hw_val = hw_env[hw_idx] if 0 <= hw_idx < len(hw_env) else 0
        sim_val = sim_env[sim_idx] if 0 <= sim_idx < len(sim_env) else 0
        ratio = hw_val / max(sim_val, 1e-10) if sim_val > 1e-10 else float('inf')
        print(f"  {t_ms:5d}   {hw_val:10.6f}   {sim_val:10.6f}   {ratio:8.3f}")
