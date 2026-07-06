"""Export both HW and SIM attack envelopes to CSV for fitting.

Output: results/eg_calibration/attack_envelope_compare.csv
Columns: r1, time_ms, hw_envelope, sim_envelope, hw_amplitude, sim_amplitude
"""
import os, sys, csv, numpy as np
from scipy.io import wavfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from vaver.test.sysex_params import DX7Synth, load_yaml_voice
import tempfile, yaml

SR = 44100
COMPARE_DIR = "results/compare_samples"
OUTPUT = "results/eg_calibration/attack_envelope_compare.csv"

def rms_env(mono, win_ms=1.0):
    win = max(1, int(win_ms / 1000 * SR))
    if win % 2 == 0: win += 1
    padded = np.pad(np.abs(mono), win // 2, mode="reflect")
    return np.sqrt(np.convolve(padded**2, np.ones(win)/win, mode="valid"))

def find_onset(env):
    peak = float(np.max(env))
    threshold = peak * 0.001
    above = np.where(env > threshold)[0]
    return int(above[0]) if len(above) > 0 else 0

r1_configs = {
    99: {"op6": {"Rate 1": 99, "Level 1": 99, "Rate 2": 0, "Level 2": 99, "Rate 3": 0, "Level 3": 99, "Rate 4": 0, "Level 4": 99}, "note_off_time": 3.0, "duration": 6.0, "hw": "R1=99_L1=99_R2=0_L2=99_R3=0_L3=99_R4=0_L4=99_hw.wav"},
    70: {"op6": {"Rate 1": 70, "Level 1": 99, "Rate 2": 50, "Level 2": 50, "Rate 3": 50, "Level 3": 25, "Rate 4": 0, "Level 4": 25}, "note_off_time": 1.5, "duration": 3.5, "hw": "R1=70_L1=99_R2=50_L2=50_R3=50_L3=25_R4=0_L4=25_hw.wav"},
    40: {"op6": {"Rate 1": 40, "Level 1": 99, "Rate 2": 0, "Level 2": 99, "Rate 3": 0, "Level 3": 99, "Rate 4": 35, "Level 4": 0}, "note_off_time": 2.0, "duration": 5.0, "hw": "R1=40_L1=99_R2=0_L2=99_R3=0_L3=99_R4=35_L4=0_hw.wav"},
    30: {"op6": {"Rate 1": 30, "Level 1": 99, "Rate 2": 40, "Level 2": 70, "Rate 3": 30, "Level 3": 50, "Rate 4": 40, "Level 4": 0}, "note_off_time": 2.0, "duration": 4.5, "hw": "R1=30_L1=99_R2=40_L2=70_R3=30_L3=50_R4=40_L4=0_hw.wav"},
    25: {"op6": {"Rate 1": 25, "Level 1": 99, "Rate 2": 0, "Level 2": 99, "Rate 3": 0, "Level 3": 99, "Rate 4": 0, "Level 4": 99}, "note_off_time": 3.0, "duration": 6.0, "hw": "R1=25_L1=99_R2=0_L2=99_R3=0_L3=99_R4=0_L4=99_hw.wav"},
}

rows = []
for r1, cfg in sorted(r1_configs.items()):
    # Load HW
    hw_path = os.path.join(COMPARE_DIR, cfg["hw"])
    if not os.path.exists(hw_path):
        print(f"SKIP R1={r1}: no HW file")
        continue
    _, hw_raw = wavfile.read(hw_path)
    hw_mono = hw_raw.astype(np.float64).mean(axis=1) / 32768.0
    hw_env = rms_env(hw_mono, 1.0)
    hw_on = find_onset(hw_env)
    hw_peak = float(np.max(hw_env[hw_on:hw_on + int(1.0 * SR)]))

    # Render SIM
    with open("128 SINE.yaml") as f:
        data = yaml.safe_load(f)
    for k, v in cfg["op6"].items():
        data["OP6"][k] = v
    tmp = tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False, dir='.')
    yaml.dump(data, tmp); tmp.close()
    voice = load_yaml_voice(tmp.name); os.unlink(tmp.name)
    synth = DX7Synth(voice)
    sim = synth.render(60, 100, duration=cfg["duration"], sr=SR, output_gain=1.0, note_off_time=cfg["note_off_time"]).astype(np.float64)
    sim_env = rms_env(sim, 1.0)
    sim_on = find_onset(sim_env)
    sim_peak = float(np.max(sim_env[sim_on:sim_on + int(1.0 * SR)]))

    print(f"R1={r1}: HW_on={hw_on}({hw_on/SR*1000:.0f}ms) peak={hw_peak:.6f} | SIM_on={sim_on}({sim_on/SR*1000:.0f}ms) peak={sim_peak:.6f}")

    # Extract aligned envelopes (2s from onset)
    extract_s = 2.0
    for i in range(int(extract_s * SR)):
        t_ms = i / SR * 1000.0
        hw_idx = hw_on + i
        sim_idx = sim_on + i
        hw_amp = hw_env[hw_idx] if 0 <= hw_idx < len(hw_env) else 0
        sim_amp = sim_env[sim_idx] if 0 <= sim_idx < len(sim_env) else 0
        rows.append({
            "r1": r1,
            "time_ms": f"{t_ms:.2f}",
            "hw_envelope": f"{hw_amp / max(hw_peak, 1e-10):.6f}",
            "sim_envelope": f"{sim_amp / max(sim_peak, 1e-10):.6f}",
            "hw_amplitude": f"{hw_amp:.8f}",
            "sim_amplitude": f"{sim_amp:.8f}",
        })

os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
with open(OUTPUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["r1", "time_ms", "hw_envelope", "sim_envelope", "hw_amplitude", "sim_amplitude"])
    w.writeheader()
    w.writerows(rows)
print(f"\nSaved {len(rows)} rows to {OUTPUT}")
