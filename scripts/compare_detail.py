"""Detailed HW vs SIM comparison at sample level."""
import os, sys, numpy as np
from scipy.io import wavfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from vaver.test.sysex_params import DX7Synth, load_yaml_voice

SR = 44100

def rms_env(mono, win_ms=5.0):
    win = max(1, int(win_ms / 1000 * SR))
    if win % 2 == 0: win += 1
    padded = np.pad(np.abs(mono), win // 2, mode="reflect")
    return np.sqrt(np.convolve(padded**2, np.ones(win)/win, mode="valid"))

def find_onset(env):
    nf = max(float(np.percentile(env[:int(0.05*SR)], 95)), 1e-10)
    above = np.where(env > nf * 20)[0]
    return int(above[0]) if len(above) > 0 else 0

# Load HW
hw_path = os.path.join("results", "compare_samples",
    "R1=99_L1=99_R2=0_L2=99_R3=0_L3=99_R4=0_L4=99_hw.wav")
_, hw_raw = wavfile.read(hw_path)
hw_mono = hw_raw.astype(np.float64).mean(axis=1) / 32768.0

# Render SIM
import tempfile, yaml, copy
base_yaml = "128 SINE.yaml"
with open(base_yaml) as f:
    data = yaml.safe_load(f)
data["OP6"]["Rate 1"] = 99
data["OP6"]["Level 1"] = 99
data["OP6"]["Rate 2"] = 0
data["OP6"]["Level 2"] = 99
data["OP6"]["Rate 3"] = 0
data["OP6"]["Level 3"] = 99
data["OP6"]["Rate 4"] = 0
data["OP6"]["Level 4"] = 99
tmp = tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False, dir='.')
yaml.dump(data, tmp); tmp.close()
voice = load_yaml_voice(tmp.name)
os.unlink(tmp.name)

synth = DX7Synth(voice)
sim_audio = synth.render(60, 100, duration=6.0, sr=SR, output_gain=1.0, note_off_time=3.0)
sim_mono = sim_audio.astype(np.float64)

hw_env = rms_env(hw_mono, 5.0)
sim_env = rms_env(sim_mono, 5.0)

hw_on = find_onset(hw_env)
sim_on = find_onset(sim_env)
hw_pk = float(np.max(hw_env[hw_on:hw_on+int(0.3*SR)]))
sim_pk = float(np.max(sim_env[sim_on:sim_on+int(0.3*SR)]))

print(f"HW onset={hw_on} ({hw_on/SR*1000:.1f}ms)  peak={hw_pk:.6f}")
print(f"SIM onset={sim_on} ({sim_on/SR*1000:.1f}ms)  peak={sim_pk:.6f}")
print(f"\nFirst 100ms after onset (1ms steps):")
print(f"{'t_ms':>6}  {'HW_env':>10}  {'SIM_env':>10}  {'HW_norm':>8}  {'SIM_norm':>8}  {'diff':>8}")
for i in range(100):
    t_ms = i
    hw_idx = hw_on + int(t_ms/1000*SR)
    sim_idx = sim_on + int(t_ms/1000*SR)
    hw_val = hw_env[hw_idx] if hw_idx < len(hw_env) else 0
    sim_val = sim_env[sim_idx] if sim_idx < len(sim_env) else 0
    hw_n = hw_val / max(hw_pk, 1e-10)
    sim_n = sim_val / max(sim_pk, 1e-10)
    diff = hw_n - sim_n
    if abs(hw_n) > 0.001 or abs(sim_n) > 0.001:
        print(f"{t_ms:5d}   {hw_val:10.6f}   {sim_val:10.6f}   {hw_n:+.4f}   {sim_n:+.4f}   {diff:+.4f}")
