"""Full envelope calibration with preset-reload kill-hanging-notes fix."""
import sys
sys.path.insert(0, 'D:/Spaces/Py/Vaver')

import time
import numpy as np
from scipy.ndimage import uniform_filter1d

from vaver.midi import MidiPort
from vaver.audio import AudioCapture
from src.vaver.test.sysex_params import load_yaml_voice

midi = MidiPort(channel=1)
midi.open_output('FM-1 Midi 4')
cap = AudioCapture(device_index=1, sample_rate=44100, channels=2, dtype='int16')

P = {'R1': 105, 'L1': 109, 'R2': 106, 'L2': 110, 'R3': 107, 'L3': 111, 'R4': 108, 'L4': 112}

def kill_notes():
    """Kill hanging notes: switch to preset 0 then back to 127."""
    midi.send_pc(0)
    time.sleep(0.2)
    midi.send_pc(127)
    time.sleep(0.5)

def send_params(param_list):
    kill_notes()
    for param_num, value in param_list:
        midi.send_dx7_param(param_num, value)
        time.sleep(0.5)
    time.sleep(1.0)

def measure(note_on=2.0):
    cap.start()
    time.sleep(0.05)
    midi.send_note_on(60, 100)
    time.sleep(note_on)
    midi.send_note_off(60)
    time.sleep(0.5)
    cap.stop()
    frames = cap.get_frames()
    hw = frames[:, 0] if frames.ndim > 1 else frames
    return hw.astype(np.float32) / 32768.0

def measure_release(note_on=1.5, release_time=1.0):
    cap.start()
    time.sleep(0.05)
    midi.send_note_on(60, 100)
    time.sleep(note_on)
    midi.send_note_off(60)
    time.sleep(release_time)
    cap.stop()
    frames = cap.get_frames()
    hw = frames[:, 0] if frames.ndim > 1 else frames
    return hw.astype(np.float32) / 32768.0

def envelope_at(hw, t):
    idx = int(t * 44100)
    if idx >= len(hw):
        return 0.0
    start = max(0, idx - 64)
    end = min(len(hw), idx + 64)
    return float(np.mean(np.abs(hw[start:end])))

def find_rise_time(hw):
    hw_smooth = uniform_filter1d(np.abs(hw), size=256)
    peak = np.max(hw_smooth[:int(0.5 * 44100)])
    if peak < 0.001:
        return None, peak
    ten = peak * 0.1
    ninety = peak * 0.9
    start = np.argmax(hw_smooth > ten)
    end = np.argmax(hw_smooth > ninety)
    return (end - start) / 44100, peak

def find_decay_from_peak(hw, target_ratio, peak_window=0.3, search_window=1.0):
    hw_smooth = uniform_filter1d(np.abs(hw), size=256)
    peak_idx = np.argmax(hw_smooth[:int((0.05 + peak_window) * 44100)])
    peak = hw_smooth[peak_idx]
    if peak < 0.001:
        return None
    target = peak * target_ratio
    search_end = min(len(hw), int((0.05 + peak_window + search_window) * 44100))
    segment = hw_smooth[peak_idx:search_end]
    below = np.where(segment < target)[0]
    if len(below) == 0:
        return None
    return (below[0] + peak_idx) / 44100 - 0.05


# ============================================================
# STEP 1: L1 amplitude (attack peak)
# R1=99, R2=99, L2=0 → attack to L1 then instant drop
# ============================================================
print("=" * 60)
print("STEP 1: L1 amplitude (R1=99, R2=99, L2=0)")
print("=" * 60)
l1_data = []
for l1 in [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 99]:
    send_params([(P['R1'],99),(P['L1'],l1),(P['R2'],99),(P['L2'],0),
                 (P['R3'],99),(P['L3'],0),(P['R4'],99),(P['L4'],0)])
    hw = measure(1.0)
    peak = float(np.max(np.abs(hw)))
    l1_data.append((l1, peak))
    print('L1=%3d: peak=%.6f' % (l1, peak))

# ============================================================
# STEP 2: L2 amplitude (decay1 sustain)
# R1=99, L1=99, R2=50, L2=X, R3=99, L3=0, R4=99, L4=0
# R2=50 gives 0.34s decay1 - measure at 0.5s (during decay2 which is fast)
# ============================================================
print("\n" + "=" * 60)
print("STEP 2: L2 amplitude (L1=99, R1=99, R2=50, R3=99, L3=0)")
print("=" * 60)
l2_data = []
for l2 in [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 99]:
    send_params([(P['R1'],99),(P['L1'],99),(P['R2'],50),(P['L2'],l2),
                 (P['R3'],99),(P['L3'],0),(P['R4'],99),(P['L4'],0)])
    hw = measure(1.0)
    sus = envelope_at(hw, 0.5)
    l2_data.append((l2, sus))
    print('L2=%3d: sustain@0.5s=%.6f' % (l2, sus))

# ============================================================
# STEP 3: L3 amplitude (decay2 sustain)
# R1=99, L1=99, R2=99, L2=99, R3=50, L3=X, R4=99, L4=0
# R3=50 gives 0.34s decay2
# ============================================================
print("\n" + "=" * 60)
print("STEP 3: L3 amplitude (L1=99, L2=99, R1=99, R2=99, R3=50, R4=99)")
print("=" * 60)
l3_data = []
for l3 in [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 99]:
    send_params([(P['R1'],99),(P['L1'],99),(P['R2'],99),(P['L2'],99),
                 (P['R3'],50),(P['L3'],l3),(P['R4'],99),(P['L4'],0)])
    hw = measure(1.0)
    sus = envelope_at(hw, 0.5)
    l3_data.append((l3, sus))
    print('L3=%3d: sustain@0.5s=%.6f' % (l3, sus))

# ============================================================
# STEP 4: L4 amplitude (release target)
# R1=99, L1=99, R2=99, L2=99, R3=99, L3=99, R4=50, L4=X
# R4=50: release to 10% in 0.325s. At 0.6s into release, level ≈ L4
# Note: if L4=0, level=0; if L4>0, level sustains at L4 amplitude
# ============================================================
print("\n" + "=" * 60)
print("STEP 4: L4 amplitude (R1=99, L1=99, R2=99, L2=99, R3=99, L3=99, R4=50)")
print("=" * 60)
l4_data = []
for l4 in [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 99]:
    send_params([(P['R1'],99),(P['L1'],99),(P['R2'],99),(P['L2'],99),
                 (P['R3'],99),(P['L3'],99),(P['R4'],50),(P['L4'],l4)])
    hw = measure_release(note_on=1.0, release_time=1.0)
    # Measure at 0.6s into the captured audio (which starts at note-off)
    # note-off is at 1.0s + 0.05s delay = 1.05s from capture start
    # 0.6s into release = 1.05 + 0.6 = 1.65s from capture start
    sus = envelope_at(hw, 0.6)
    l4_data.append((l4, sus))
    print('L4=%3d: release@0.6s=%.6f' % (l4, sus))

# ============================================================
# STEP 5: R1 attack time
# L1=99, R2=99, L2=0
# ============================================================
print("\n" + "=" * 60)
print("STEP 5: R1 attack time (L1=99, R2=99, L2=0)")
print("=" * 60)
r1_data = []
for r1 in [0, 20, 30, 40, 50, 60, 70, 80, 90, 99]:
    send_params([(P['R1'],r1),(P['L1'],99),(P['R2'],99),(P['L2'],0),
                 (P['R3'],99),(P['L3'],0),(P['R4'],99),(P['L4'],0)])
    hw = measure(1.0)
    rise, peak = find_rise_time(hw)
    if rise is not None:
        r1_data.append((r1, rise * 1000))
        print('R1=%3d: rise=%.1fms  peak=%.4f' % (r1, rise*1000, peak))
    else:
        print('R1=%3d: peak too small' % r1)

# ============================================================
# STEP 6: R2 decay1 time
# L1=99, R1=99, L2=0, R3=99, L3=0, R4=99, L4=0
# ============================================================
print("\n" + "=" * 60)
print("STEP 6: R2 decay1 time to 10% (L1=99, L2=0)")
print("=" * 60)
r2_data = []
for r2 in [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 99]:
    send_params([(P['R1'],99),(P['L1'],99),(P['R2'],r2),(P['L2'],0),
                 (P['R3'],99),(P['L3'],0),(P['R4'],99),(P['L4'],0)])
    hw = measure(1.0)
    t10 = find_decay_from_peak(hw, 0.1)
    if t10 is not None:
        r2_data.append((r2, t10))
        print('R2=%3d: decay to 10%%=%.3fs' % (r2, t10))
    else:
        print('R2=%3d: no decay to 10%%' % r2)

# ============================================================
# STEP 7: R3 decay2 time
# L1=99, L2=99, R1=99, R2=99, L3=0, R4=99, L4=0
# ============================================================
print("\n" + "=" * 60)
print("STEP 7: R3 decay2 time to 10% (L1=99, L2=99, L3=0)")
print("=" * 60)
r3_data = []
for r3 in [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 99]:
    send_params([(P['R1'],99),(P['L1'],99),(P['R2'],99),(P['L2'],99),
                 (P['R3'],r3),(P['L3'],0),(P['R4'],99),(P['L4'],0)])
    hw = measure(1.0)
    t10 = find_decay_from_peak(hw, 0.1, peak_window=0.2)
    if t10 is not None:
        r3_data.append((r3, t10))
        print('R3=%3d: decay to 10%%=%.3fs' % (r3, t10))
    else:
        print('R3=%3d: no decay to 10%%' % r3)

# ============================================================
# STEP 8: R4 release time
# L1=99, L2=99, L3=99, R1=99, R2=99, R3=99, L4=0
# ============================================================
print("\n" + "=" * 60)
print("STEP 8: R4 release time to 10% (L1=99, L2=99, L3=99, L4=0)")
print("=" * 60)
r4_data = []
for r4 in [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 99]:
    send_params([(P['R1'],99),(P['L1'],99),(P['R2'],99),(P['L2'],99),
                 (P['R3'],99),(P['L3'],99),(P['R4'],r4),(P['L4'],0)])
    hw = measure_release(note_on=1.5, release_time=1.5)
    
    hw_smooth = uniform_filter1d(np.abs(hw), size=256)
    noff_idx = int(1.55 * 44100)  # note-off at ~1.55s from capture start
    peak_before = np.max(hw_smooth[:noff_idx])
    if peak_before < 0.001:
        print('R4=%3d: peak too small' % r4)
        continue
    target = peak_before * 0.1
    after = hw_smooth[noff_idx:]
    below = np.where(after < target)[0]
    if len(below) == 0:
        print('R4=%3d: still above 10%% after 1.5s release' % r4)
    else:
        t10 = below[0] / 44100
        r4_data.append((r4, t10))
        print('R4=%3d: release to 10%%=%.3fs' % (r4, t10))

print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print("L1_DATA =", l1_data)
print("L2_DATA =", l2_data)
print("L3_DATA =", l3_data)
print("L4_DATA =", l4_data)
print("R1_DATA =", r1_data)
print("R2_DATA =", r2_data)
print("R3_DATA =", r3_data)
print("R4_DATA =", r4_data)
