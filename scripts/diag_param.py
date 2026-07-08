"""Diagnostic: send one DX7 param and ask user what changed on screen.

Usage:
    uv run python scripts/diag_param.py <param_number> <value>
"""
import sys
import time
sys.path.insert(0, "src")
from vaver.midi.port import MidiPort

param_num = int(sys.argv[1])
value = int(sys.argv[2])

m = MidiPort(channel=1)
m.open_output(None)

# Reset to preset 127
print("Loading preset 127...")
m.send_pc(127)
time.sleep(3.0)

# Send one param
print(f"Sending param={param_num}, value={value}...")
m.send_dx7_param(param_num, value)
time.sleep(1.0)

print(f"\n>>> Sent DX7 param {param_num} = {value}")
print(f">>> Check FM-1 screen: which OP and which parameter changed?")
m.close()
