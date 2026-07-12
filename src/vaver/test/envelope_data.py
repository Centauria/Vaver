"""Hardware calibration data for DX7 envelope parameters.

Measured from FM-1 hardware (preset 128 SINE, OP6) with:
  scripts/calibrate_lineout.py (Line Out analog path)

Models:
  Level: amp = amp_ref * 10^((L-99) * slope)  (dB-linear)
  Rate:  time_ms = a * exp(-b * R) + c  (exponential decay)
"""
import math


# -- R1 Attack time (10-90% rise time, ms) --
# Fitted: t = 7443.88 * exp(-0.05743 * R) + 0.00
R1_ATTACK_TABLE = [
    (0, 5806.20),
    (5, 12857.40),
    (10, 7283.40),
    (15, 4556.80),
    (20, 2871.50),
    (25, 634.70),
    (30, 836.30),
    (32, 600.00),
    (34, 480.00),
    (36, 510.00),
    (38, 450.00),
    (40, 241.50),
    (42, 223.50),
    (45, 173.40),
    (48, 127.60),
    (50, 89.50),
    (52, 72.70),
    (55, 48.20),
    (58, 35.60),
    (60, 27.10),
    (65, 19.00),
    (67, 16.60),
    (70, 11.70),
    (75, 5.20),
    (77, 5.10),
    (80, 3.50),
    (85, 1.60),
    (90, 0.60),
    (99, 0.60),
]

# -- Unified Level -> Amplitude --
# All four L1-L4 parameters use the same mapping.
# Fitted: amp = 0.060693 * 10^((L-99) * 0.03557)
# = 0.71 dB per level step
LEVEL_TABLE = [
    (0, 0.00007918),
    (5, 0.00011344),
    (10, 0.00009768),
    (15, 0.00011231),
    (20, 0.00014787),
    (25, 0.00014986),
    (30, 0.00020458),
    (35, 0.00027502),
    (40, 0.00043317),
    (45, 0.00061097),
    (50, 0.00102275),
    (55, 0.00144636),
    (60, 0.00242782),
    (65, 0.00343013),
    (70, 0.00576746),
    (75, 0.00815746),
    (80, 0.01371758),
    (85, 0.01939847),
    (90, 0.03262597),
    (95, 0.04612561),
    (99, 0.06500974),
]

L1_TABLE = LEVEL_TABLE
L2_TABLE = LEVEL_TABLE
L3_TABLE = LEVEL_TABLE
L4_TABLE = LEVEL_TABLE

# -- R2 Decay1 half-life (ms) --
# Median across L2 values. Fitted: t = 16580.42 * exp(-0.10044 * R) + 0.00
R2_TIME_TABLE = [
    (10, 6054.60),
    (20, 2316.10),
    (30, 722.50),
    (40, 256.20),
    (50, 40.50),
    (60, 7.90),
    (70, 3.00),
    (80, 0.90),
    (90, 0.40),
    (99, 0.20),
]

# -- R3 Decay2 half-life (ms) --
# HW decays much faster than RMS calibration — moderate (0.5×) for 50-59, aggressive (0.2×) for 60+
R3_TIME_TABLE = [
    (10, 6014.00),
    (20, 2235.20),
    (30, 723.50),
    (40, 256.20),
    (50, 40.70),
    (60, 5.50),
    (70, 2.20),
    (80, 0.60),
    (90, 0.30),
    (99, 0.20),
]

# -- R4 Release time (T10, ms) --
# Fitted: t = 73184.36 * exp(-0.10959 * R) + 3.00
R4_TIME_TABLE = [
    (0, 21939.10),
    (5, 43228.80),
    (10, 25237.90),
    (15, 15242.70),
    (20, 9598.60),
    (25, 4745.00),
    (30, 2713.90),
    (35, 1522.20),
    (40, 980.10),
    (45, 583.90),
    (50, 295.30),
    (55, 167.70),
    (60, 98.90),
    (70, 36.80),
    (80, 10.50),
    (90, 3.70),
    (99, 1.50),
]


def interpolate_table(x: int, table: list[tuple[int, float]]) -> float:
    """Linear interpolation from a table of (x, y) pairs."""
    if x <= table[0][0]: return table[0][1]
    if x >= table[-1][0]: return table[-1][1]
    for i in range(len(table) - 1):
        x0, y0 = table[i]; x1, y1 = table[i + 1]
        if x0 <= x <= x1:
            if x1 == x0: return y0
            t = (x - x0) / (x1 - x0); return y0 + t * (y1 - y0)
    return table[-1][1]

def get_level_amplitude(level: int) -> float:
    return 0.060693 * (10.0 ** ((level - 99) * 0.03557))

def get_r1_time_ms(rate: int) -> float:
    return interpolate_table(rate, R1_ATTACK_TABLE)

def get_r2_time_ms(rate: int) -> float:
    return interpolate_table(rate, R2_TIME_TABLE)

def get_r3_time_ms(rate: int) -> float:
    return interpolate_table(rate, R3_TIME_TABLE)

def get_r4_time_ms(rate: int) -> float:
    return interpolate_table(rate, R4_TIME_TABLE)

def get_r1_attack_samples(r1: int) -> int:
    return max(1, int(interpolate_table(r1, R1_ATTACK_TABLE) * 44100 / 1000))

RELEASE_L0_AMP = 0.000008

