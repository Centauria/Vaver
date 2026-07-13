"""Hardware calibration data for DX7 envelope parameters.

Measured from FM-1 hardware (preset 128 SINE, OP6) with:
  scripts/calibrate_lineout.py (Line Out analog path)

Models:
  Level: amp = amp_ref * 10^((L-99) * slope)  (dB-linear)
  Rate:  time_ms = a * exp(-b * R) + c  (exponential decay)
"""
import math


# -- R1 Attack time (10-90% rise time, ms) --
# Fitted: t = 4552.83 * exp(-0.04698 * R) + 0.00
R1_ATTACK_TABLE = [
    (0, 2542.10),
    (5, 12140.50),
    (10, 6098.50),
    (15, 3517.60),
    (20, 2250.50),
    (25, 1205.50),
    (30, 749.60),
    (32, 701.10),
    (34, 560.30),
    (36, 334.30),
    (38, 348.20),
    (40, 202.10),
    (42, 206.70),
    (45, 133.20),
    (48, 97.50),
    (50, 84.40),
    (52, 66.20),
    (55, 42.00),
    (58, 30.20),
    (60, 32.00),
    (65, 15.40),
    (67, 14.10),
    (70, 11.60),
    (75, 5.80),
    (77, 4.80),
    (80, 3.50),
    (85, 1.50),
    (90, 0.60),
    (99, 0.60),
]

# -- Unified Level -> Amplitude --
# All four L1-L4 parameters use the same mapping.
# Fitted: amp = 0.138208 * 10^((L-99) * 0.03508)
# = 0.70 dB per level step
LEVEL_TABLE = [
    (0, 0.00031059),
    (5, 0.00032247),
    (10, 0.00032011),
    (15, 0.00033796),
    (20, 0.00037130),
    (25, 0.00039739),
    (30, 0.00052429),
    (35, 0.00065599),
    (40, 0.00103563),
    (45, 0.00142835),
    (50, 0.00239601),
    (55, 0.00336168),
    (60, 0.00565183),
    (65, 0.00798930),
    (70, 0.01345451),
    (75, 0.01902177),
    (80, 0.03198335),
    (85, 0.04524100),
    (90, 0.07605898),
    (95, 0.10753244),
    (99, 0.15160680),
]

L1_TABLE = LEVEL_TABLE
L2_TABLE = LEVEL_TABLE
L3_TABLE = LEVEL_TABLE
L4_TABLE = LEVEL_TABLE

# -- R2 Decay1 half-life (ms) --
# Median across L2 values. Fitted: t = 19552.88 * exp(-0.10323 * R) + 0.00
R2_TIME_TABLE = [
    (10, 6940.10),
    (20, 2607.00),
    (30, 744.10),
    (40, 261.10),
    (50, 82.20),
    (60, 26.90),
    (70, 10.20),
    (80, 2.90),
    (90, 1.10),
    (99, 0.50),
]

# -- R3 Decay2 half-life (ms) --
# Median across L3 values. Fitted: t = 19600.91 * exp(-0.10329 * R) + 0.00
R3_TIME_TABLE = [
    (10, 6953.40),
    (20, 2607.30),
    (30, 746.60),
    (40, 263.00),
    (50, 83.60),
    (60, 28.00),
    (70, 11.20),
    (80, 3.90),
    (90, 2.00),
    (99, 1.40),
]

# -- R4 Release time (T10, ms) --
# Fitted: t = 75175.07 * exp(-0.11043 * R) + 3.00
R4_TIME_TABLE = [
    (0, 22596.40),
    (5, 43928.60),
    (10, 25557.50),
    (15, 15406.60),
    (20, 9602.30),
    (25, 4771.10),
    (30, 2709.90),
    (35, 1566.70),
    (40, 921.30),
    (45, 582.30),
    (50, 292.10),
    (55, 167.40),
    (60, 98.60),
    (70, 36.50),
    (80, 10.50),
    (90, 3.80),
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
    return 0.138208 * (10.0 ** ((level - 99) * 0.03508))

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

