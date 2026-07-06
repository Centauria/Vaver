"""Hardware calibration data for DX7 envelope parameters.

Measured from FM-1 hardware (preset 128 SINE, OP6) with:
  scripts/calibrate_v2.py

Models:
  Level: amp = amp_ref * 10^((L-99) * slope)  (dB-linear)
  Rate:  time_ms = a * exp(-b * R) + c  (exponential decay)
"""
import math


# -- OutLevel amplitude mapping --
OUTLEVEL_TABLE = [
    (0, 0.00003052),
    (5, 0.00004578),
    (10, 0.00004578),
    (15, 0.00009155),
    (20, 0.00012207),
    (25, 0.00016785),
    (30, 0.00024414),
    (35, 0.00035095),
    (40, 0.00054932),
    (45, 0.00082397),
    (50, 0.00126648),
    (55, 0.00196838),
    (60, 0.00305176),
    (65, 0.00463867),
    (70, 0.00726318),
    (75, 0.01101685),
    (80, 0.01742554),
    (85, 0.02671814),
    (90, 0.04127502),
    (95, 0.06271362),
    (99, 0.09001160),
]

# -- R1 Attack time (10-90% rise time, ms) --
# Fitted: t = 25862.18 * exp(-0.10818 * R) + 0.00
R1_ATTACK_TABLE = [
    (0, 25369.60),
    (5, 14668.90),
    (10, 8733.50),
    (15, 5100.70),
    (20, 3209.40),
    (25, 1580.50),
    (30, 905.00),
    (35, 541.10),
    (40, 317.50),
    (45, 197.70),
    (50, 99.50),
    (55, 57.90),
    (60, 32.40),
    (70, 11.60),
    (80, 3.40),
    (90, 0.60),
    (99, 0.60),
]

# -- Unified Level -> Amplitude --
# All four L1-L4 parameters use the same mapping.
# Fitted: amp = 0.089508 * 10^((L-99) * 0.03694)
# = 0.74 dB per level step
LEVEL_TABLE = [
    (0, 0.00003052),
    (5, 0.00004578),
    (10, 0.00004578),
    (15, 0.00007629),
    (20, 0.00012207),
    (25, 0.00016785),
    (30, 0.00025940),
    (35, 0.00036621),
    (40, 0.00057983),
    (45, 0.00082397),
    (50, 0.00138855),
    (55, 0.00196838),
    (60, 0.00328064),
    (65, 0.00466919),
    (70, 0.00794983),
    (75, 0.01121521),
    (80, 0.01896667),
    (85, 0.02653503),
    (90, 0.04472351),
    (95, 0.06402588),
    (99, 0.08963013),
]

L1_TABLE = LEVEL_TABLE
L2_TABLE = LEVEL_TABLE
L3_TABLE = LEVEL_TABLE
L4_TABLE = LEVEL_TABLE

# -- R2 Decay1 half-life (ms) --
# Median across L2 values. Fitted: t = 13988.20 * exp(-0.09505 * R) + 0.00
R2_TIME_TABLE = [
    (10, 5376.60),
    (20, 2229.50),
    (30, 692.80),
    (40, 235.20),
    (50, 65.80),
    (60, 25.40),
    (70, 10.20),
    (80, 3.40),
    (90, 1.20),
    (99, 0.70),
]

# -- R3 Decay2 half-life (ms) --
# Median across L3 values. Fitted: t = 14628.09 * exp(-0.09657 * R) + 0.00
R3_TIME_TABLE = [
    (10, 5538.30),
    (20, 2263.80),
    (30, 678.40),
    (40, 234.60),
    (50, 64.40),
    (60, 25.60),
    (70, 10.60),
    (80, 3.40),
    (90, 1.50),
    (99, 1.00),
]

# -- R4 Release time (T10, ms) --
# Fitted: t = 1654469.03 * exp(-0.20913 * R) + 0.10
R4_TIME_TABLE = [
    (0, 12973.00),
    (5, 34046.90),
    (10, 19808.50),
    (15, 13023.60),
    (20, 7661.10),
    (25, 4023.30),
    (30, 2396.10),
    (35, 1371.10),
    (40, 825.70),
    (45, 462.20),
    (50, 211.70),
    (55, 96.00),
    (60, 29.00),
    (70, 0.00),
    (80, 0.00),
    (90, 0.00),
    (99, 0.00),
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
    return 0.056588 * (10.0 ** ((level - 99) * 0.03765))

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

