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
# Fitted: amp = 0.056588 * 10^((L-99) * 0.03765)
# = 0.75 dB per level step
LEVEL_TABLE = [
    (0, 0.00001031),
    (5, 0.00001097),
    (10, 0.00001062),
    (15, 0.00002934),
    (20, 0.00005964),
    (25, 0.00008637),
    (30, 0.00014560),
    (35, 0.00021193),
    (40, 0.00035698),
    (45, 0.00051357),
    (50, 0.00086849),
    (55, 0.00123171),
    (60, 0.00205262),
    (65, 0.00287835),
    (70, 0.00490786),
    (75, 0.00686646),
    (80, 0.01106901),
    (85, 0.01586278),
    (90, 0.02672599),
    (95, 0.04019646),
    (99, 0.05386194),
]

L1_TABLE = LEVEL_TABLE
L2_TABLE = LEVEL_TABLE
L3_TABLE = LEVEL_TABLE
L4_TABLE = LEVEL_TABLE

# -- R2 Decay1 half-life (ms) --
# Median across L2 values. Fitted: t = 5285.09 * exp(-0.07700 * R) + 0.00
R2_TIME_TABLE = [
    (10, 2368.85),
    (20, 1422.50),
    (30, 347.55),
    (40, 102.90),
    (50, 46.40),
    (60, 23.60),
    (70, 10.35),
    (80, 2.80),
    (90, 1.05),
    (99, 0.40),
]

# -- R3 Decay2 half-life (ms) --
# Median across L3 values. Fitted: t = 6483.53 * exp(-0.08713 * R) + 0.00
R3_TIME_TABLE = [
    (10, 2674.95),
    (20, 1290.55),
    (30, 367.60),
    (40, 100.30),
    (50, 42.65),
    (60, 22.70),
    (70, 9.70),
    (80, 3.15),
    (90, 1.85),
    (99, 1.30),
]

# -- R4 Release time (T10, ms) --
# R4=50 measured, R4=71 from 128 SINE HW validation (T10=29ms),
# interpolated exponentially with asymptote @ 3ms
R4_TIME_TABLE = [
    (0, 50445.0),
    (5, 34047.0),
    (10, 19809.0),
    (15, 13024.0),
    (20, 7661.0),
    (25, 4023.0),
    (30, 2396.0),
    (35, 1371.0),
    (40, 825.7),
    (45, 462.2),
    (50, 212.0),
    (55, 130.2),
    (60, 80.5),
    (65, 50.2),
    (70, 31.7),
    (75, 20.5),
    (80, 13.6),
    (85, 9.5),
    (90, 6.9),
    (95, 5.4),
    (99, 4.6),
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

# HW attack curve for R1=99 (normalized 0-1 at 1ms intervals from onset)
R1_99_ATTACK_CURVE = [
    0.0005, 0.0006, 0.0007, 0.0015, 0.0036,
    0.76, 0.93, 0.91, 0.98, 0.94,
    0.98, 0.94, 0.91, 0.94, 0.87,
    0.88, 0.90, 0.83, 0.85, 0.86, 0.83,
]


