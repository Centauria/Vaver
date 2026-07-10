"""Hardware calibration data for DX7 envelope parameters.

Measured from FM-1 hardware (preset 128 SINE, OP6) with:
  scripts/calibrate_lineout.py (Line Out analog path)

Models:
  Level: amp = amp_ref * 10^((L-99) * slope)  (dB-linear)
  Rate:  time_ms = a * exp(-b * R) + c  (exponential decay)
"""
import math


# -- R1 Attack time (10-90% rise time, ms) --
# Fitted: t = 27671.70 * exp(-0.11864 * R) + 15.50
R1_ATTACK_TABLE = [
    (0, 22110.90),
    (5, 13834.60),
    (10, 8351.20),
    (15, 5074.70),
    (20, 2354.70),
    (25, 1168.20),
    (30, 933.10),
    (35, 513.40),
    (40, 243.70),
    (45, 195.50),
    (50, 101.30),
    (55, 57.90),
    (60, 30.70),
    (70, 12.20),
    (80, 21.60),
    (90, 19.00),
    (99, 18.40),
]

# -- Unified Level -> Amplitude --
# All four L1-L4 parameters use the same mapping.
# Fitted: amp = 0.044886 * 10^((L-99) * 0.02918)
# = 0.58 dB per level step
LEVEL_TABLE = [
    (0, 0.00046031),
    (5, 0.00052116),
    (10, 0.00046308),
    (15, 0.00046239),
    (20, 0.00051515),
    (25, 0.00046728),
    (30, 0.00051171),
    (35, 0.00053869),
    (40, 0.00064719),
    (45, 0.00077443),
    (50, 0.00110766),
    (55, 0.00149540),
    (60, 0.00243184),
    (65, 0.00342099),
    (70, 0.00570695),
    (75, 0.00805625),
    (80, 0.01353150),
    (85, 0.01912145),
    (90, 0.03215683),
    (95, 0.04546486),
    (99, 0.06407962),
]

L1_TABLE = LEVEL_TABLE
L2_TABLE = LEVEL_TABLE
L3_TABLE = LEVEL_TABLE
L4_TABLE = LEVEL_TABLE

# -- R2 Decay1 half-life (ms) --
# Median across L2 values. Fitted: t = 18744.99 * exp(-0.11161 * R) + 1.00
R2_TIME_TABLE = [
    (10, 6138.80),
    (20, 2031.70),
    (30, 609.50),
    (40, 255.00),
    (50, 79.70),
    (60, 26.60),
    (70, 10.10),
    (80, 3.00),
    (90, 1.10),
    (99, 0.50),
]

# -- R3 Decay2 half-life (ms) --
# Median across L3 values. Fitted: t = 18948.76 * exp(-0.10829 * R) + 0.00
R3_TIME_TABLE = [
    (10, 6409.40),
    (20, 2215.20),
    (30, 670.60),
    (40, 255.70),
    (50, 81.10),
    (60, 27.30),
    (70, 11.10),
    (80, 3.20),
    (90, 2.00),
    (99, 0.80),
]

# -- R4 Release time (T10, ms) --
# Fitted: t = 2672694.50 * exp(-0.20066 * R) + 0.10
R4_TIME_TABLE = [
    (0, 21672.40),
    (5, 43633.40),
    (10, 25457.00),
    (15, 15332.10),
    (20, 9598.10),
    (25, 4849.20),
    (30, 2682.70),
    (35, 1616.70),
    (40, 913.20),
    (45, 542.60),
    (50, 261.40),
    (55, 131.00),
    (60, 58.10),
    (70, 43.40),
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
    return 0.044886 * (10.0 ** ((level - 99) * 0.02918))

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

