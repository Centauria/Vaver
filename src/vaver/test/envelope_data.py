"""Hardware calibration data for DX7 envelope parameters.

Measured from FM-1 hardware (preset 128 SINE, OP6) with:
  scripts/calibrate_lineout.py (Line Out analog path)

Models:
  Level: amp = amp_ref * 10^((L-99) * slope)  (dB-linear)
  Rate:  time_ms = a * exp(-b * R) + c  (exponential decay)
"""
import math


# -- R1 Attack time (total ramp duration, ms = onset-to-peak) --
# Measured via attack-only config (R2=R3=R4=99, L1=99, L2=L3=L4=0) with
# Hilbert envelope extraction. This is the TOTAL ramp time (0%→100%),
# NOT 10-90% rise time. The SIM uses it directly as attack_rise_ms.
# scripts/measure_attack_ramp.py
R1_ATTACK_TABLE = [
    (0, 31854.1),
    (5, 18196.3),
    (10, 10604.0),
    (15, 6359.8),
    (20, 3974.7),
    (25, 1983.4),
    (30, 1135.1),
    (35, 660.7),
    (40, 395.5),
    (45, 247.7),
    (50, 122.4),
    (55, 70.6),
    (60, 39.8),
    (65, 23.5),
    (70, 14.1),
    (75, 7.0),
    (80, 3.9),
    (85, 2.1),
    (90, 1.9),
    (95, 1.9),
    (99, 1.9),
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


# -- R2 Decay1 half-life (ms) --
# Re-calibrated via dB-slope method (scripts/recalib_v2.py).
# HW decay is perfectly linear in amplitude-dB space (R²=1.0000).
# Half-life = 6.02 dB / |slope| (amplitude dB, NOT power dB).
# Note: 20*log10(0.5) = -6.02 dB, not -3.01 dB.
R2_TIME_TABLE = [
    (10, 7928.2),
    (15, 4757.0),
    (20, 2973.2),
    (25, 1486.6),
    (30, 849.4),
    (35, 495.6),
    (40, 297.2),
    (45, 186.0),
    (50, 92.8),
    (55, 53.0),
    (60, 31.0),
    (65, 18.6),
    (70, 11.6),
    (75, 5.8),
    (80, 3.4),
    (85, 2.0),
    (90, 1.2),
    (95, 1.0),
    (99, 0.8),
]

# -- R3 Decay2 half-life (ms) --
# Same rate curve as R2.
R3_TIME_TABLE = [
    (10, 7928.2),
    (15, 4757.0),
    (20, 2973.2),
    (25, 1486.6),
    (30, 849.4),
    (35, 495.6),
    (40, 297.4),
    (45, 186.0),
    (50, 92.8),
    (55, 53.0),
    (60, 31.0),
    (65, 18.6),
    (70, 11.6),
    (75, 5.8),
    (80, 3.4),
    (85, 2.0),
    (90, 1.2),
    (95, 1.0),
    (99, 0.8),
]

# -- R4 Release half-life (ms) --
# Same rate curve as R2/R3. Stores half-life directly.
R4_TIME_TABLE = [
    (10, 7927.4),
    (15, 4756.4),
    (20, 2973.0),
    (25, 1486.4),
    (30, 849.2),
    (35, 495.4),
    (40, 297.4),
    (45, 186.0),
    (50, 93.0),
    (55, 53.2),
    (60, 31.0),
    (65, 18.6),
    (70, 11.6),
    (75, 5.8),
    (80, 3.4),
    (85, 2.0),
    (90, 1.4),
    (95, 1.0),
    (99, 1.0),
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
    """Level (0-99) -> amplitude via exponential fit.

    Fitted from high-SNR LEVEL_TABLE data (L=35-99):
      log10(amp) = -4.491415 + 0.037171 * L
    => amp = 10^(-4.491415 + 0.037171*L)
    => 0.7434 dB per level step (vs 0.70 in the older fit)

    This is more accurate than the old 0.03508 slope (0.70 dB/step), which
    underestimated the dB-per-step by ~6%. The improvement is verified
    against HW release floor measurements across 8 test cases (avg residual
    0.4 dB vs 2.0 dB for the old fit).
    """
    return 10.0 ** (-4.491415 + 0.037171 * level)


# dB per level step (from the exponential fit above)
DB_PER_LEVEL_STEP = 0.7434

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

