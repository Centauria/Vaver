"""Hardware calibration data for DX7 envelope parameters.

Measured from FM-1 hardware (preset 128 SINE, OP6) with:
  scripts/calibrate_eg.py --phase all

Models:
  Level: amp = amp_ref * 10^((L-99) * slope)  (dB-linear)
  Rate:  time_ms = a * exp(-b * R) + c  (exponential decay)
"""
import math


# ---- OutLevel amplitude mapping ----
# OL value ¡ú peak amplitude (float, normalized to [-1,1])
OUTLEVEL_TABLE = [
    (0, 0.00003052),
    (5, 0.00004578),
    (10, 0.00004578),
    (15, 0.00007629),
    (20, 0.00012207),
    (25, 0.00015259),
    (30, 0.00024414),
    (35, 0.00035095),
    (40, 0.00054932),
    (45, 0.00082397),
    (50, 0.00123596),
    (55, 0.00196838),
    (60, 0.00303650),
    (65, 0.00471497),
    (70, 0.00724792),
    (75, 0.01110840),
    (80, 0.01728821),
    (85, 0.02616882),
    (90, 0.04061890),
    (95, 0.06295776),
    (99, 0.08619690),
]

# ---- R1 Attack time ----
# Fitted: time_ms = 16678.82 * exp(-0.10341 * R) + 1.20
# R1_ATTACK_A = 16678.8204
# R1_ATTACK_B = 0.103410
# R1_ATTACK_C = 1.2000
R1_ATTACK_TABLE = [
    (10, 3631.50),
    (15, 2884.74),
    (20, 2801.95),
    (25, 1609.89),
    (30, 954.49),
    (35, 534.83),
    (40, 322.02),
    (45, 201.93),
    (50, 99.52),
    (55, 57.96),
    (60, 32.36),
    (65, 19.39),
    (70, 11.77),
    (75, 5.96),
    (80, 4.04),
    (85, 2.99),
    (90, 2.40),
    (95, 2.40),
    (99, 2.40),
]

# ---- Unified Level -> Amplitude ----
# All four L1-L4 parameters use the same mapping.
# Fitted: amp = 0.054381 * 10^((L-99) * 0.03783)
# = 0.76 dB per level step
# LEVEL_AMP_REF = 0.054381
# LEVEL_AMP_SLOPE = 0.03783
LEVEL_TABLE = [
    (0, 0.00001041),
    (5, 0.00001151),
    (10, 0.00001163),
    (15, 0.00002878),
    (20, 0.00005556),
    (25, 0.00008209),
    (30, 0.00013897),
    (35, 0.00019864),
    (40, 0.00032925),
    (45, 0.00046795),
    (50, 0.00080134),
    (55, 0.00114955),
    (60, 0.00192929),
    (65, 0.00268293),
    (70, 0.00444855),
    (75, 0.00658057),
    (80, 0.01062886),
    (85, 0.01536932),
    (90, 0.02604672),
    (95, 0.03782302),
    (99, 0.05427398),
]

L1_TABLE = LEVEL_TABLE
L2_TABLE = LEVEL_TABLE
L3_TABLE = LEVEL_TABLE
L4_TABLE = LEVEL_TABLE

# ---- R2 Decay1 time ----
# Fitted: time_ms = 11178.53 * exp(-0.10440 * R) + 0.50
# R2_DECAY_A = 11178.5266
# R2_DECAY_B = 0.104403
# R2_DECAY_C = 0.5000
R2_TIME_TABLE = [
    (0, 9999.00),
    (5, 9999.00),
    (10, 4261.50),
    (15, 2901.25),
    (20, 1369.84),
    (25, 895.83),
    (30, 315.28),
    (35, 315.28),
    (40, 185.10),
    (45, 49.77),
    (50, 42.31),
    (55, 41.45),
    (60, 29.02),
    (65, 18.16),
    (70, 11.36),
    (75, 6.35),
    (80, 3.51),
    (85, 2.06),
    (90, 1.34),
    (95, 0.98),
    (99, 0.77),
]

# ---- R3 Decay2 time ----
# Fitted: time_ms = 11052.50 * exp(-0.10109 * R) + 0.66
# R3_DECAY_A = 11052.4985
# R3_DECAY_B = 0.101091
# R3_DECAY_C = 0.6600
R3_TIME_TABLE = [
    (0, 9999.00),
    (5, 9999.00),
    (10, 4364.99),
    (15, 2576.67),
    (20, 1741.61),
    (25, 1088.64),
    (30, 568.25),
    (35, 375.51),
    (40, 210.48),
    (45, 52.22),
    (50, 46.03),
    (55, 39.30),
    (60, 28.55),
    (65, 18.21),
    (70, 11.59),
    (75, 6.39),
    (80, 3.85),
    (85, 2.52),
    (90, 1.79),
    (95, 1.50),
    (99, 1.32),
]

# ---- R4 Release time ----
# Fitted: time_ms = 13055.88 * exp(-0.07304 * R) + 20.80
# R4_RELEASE_A = 13055.8820
# R4_RELEASE_B = 0.073037
# R4_RELEASE_C = 20.8000
R4_TIME_TABLE = [
    (0, 999000.00),
    (5, 999000.00),
    (10, 999000.00),
    (15, 999000.00),
    (20, 999000.00),
    (25, 4081.80),
    (30, 2186.60),
    (35, 1456.20),
    (40, 753.60),
    (45, 502.00),
    (50, 257.70),
    (55, 169.00),
    (60, 113.60),
    (65, 90.60),
    (70, 71.30),
    (75, 57.60),
    (80, 49.50),
    (85, 46.10),
    (90, 44.20),
    (95, 42.80),
    (99, 41.60),
]


def interpolate_table(x: int, table: list[tuple[int, float]]) -> float:
    """Linear interpolation from a table of (x, y) pairs."""
    if x <= table[0][0]:
        return table[0][1]
    if x >= table[-1][0]:
        return table[-1][1]
    for i in range(len(table) - 1):
        x0, y0 = table[i]
        x1, y1 = table[i + 1]
        if x0 <= x <= x1:
            if x1 == x0:
                return y0
            t = (x - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
    return table[-1][1]


# ©¤©¤ Curve-fit accessor functions ©¤©¤

def get_level_amplitude(level: int) -> float:
    """Level to amplitude via dB-linear fit.
    amp = 0.054381 * 10^((level-99) * 0.03783)
    """
    return 0.054381 * (10.0 ** ((level - 99) * 0.03783))

def get_r1_time_ms(rate: int) -> float:
    """R1 time via exponential fit.
    time = 16678.82 * exp(-0.10341 * rate) + 1.20
    """
    return 16678.8204 * math.exp(-0.103410 * rate) + 1.2000

def get_r2_time_ms(rate: int) -> float:
    """R2 time via exponential fit.
    time = 11178.53 * exp(-0.10440 * rate) + 0.50
    """
    return 11178.5266 * math.exp(-0.104403 * rate) + 0.5000

def get_r3_time_ms(rate: int) -> float:
    """R3 time via exponential fit.
    time = 11052.50 * exp(-0.10109 * rate) + 0.66
    """
    return 11052.4985 * math.exp(-0.101091 * rate) + 0.6600

def get_r4_time_ms(rate: int) -> float:
    """R4 time via exponential fit.
    time = 13055.88 * exp(-0.07304 * rate) + 20.80
    """
    return 13055.8820 * math.exp(-0.073037 * rate) + 20.8000


def get_r1_attack_samples(r1: int) -> int:
    """Get attack duration in samples for given R1."""
    return max(1, int(interpolate_table(r1, R1_ATTACK_TABLE) * 44100 / 1000))


def get_r2_sustain(r2: int) -> float:
    """Get sustain level (0-1) for given R2 at L1=99, L2=0.
    DEPRECATED: use get_r2_time_ms() instead.
    """
    return interpolate_table(r2, R2_SUSTAIN_TABLE) if 'R2_SUSTAIN_TABLE' in dir() else 0.0


def get_r3_sustain(r3: int) -> float:
    """Get sustain level (0-1) for given R3 at L1=99, L2=99, L3=0.
    DEPRECATED: use get_r3_time_ms() instead.
    """
    return interpolate_table(r3, R3_SUSTAIN_TABLE) if 'R3_SUSTAIN_TABLE' in dir() else 0.0


def get_r4_release_params(r4: int) -> tuple[int, float]:
    """Get (hold_samples, decay_factor) for given R4.
    Uses time-based model: hold=0, decay_factor computed from release time.
    """
    t_ms = interpolate_table(r4, R4_TIME_TABLE)
    # Convert release time (to 10%) to exponential decay factor
    # 10% = factor^samples ¡ú factor = 0.1^(1/samples)
    samples = max(1, int(t_ms * 44100 / 1000))
    decay_factor = 0.1 ** (1.0 / samples) if samples > 0 else 0.99
    return 0, decay_factor

