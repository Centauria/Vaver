"""Hardware calibration data for DX7 envelope parameters.

Measured from FM-1 hardware (preset 128 SINE, OP6) with:
  scripts/calibrate_eg.py --phase all

Models:
  Level: amp = amp_ref * 10^((L-99) * slope)  (dB-linear)
  Rate:  time_ms = a * exp(-b * R) + c  (exponential decay)
"""
import math


# ---- OutLevel amplitude mapping ----
# OL value �� peak amplitude (float, normalized to [-1,1])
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
# Measured 2026-07-05 with RMS envelope (0.5ms window).
# Values are 10-90% rise time (ms).
# R1=0-32: too slow for 6s recordings, search window issue, TBD.
# R1=33-70: measured within 300ms search window, reliable.
# R1=71-99: calibrated values were at measurement floor (0.5ms RMS window).
#   HW 128 SINE comparison shows R1=99 attack ~6ms 10-90% rise,
#   so R1=80-99 corrected by linear interpolation R1=70(12ms)->R1=99(6ms).
R1_ATTACK_TABLE = [
    (0, 9999.00),
    (5, 9999.00),
    (10, 9999.00),
    (15, 9999.00),
    (20, 9999.00),
    (25, 9999.00),
    (30, 9999.00),
    (33, 278.50),
    (35, 287.50),
    (40, 282.90),
    (45, 239.00),
    (50, 145.00),
    (55, 49.70),
    (60, 35.40),
    (65, 20.10),
    (70, 11.80),
    (75, 10.30),
    (80, 8.60),
    (85, 7.20),
    (90, 5.80),
    (95, 5.30),
    (99, 6.00),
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
# Measured 2026-07-05 with RMS envelope + half-life detection.
# Values are half-life (ms) for exponential decay.
# R2=0-40: plateau at ~40ms.
# R2=50+: monotonically decreasing.
R2_TIME_TABLE = [
    (0, 40.00),
    (5, 40.00),
    (10, 40.00),
    (15, 40.00),
    (20, 36.00),
    (25, 40.00),
    (30, 37.00),
    (35, 40.00),
    (40, 36.00),
    (45, 33.00),
    (50, 30.00),
    (55, 24.00),
    (60, 18.00),
    (65, 14.00),
    (70, 10.00),
    (75, 6.50),
    (80, 3.00),
    (85, 1.80),
    (90, 1.20),
    (95, 0.80),
    (99, 0.50),
]

# ---- R3 Decay2 time ----
# Inferred from 128 SINE HW: R3=27 half-life ~17ms vs R2=10 half-life 40ms.
# R3 appears ~2.2x faster than R2 (scale factor 0.46).
# TODO: run r3Grid to verify independently.
R3_TIME_TABLE = [
    (0, 18.40),
    (5, 18.40),
    (10, 18.40),
    (15, 18.40),
    (20, 16.56),
    (25, 18.40),
    (30, 17.02),
    (35, 18.40),
    (40, 16.56),
    (45, 15.18),
    (50, 13.80),
    (55, 11.04),
    (60, 8.28),
    (65, 6.44),
    (70, 4.60),
    (75, 2.99),
    (80, 1.38),
    (85, 0.83),
    (90, 0.55),
    (95, 0.37),
    (99, 0.23),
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


# ���� Curve-fit accessor functions ����

def get_level_amplitude(level: int) -> float:
    """Level to amplitude via dB-linear fit.
    amp = 0.054381 * 10^((level-99) * 0.03783)
    """
    return 0.054381 * (10.0 ** ((level - 99) * 0.03783))

def get_r1_time_ms(rate: int) -> float:
    """R1 10-90% rise time via interpolated table.
    Measured 2026-07-05 with RMS envelope method.
    """
    return interpolate_table(rate, R1_ATTACK_TABLE)

def get_r2_time_ms(rate: int) -> float:
    """R2 half-life via interpolated table.
    Measured 2026-07-05 with RMS envelope method.
    """
    return interpolate_table(rate, R2_TIME_TABLE)

def get_r3_time_ms(rate: int) -> float:
    """R3 half-life via interpolated table.
    Assumed same as R2 (unmeasured). TODO: run r3Grid.
    """
    return interpolate_table(rate, R3_TIME_TABLE)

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
    # 10% = factor^samples �� factor = 0.1^(1/samples)
    samples = max(1, int(t_ms * 44100 / 1000))
    decay_factor = 0.1 ** (1.0 / samples) if samples > 0 else 0.99
    return 0, decay_factor

