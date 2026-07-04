"""Hardware calibration data for DX7 envelope parameters.

Measured from FM-1 hardware (preset 127/128) with extreme configurations.
"""
import math

# R1 Attack time (10%-90% rise, ms) at L1=99, R2=99, L2=0
# Measured from FM-1 hardware (preset 127/128) with PC+param method
R1_ATTACK_TABLE = [
    (0, 5000), (10, 4000), (20, 959), (30, 606),
    (40, 319), (50, 97), (60, 31), (70, 11),
    (80, 4), (90, 2), (99, 2),
]

# R2 Decay1 sustain level at L1=99, L2=0, R1=99, R4=71
R2_SUSTAIN_TABLE = [
    (0, 0.066), (10, 0.058), (20, 0.039), (30, 0.009),
    (40, 0.000), (50, 0.000), (60, 0.000), (70, 0.000),
    (80, 0.000), (90, 0.000), (99, 0.000),
]

# R3 Decay2 sustain level at L1=99, L2=99, L3=0, R1=99, R2=0, R4=71
# Calibrated from FM-1 hardware with preset reload fix (L1=99,L2=99,R2=0,L3=0,0.7s note)
R3_SUSTAIN_TABLE = [
    (0, 0.8741), (10, 0.8024), (20, 0.7701), (27, 0.5574),
    (30, 0.5225), (40, 0.1837), (50, 0.0067), (60, 0.0003),
    (70, 0.0004), (80, 0.0004), (90, 0.0004), (99, 0.0004),
]

# R4 Release: hold samples + decay rate
# R4=0: hold ~1800, decay ~0.9998
# R4=99: hold 0, decay ~0.995
R4_HOLD_TABLE = [
    (0, 1800), (20, 1600), (40, 1400), (60, 1200),
    (80, 1000), (99, 0),
]
R4_DECAY_TABLE = [
    (0, 0.9998), (20, 0.9997), (40, 0.9996), (60, 0.9995),
    (80, 0.9994), (99, 0.9950),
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


def get_r1_attack_samples(r1: int) -> int:
    """Get attack duration in samples for given R1."""
    return max(1, int(interpolate_table(r1, R1_ATTACK_TABLE) * 44100 / 1000))


def get_r2_sustain(r2: int) -> float:
    """Get sustain level (0-1) for given R2 at L1=99, L2=0."""
    return interpolate_table(r2, R2_SUSTAIN_TABLE)


def get_r3_sustain(r3: int) -> float:
    """Get sustain level (0-1) for given R3 at L1=99, L2=99, L3=0."""
    return interpolate_table(r3, R3_SUSTAIN_TABLE)


def get_r4_release_params(r4: int) -> tuple[int, float]:
    """Get (hold_samples, decay_factor) for given R4."""
    hold = int(interpolate_table(r4, R4_HOLD_TABLE))
    decay = interpolate_table(r4, R4_DECAY_TABLE)
    return hold, decay
