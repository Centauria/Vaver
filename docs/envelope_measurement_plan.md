# FM-1 Envelope Parameter Measurement Plan

## Goal
Calibrate the relationship between DX7 EG parameters (R1-R4, L1-L4) and the actual audio envelope for each operator in the FM-1 hardware.

## Current Status
- Release model: hold + exponential decay (calibrated for R4=71)
- Attack model: exponential approach (needs verification)
- Decay1/Decay2 model: exponential decay (needs verification)
- Level scaling: linear mapping from DX7 level to amplitude

## Measurement Strategy

### Phase 1: Release (R4) Calibration
**Preset**: 128 SINE (only OP6 active, R4=71)
**Method**:
1. Record hardware release for R4=71 (done)
2. Vary R4 from 0 to 99 in steps of 10
3. For each R4, record HW and SIM release
4. Measure: hold duration, half-life, 90% decay time
5. Fit formula: `hold_samples = f(R4)`, `decay_rate = f(R4)`

**Expected**: 
- R4=0: very long hold, slow decay
- R4=99: no hold, fast decay
- R4=71: hold ~1800 samples, half-life ~384 samples

### Phase 2: Decay1 (R2) Calibration
**Preset**: 128 SINE with R2 varied
**Method**:
1. Set L1=99, L2=50 (50% drop)
2. Vary R2 from 0 to 99
3. Measure time to reach L2
4. Fit formula: `tau = f(R2)`

### Phase 3: Decay2 (R3) Calibration
**Preset**: 128 SINE with R3 varied
**Method**:
1. Set L1=99, L2=88, L3=50
2. Vary R3 from 0 to 99
3. Measure time to reach L3 after reaching L2
4. Fit formula: `tau = f(R3)`

### Phase 4: Attack (R1) Calibration
**Preset**: 128 SINE with R1 varied
**Method**:
1. Set L1=99
2. Vary R1 from 0 to 99
3. Measure time to reach 90% of L1
4. Fit formula: `attack_time = f(R1)`

### Phase 5: Level (L1-L4) Calibration
**Preset**: 128 SINE with L1-L4 varied
**Method**:
1. For each level parameter, set to 0, 50, 99
2. Measure peak amplitude in SIM and HW
3. Fit formula: `amplitude = f(level)`

## Implementation

### Measurement Script
```python
# scripts/measure_envelope.py
# Records hardware and SIM for each parameter variation
# Outputs: CSV with parameter, measured value, SIM value, error
```

### Automated Sweep
```bash
# Use existing CLI:
uv run vaver test sysex-params --yaml 128 SINE.yaml --from-param 0 --to-param 155
```

## Next Steps
1. Implement measurement script for R4 calibration
2. Run hardware measurements for R4=0,10,20,...,99
3. Fit release model formula
4. Repeat for R1, R2, R3, L1-L4
5. Update `_Env` class with calibrated formulas
6. Re-run full automated sweep

## Open Questions
- Is the release hold universal across all algorithms, or only for carriers?
- Does the hold duration depend on the operator's outlevel?
- Are there interactions between rate and level scaling?
