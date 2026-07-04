# Settings for each preset, Press `EDIT` shows:

OP1-OP6:
  - Rate 1-4: 0-99
  - Level 1-4: 0-99
  - Detune: -7 to +7
  - FreqCoarse: 0-31
  - FreqFine: 0-99
  - OscMode: {Ratio, Fix}
  - A ModSense: 0-3
  - KeyVelocity: 0-7
  - Out Level: 0-99
  - L Depth: 0-99
  - R Depth: 0-99
  - BreakPoint: A-1 to C7
  - L Curve: {-LN, -EX, +LN, +EX}
  - R Curve: {-LN, -EX, +LN, +EX}
  - RateScale: 0-7

PitchEnvelope:
  - Rate 1-4: 0-99
  - Level 1-4: 0-99

Globe:
  - Algorithm: 1-32
  - Feedback: 0-7
  - Osc Sync: {OFF, ON}
  - Transpose: 0-48 (default=24)

# Press `LFO` shows:

LFO:
  - Wave: {Triangle, Saw Down, Saw Up, Square, Sine, S&Hold}
  - Speed: 0-99
  - PMD: 0-99
  - AMD: 0-99
  - Delay: 0-99
  - Pitch Sens: 0-7
  - Lfo Sync: {OFF, ON}
  - Osc Sync: {OFF, ON}


# Press `ENV` shows:

menu in ENV does not show values, but a discrete slide

ENV:
  - Attack: 0-8
  - Decay: 0-8
  - Sustain: 0-8
  - Release: 0-8

# Press `FX` shows:

FX:
  - Filter:
    - Type: {Low Pass, Band Pass, High Pass}
    - Cutoff: 100-20000 (nonlinear)
    - Q: 0:10:100
    - Enabled: {OFF, ON}
  - Reverb: 
    - Type: {Room, Hall, Plate}
    - Decay: 0:10:100
    - Mix: 0:10:100
    - Enabled: {OFF, ON}
  - Delay:
    - Decay: 0:10:100
    - Rate: 0:10:100
    - Mix: 0:10:100
    - Enabled: {OFF, ON}
  - Distortion:
    - Gain: 0:10:100
    - Tone: 0:10:100
    - Level: 0:10:100
    - Enabled: {OFF, ON}
  - Chorus:
    - Freq: 0:10:100
    - Depth: 0:10:100
    - Mix: 0:10:100
    - Enabled: {OFF, ON}
  - Phaser:
    - Freq: 0:10:100
    - Depth: 0:10:100
    - Mix: 0:10:100
    - Enabled: {OFF, ON}
