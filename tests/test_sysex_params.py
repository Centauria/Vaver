import unittest
import tempfile
import os
from unittest.mock import MagicMock, patch
import numpy as np

from vaver.test.sysex_params import (
    PARAM_TABLE,
    _OP_BASE,
    _OP_FIELD_OFFSETS,
    ALGORITHMS,
    ALGORITHMS_SPEC,
    yaml_to_voice,
    load_yaml_voice,
    set_voice_param,
    get_param_meta,
    iter_all_params,
    DX7Synth,
    DX7_VOICE_SIZE,
    _Env,
    _scale_level,
    _scale_velocity,
    _osc_freq_hz,
    _NOTE_MAP,
    _CURVE_MAP,
    _field_min,
    _field_max,
    LFO,
    LFO_TRIANGLE,
    LFO_SAW_DOWN,
    LFO_SAW_UP,
    LFO_SQUARE,
    LFO_SINE,
    LFO_S_HOLD,
    PitchEnvelope,
    ModulationMatrix,
    OpRoute,
    AlgorithmSpec,
)


def _default_yaml_data():
    """Minimal valid YAML data dict for all required keys."""
    def op_fields():
        return {
            "Rate 1": "50", "Rate 2": "50", "Rate 3": "50", "Rate 4": "50",
            "Level 1": "50", "Level 2": "50", "Level 3": "50", "Level 4": "50",
            "Detune": "0", "FreqCoarse": "1", "FreqFine": "0",
            "OscMode": "Ratio", "A ModSense": "0", "KeyVelocity": "0",
            "Out Level": "50", "L Depth": "0", "R Depth": "0",
            "BreakPoint": "A-1", "L Curve": "-LN", "R Curve": "-LN", "RateScale": "5",
        }
    return {
        "OP1": op_fields(), "OP2": op_fields(), "OP3": op_fields(),
        "OP4": op_fields(), "OP5": op_fields(), "OP6": op_fields(),
        "PIT": {"Rate 1": "50", "Rate 2": "50", "Rate 3": "50", "Rate 4": "50",
                "Level 1": "50", "Level 2": "50", "Level 3": "50", "Level 4": "50"},
        "GLO": {"Algorithm": "19", "Feedback": "0", "Osc Sync": "OFF", "Transpose": "24"},
        "LFO": {"Wave": "Triangle", "Speed": "35", "PMD": "0", "AMD": "0",
                "Delay": "0", "Pitch Sens": "4", "LFO Sync": "OFF", "Osc Sync": "OFF"},
        "ENV": {"Attack": "0", "Decay": "0", "Sustain": "0", "Release": "0"},
        "FX": {"Filter": {"Enabled": "OFF"}, "Reverb": {"Enabled": "OFF"},
               "Delay": {"Enabled": "OFF"}, "Distortion": {"Enabled": "OFF"},
               "Chorus": {"Enabled": "OFF"}, "Phaser": {"Enabled": "OFF"}},
    }


class TestParamTable(unittest.TestCase):
    def test_table_size(self):
        self.assertEqual(len(PARAM_TABLE), 146)

    def test_all_params_in_range(self):
        for pn in PARAM_TABLE:
            self.assertGreaterEqual(pn, 0)
            self.assertLess(pn, 156)

    def test_op_params_count(self):
        for dx7_op in range(1, 7):
            base = _OP_BASE[dx7_op]
            count = sum(1 for pn in PARAM_TABLE if base <= pn < base + 21)
            self.assertEqual(count, 21, f"OP{dx7_op} should have 21 params")

    def test_param_meta_fields(self):
        meta = get_param_meta(0)
        for key in ("name", "min", "max", "screen_op", "dx7_op", "role"):
            self.assertIn(key, meta)

    def test_param_0_is_op6(self):
        meta = get_param_meta(0)
        self.assertEqual(meta["name"], "OP1_Rate_1")
        self.assertEqual(meta["screen_op"], 1)
        self.assertEqual(meta["dx7_op"], 6)

    def test_param_105_is_op1(self):
        meta = get_param_meta(105)
        self.assertEqual(meta["name"], "OP6_Rate_1")
        self.assertEqual(meta["screen_op"], 6)
        self.assertEqual(meta["dx7_op"], 1)

    def test_param_134_is_algorithm(self):
        meta = get_param_meta(134)
        self.assertEqual(meta["name"], "ALGORITHM")
        self.assertEqual(meta["min"], 0)
        self.assertEqual(meta["max"], 31)

    def test_param_135_is_feedback(self):
        meta = get_param_meta(135)
        self.assertEqual(meta["name"], "FEEDBACK")
        self.assertEqual(meta["max"], 7)

    def test_global_params_exist(self):
        for pn in [134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 155]:
            self.assertIn(pn, PARAM_TABLE)

    def test_iter_all_params_sorted(self):
        params = iter_all_params()
        self.assertEqual(params, sorted(params))
        self.assertEqual(params[0], 0)
        self.assertEqual(params[-1], 155)

    def test_unknown_param_raises(self):
        with self.assertRaises(KeyError):
            get_param_meta(200)

    def test_field_min_max(self):
        self.assertEqual(_field_min("BreakPoint"), 0)
        self.assertEqual(_field_max("BreakPoint"), 127)
        self.assertEqual(_field_min("Detune"), 0)
        self.assertEqual(_field_max("Detune"), 14)
        self.assertEqual(_field_min("OscMode"), 0)
        self.assertEqual(_field_max("OscMode"), 1)


class TestYamlConversion(unittest.TestCase):
    def test_yaml_to_voice_size(self):
        voice = yaml_to_voice(_default_yaml_data())
        self.assertEqual(len(voice), DX7_VOICE_SIZE)

    def test_yaml_algorithm_19(self):
        voice = yaml_to_voice(_default_yaml_data())
        self.assertEqual(voice[134], 19)

    def test_yaml_all_ops_on(self):
        voice = yaml_to_voice(_default_yaml_data())
        self.assertEqual(voice[155], 0x3F)

    def test_yaml_op1_maps_to_dx7_op6(self):
        data = _default_yaml_data()
        data["OP1"]["Rate 1"] = "99"
        voice = yaml_to_voice(data)
        # OP1 = DX7 OP6 = base 0
        self.assertEqual(voice[0], 99)

    def test_yaml_op6_maps_to_dx7_op1(self):
        data = _default_yaml_data()
        data["OP6"]["Rate 1"] = "77"
        voice = yaml_to_voice(data)
        # OP6 = DX7 OP1 = base 105
        self.assertEqual(voice[105], 77)

    def test_yaml_detune_signed_mapping(self):
        data = _default_yaml_data()
        data["OP1"]["Detune"] = "-1"
        voice = yaml_to_voice(data)
        # -1 → stored as 6
        self.assertEqual(voice[0 + 13], 6)
        data["OP1"]["Detune"] = "+1"
        voice = yaml_to_voice(data)
        self.assertEqual(voice[0 + 13], 8)
        data["OP1"]["Detune"] = "0"
        voice = yaml_to_voice(data)
        self.assertEqual(voice[0 + 13], 7)

    def test_yaml_breakpoint_note_name(self):
        data = _default_yaml_data()
        data["OP1"]["BreakPoint"] = "A3"
        voice = yaml_to_voice(data)
        self.assertEqual(voice[0 + 8], 57)
        data["OP1"]["BreakPoint"] = "G#2"
        voice = yaml_to_voice(data)
        self.assertEqual(voice[0 + 8], 44)

    def test_load_yaml_voice_from_file(self):
        content = """OP1:
  Rate 1: 99
  Rate 2: 0
  Rate 3: 25
  Rate 4: 0
  Level 1: 99
  Level 2: 75
  Level 3: 0
  Level 4: 0
  Detune: -1
  FreqCoarse: 1
  FreqFine: 0
  OscMode: Ratio
  A ModSense: 0
  KeyVelocity: 0
  Out Level: 82
  L Depth: 0
  R Depth: 10
  BreakPoint: A-1
  L Curve: -LN
  R Curve: -LN
  RateScale: 5
OP2:
  Rate 1: 81
  Rate 2: 58
  Rate 3: 36
  Rate 4: 39
  Level 1: 99
  Level 2: 14
  Level 3: 0
  Level 4: 0
  Detune: -1
  FreqCoarse: 1
  FreqFine: 58
  OscMode: Ratio
  A ModSense: 0
  KeyVelocity: 1
  Out Level: 93
  L Depth: 0
  R Depth: 66
  BreakPoint: A3
  L Curve: -LN
  R Curve: -LN
  RateScale: 5
OP3:
  Rate 1: 81
  Rate 2: 23
  Rate 3: 22
  Rate 4: 45
  Level 1: 99
  Level 2: 78
  Level 3: 0
  Level 4: 0
  Detune: 1
  FreqCoarse: 1
  FreqFine: 0
  OscMode: Ratio
  A ModSense: 0
  KeyVelocity: 2
  Out Level: 99
  L Depth: 0
  R Depth: 0
  BreakPoint: A-1
  L Curve: -LN
  R Curve: -LN
  RateScale: 5
OP4:
  Rate 1: 81
  Rate 2: 25
  Rate 3: 25
  Rate 4: 14
  Level 1: 99
  Level 2: 99
  Level 3: 99
  Level 4: 0
  Detune: 0
  FreqCoarse: 3
  FreqFine: 0
  OscMode: Ratio
  A ModSense: 0
  KeyVelocity: 0
  Out Level: 57
  L Depth: 32
  R Depth: 74
  BreakPoint: G#2
  L Curve: +EX
  R Curve: -LN
  RateScale: 5
OP5:
  Rate 1: 99
  Rate 2: 0
  Rate 3: 25
  Rate 4: 0
  Level 1: 99
  Level 2: 75
  Level 3: 0
  Level 4: 0
  Detune: 2
  FreqCoarse: 1
  FreqFine: 0
  OscMode: Ratio
  A ModSense: 0
  KeyVelocity: 0
  Out Level: 87
  L Depth: 0
  R Depth: 13
  BreakPoint: A-1
  L Curve: -LN
  R Curve: -LN
  RateScale: 5
OP6:
  Rate 1: 81
  Rate 2: 25
  Rate 3: 20
  Rate 4: 48
  Level 1: 99
  Level 2: 82
  Level 3: 0
  Level 4: 0
  Detune: -2
  FreqCoarse: 1
  FreqFine: 0
  OscMode: Ratio
  A ModSense: 0
  KeyVelocity: 2
  Out Level: 99
  L Depth: 85
  R Depth: 0
  BreakPoint: A-1
  L Curve: +EX
  R Curve: -LN
  RateScale: 4
PIT:
  Rate 1: 94
  Rate 2: 67
  Rate 3: 95
  Rate 4: 60
  Level 1: 50
  Level 2: 50
  Level 3: 50
  Level 4: 50
GLO:
  Algorithm: 19
  Feedback: 6
  Osc Sync: ON
  Transpose: 24
LFO:
  Wave: Triangle
  Speed: 35
  PMD: 0
  AMD: 0
  Delay: 0
  Pitch Sens: 4
  LFO Sync: OFF
  Osc Sync: ON
ENV:
  Attack: 0
  Decay: 0
  Sustain: 0
  Release: 0
FX:
  Filter:
    Enabled: OFF
  Reverb:
    Enabled: OFF
  Delay:
    Enabled: OFF
  Distortion:
    Enabled: OFF
  Chorus:
    Enabled: OFF
  Phaser:
    Enabled: OFF
"""
        with tempfile.NamedTemporaryFile(suffix=".yaml", delete=False, mode="w",
                                          encoding="utf-8") as tmp:
            tmp.write(content)
            path = tmp.name
        try:
            voice = load_yaml_voice(path)
            self.assertEqual(len(voice), DX7_VOICE_SIZE)
            self.assertEqual(voice[134], 19)
            self.assertEqual(voice[135], (6 | (1 << 3)))  # Feedback=6, OSC_SYNC=ON
            self.assertEqual(voice[155], 0x3F)
            # OP1 OutLevel should be 82
            self.assertEqual(voice[_OP_BASE[6] + 16], 82)
            # OP6 OutLevel should be 99
            self.assertEqual(voice[_OP_BASE[1] + 16], 99)
        finally:
            os.unlink(path)

    def test_set_voice_param_clamps(self):
        voice = bytearray(DX7_VOICE_SIZE)
        set_voice_param(voice, 0, 100)
        self.assertEqual(voice[0], 99)
        set_voice_param(voice, 134, 31)
        self.assertEqual(voice[134], 31)
        set_voice_param(voice, 0, 200)
        meta = get_param_meta(0)
        self.assertEqual(voice[0], meta["max"])

    def test_set_unknown_param_raises(self):
        voice = bytearray(DX7_VOICE_SIZE)
        with self.assertRaises(ValueError):
            set_voice_param(voice, 200, 50)


class TestDX7Synth(unittest.TestCase):
    def _default_voice(self) -> bytearray:
        voice = bytearray(DX7_VOICE_SIZE)
        # Algorithm 19: indices 0=OP6(mod), 1=OP5(carr), 2=OP4(carr), 3=OP3(carr), 4=OP2(mod), 5=OP1(carr)
        outlevels = {0: 70, 1: 90, 2: 60, 3: 99, 4: 50, 5: 95}
        for dx7_op in range(1, 7):
            base = _OP_BASE[dx7_op]
            algo_idx = dx7_op - 1
            voice[base + 0] = 50   # R1
            voice[base + 1] = 50   # R2
            voice[base + 2] = 50   # R3
            voice[base + 3] = 50   # R4
            voice[base + 4] = 80   # L1
            voice[base + 5] = 40   # L2
            voice[base + 6] = 0    # L3
            voice[base + 7] = 0    # L4
            voice[base + 8] = 36   # BreakPoint C2
            voice[base + 9] = 50   # LDepth
            voice[base + 10] = 50  # RDepth
            voice[base + 11] = 0   # LCurve
            voice[base + 12] = 0   # RCurve
            voice[base + 13] = 7   # Detune center
            voice[base + 14] = 0   # AModSense
            voice[base + 15] = 0   # KeyVelocity
            voice[base + 16] = outlevels[algo_idx]  # OutLevel
            voice[base + 17] = 0   # Ratio mode
            voice[base + 18] = 1   # FreqCoarse
            voice[base + 19] = 0   # FreqFine
            voice[base + 20] = 5   # RateScale
        voice[134] = 19  # Algorithm 19
        voice[135] = 0   # No feedback
        voice[155] = 0x3F  # All ops on
        return voice

    def test_render_produces_audio(self):
        synth = DX7Synth(self._default_voice())
        audio = synth.render(midinote=60, velocity=100, duration=0.5, sr=44100)
        self.assertEqual(audio.dtype, np.float32)
        self.assertGreater(len(audio), 0)
        self.assertGreater(np.max(np.abs(audio)), 1e-6)

    def test_different_algorithms_produce_different_output(self):
        voice_a = self._default_voice()
        voice_b = bytearray(voice_a)
        voice_b[134] = 1
        synth_a = DX7Synth(voice_a)
        synth_b = DX7Synth(voice_b)
        audio_a = synth_a.render(midinote=60, velocity=100, duration=0.5, sr=44100)
        audio_b = synth_b.render(midinote=60, velocity=100, duration=0.5, sr=44100)
        min_len = min(len(audio_a), len(audio_b))
        diff = np.mean(np.abs(audio_a[:min_len] - audio_b[:min_len]))
        self.assertGreater(diff, 1e-7)

    def test_algorithm_19_voice_renders(self):
        voice = self._default_voice()
        voice[134] = 19
        synth = DX7Synth(voice)
        audio = synth.render(midinote=60, velocity=100, duration=0.5, sr=44100)
        self.assertGreater(np.max(np.abs(audio)), 1e-6)

    def test_algorithm_change_affects_output(self):
        voice = self._default_voice()
        voice[134] = 1  # Algorithm 1
        synth_a = DX7Synth(voice)
        audio_a = synth_a.render(midinote=60, velocity=100, duration=0.5, sr=44100)

        voice[134] = 19  # Algorithm 19
        synth_b = DX7Synth(voice)
        audio_b = synth_b.render(midinote=60, velocity=100, duration=0.5, sr=44100)

        min_len = min(len(audio_a), len(audio_b))
        diff = np.mean(np.abs(audio_a[:min_len] - audio_b[:min_len]))
        self.assertGreater(diff, 1e-7)

    def test_outlevel_change_affects_rms(self):
        voice = self._default_voice()
        # DX7 OP1 (index 6) is a carrier in Algo 19; higher raw outlevel = louder
        voice[_OP_BASE[6] + 16] = 20  # DX7 OP1 OutLevel = 20 (quieter)
        synth_low = DX7Synth(voice)
        audio_low = synth_low.render(midinote=60, velocity=100, duration=0.5, sr=44100)

        voice[_OP_BASE[6] + 16] = 99  # DX7 OP1 OutLevel = 99 (louder)
        synth_high = DX7Synth(voice)
        audio_high = synth_high.render(midinote=60, velocity=100, duration=0.5, sr=44100)

        rms_low = float(np.sqrt(np.mean(audio_low ** 2)))
        rms_high = float(np.sqrt(np.mean(audio_high ** 2)))
        self.assertGreater(rms_high, rms_low * 1.05)


class TestHelperFunctions(unittest.TestCase):
    def test_scale_velocity(self):
        result = _scale_velocity(100, 0)
        self.assertGreaterEqual(result, 0)

    def test_osc_freq_ratio(self):
        freq = _osc_freq_hz(60, 0, 1, 0, 7)
        self.assertGreater(freq, 0)

    def test_osc_freq_fixed(self):
        freq = _osc_freq_hz(60, 1, 1, 50, 7)
        self.assertGreater(freq, 0)

    def test_note_map_common_notes(self):
        self.assertEqual(_NOTE_MAP["A-1"], 9)
        self.assertEqual(_NOTE_MAP["A3"], 57)
        self.assertEqual(_NOTE_MAP["C4"], 60)
        self.assertEqual(_NOTE_MAP["G#2"], 44)

    def test_curve_map(self):
        self.assertEqual(_CURVE_MAP["-LN"], 0)
        self.assertEqual(_CURVE_MAP["-EX"], 1)
        self.assertEqual(_CURVE_MAP["+LN"], 2)
        self.assertEqual(_CURVE_MAP["+EX"], 3)

    def test_env_scale_outlevel_low(self):
        from vaver.test.sysex_params import _scale_outlevel
        self.assertEqual(_scale_outlevel(0), 0)

    def test_env_scale_outlevel_high(self):
        from vaver.test.sysex_params import _scale_outlevel
        self.assertEqual(_scale_outlevel(20), 48)
        self.assertEqual(_scale_outlevel(99), 127)

    def test_sin_lookup_bounds(self):
        import math
        for phase in [0.0, 0.25, 0.5, 0.75, 1.0]:
            y = math.sin(2.0 * math.pi * phase)
            self.assertGreaterEqual(y, -1.0)
            self.assertLessEqual(y, 1.0)

    def test_algorithm_count(self):
        self.assertEqual(len(ALGORITHMS), 32)


class TestAlgorithm19Routing(unittest.TestCase):
    def test_algo19_flags(self):
        expected = [0xC1, 0x14, 0x14, 0x01, 0x11, 0x14]
        self.assertEqual(ALGORITHMS[18], expected)

    def test_op0_feedback_writes_bus1(self):
        flags = ALGORITHMS[18][0]
        self.assertTrue(bool(flags & 0xC0))  # FB_IN | FB_OUT
        self.assertEqual(flags & 0x03, 0x01)  # outbus = 1 (buf_[0])

    def test_op3_writes_to_bus1_no_input(self):
        flags = ALGORITHMS[18][3]
        inbus = (flags >> 4) & 3
        outbus = flags & 3
        self.assertEqual(inbus, 0)    # no input bus
        self.assertEqual(outbus, 1)   # writes to bus1

    def test_ops_1_2_5_add_to_output(self):
        for idx in [1, 2, 5]:
            flags = ALGORITHMS[18][idx]
            inbus = (flags >> 4) & 3
            outbus = flags & 3
            self.assertEqual(inbus, 1)     # reads from bus1
            self.assertEqual(outbus, 0)    # writes to main output
            self.assertTrue(bool(flags & 0x04))  # OUT_BUS_ADD


class TestLFO(unittest.TestCase):
    def test_configure_sets_delta(self):
        lfo = LFO(sr=44100)
        lfo.configure(rate=50, delay=0, waveform=LFO_SINE, sync=False)
        self.assertGreater(lfo.delta, 0)

    def test_keydown_resets_phase(self):
        lfo = LFO(sr=44100)
        lfo.configure(rate=50, delay=0)
        lfo.keydown()
        self.assertEqual(lfo.phase, (1 << 31) - 1)

    def test_render_returns_correct_length(self):
        lfo = LFO(sr=44100)
        lfo.configure(rate=50, delay=0, waveform=LFO_SINE, sync=False)
        lfo.keydown()
        out = lfo.render(100)
        self.assertEqual(len(out), 100)

    def test_render_sine_in_range(self):
        lfo = LFO(sr=44100)
        lfo.configure(rate=50, delay=0, waveform=LFO_SINE, sync=False)
        lfo.keydown()
        out = lfo.render(1000)
        self.assertTrue(np.all(out >= -1.0))
        self.assertTrue(np.all(out <= 1.0))

    def test_render_triangle(self):
        lfo = LFO(sr=44100)
        lfo.configure(rate=50, delay=0, waveform=LFO_TRIANGLE, sync=False)
        lfo.keydown()
        out = lfo.render(1000)
        self.assertTrue(np.all(out >= -1.0))
        self.assertTrue(np.all(out <= 1.0))

    def test_render_square(self):
        lfo = LFO(sr=44100)
        lfo.configure(rate=50, delay=0, waveform=LFO_SQUARE, sync=False)
        lfo.keydown()
        out = lfo.render(1000)
        self.assertTrue(np.all(out >= -1.0))
        self.assertTrue(np.all(out <= 1.0))

    def test_delay_fade_in(self):
        lfo = LFO(sr=44100)
        lfo.configure(rate=50, delay=10, waveform=LFO_SINE, sync=False)
        lfo.keydown()
        out = lfo.render(50000)
        # Output should start near 0 and increase
        self.assertLess(np.abs(out[0]), 0.1)
        self.assertGreater(np.abs(out[-1]), 0.5)


class TestPitchEnvelope(unittest.TestCase):
    def test_center_level_is_zero(self):
        pe = PitchEnvelope(sr=44100)
        pe.configure([0, 0, 0, 0], [50, 50, 50, 50])
        pe.keydown(True)
        for _ in range(1000):
            sample = pe.getsample()
        # Should stay at 0
        self.assertAlmostEqual(sample / (1 << 19), 0.0, places=2)

    def test_level_0_moves_down(self):
        pe = PitchEnvelope(sr=44100)
        pe.configure([50, 0, 0, 0], [0, 50, 50, 50])
        pe.keydown(True)
        sample = pe.getsample()
        self.assertLess(sample, 0)

    def test_level_99_moves_up(self):
        pe = PitchEnvelope(sr=44100)
        pe.configure([50, 0, 0, 0], [99, 50, 50, 50])
        pe.keydown(True)
        sample = pe.getsample()
        self.assertGreater(sample, 0)

    def test_keydown_restarts(self):
        pe = PitchEnvelope(sr=44100)
        pe.configure([50, 0, 0, 0], [99, 50, 50, 50])
        pe.keydown(True)
        sample1 = pe.getsample()
        pe.keydown(False)
        sample2 = pe.getsample()
        pe.keydown(True)
        sample3 = pe.getsample()
        # After keydown(true), should start moving up again
        self.assertGreater(sample3, sample2)


class TestAlgorithmSpec(unittest.TestCase):
    def test_algo_spec_count(self):
        self.assertEqual(len(ALGORITHMS_SPEC), 32)

    def test_algo19_spec(self):
        spec = ALGORITHMS_SPEC[18]  # algo 19
        self.assertEqual(spec.id, 19)
        self.assertEqual(len(spec.ops), 6)
        # Carriers: ops with add flag (outbus=0, add=1)
        self.assertIn(1, spec.carriers)  # OP5
        self.assertIn(2, spec.carriers)  # OP4
        self.assertIn(5, spec.carriers)  # OP1
        self.assertEqual(spec.ops[4].role, "modulator")  # OP2
        self.assertTrue(spec.ops[0].feedback)  # OP6 has feedback

    def test_algo1_spec(self):
        spec = ALGORITHMS_SPEC[0]  # algo 1
        self.assertEqual(spec.id, 1)
        # Algo 1: carriers are ops with add flag
        # [0xC1, 0x11, 0x11, 0x14, 0x01, 0x14]
        # 0x14 = carrier (outbus=0, add=1) at indices 3, 5
        self.assertEqual(len(spec.carriers), 2)
        self.assertIn(3, spec.carriers)
        self.assertIn(5, spec.carriers)


class TestModulationMatrix(unittest.TestCase):
    def test_pitch_mod_with_zero_pmd(self):
        mm = ModulationMatrix(pmd=0, pms=[3] * 6)
        result = mm.compute_pitch_mod(lfo_val=0.0, lfo_delay=1.0, pitch_env=0.0)
        self.assertAlmostEqual(result, 0.0, places=3)

    def test_amp_mod_with_zero_amd(self):
        mm = ModulationMatrix(amd=0)
        result = mm.compute_amp_mod(lfo_val=0.0, lfo_delay=1.0)
        self.assertAlmostEqual(result, 0.0, places=3)

    def test_apply_to_operator_pitch(self):
        mm = ModulationMatrix(pmd=50, pms=[3] * 6, ams=[0] * 6)
        phase_inc, gain_scale = mm.apply_to_operator(0, 1.0, 0.5, 0.0)
        # pitch_mod=0.5, pms=3 should increase phase_inc
        self.assertGreater(phase_inc, 1.0)
        self.assertAlmostEqual(gain_scale, 1.0)

    def test_apply_to_operator_amp(self):
        mm = ModulationMatrix(pmd=0, pms=[0] * 6, ams=[2] * 6)
        phase_inc, gain_scale = mm.apply_to_operator(0, 1.0, 0.0, 0.5)
        self.assertAlmostEqual(phase_inc, 1.0)
        self.assertLess(gain_scale, 1.0)  # amp mod should reduce gain


if __name__ == "__main__":
    unittest.main()
