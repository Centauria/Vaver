"""Render SIM equivalents of shape experiments for direct HW comparison.

Usage:
  uv run python scripts/render_shape_experiments.py --render
  uv run python scripts/render_shape_experiments.py --compare
  uv run python scripts/render_shape_experiments.py --render --compare
"""
from __future__ import annotations

import argparse
import glob
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from scipy.io import wavfile
from scipy import signal as sp_signal

from vaver.test.sysex_params import DX7Synth
from vaver.test.envelope_data import (
    LEVEL_TABLE, interpolate_table, get_level_amplitude,
)


OUTPUT_DIR = "results/shape_experiments"
SR = 44100


def make_voice(r1=99, r2=50, r3=50, r4=50,
               l1=99, l2=50, l3=50, l4=0, ol=127):
    """Build a single-OP voice (OP6 only, algorithm 32)."""
    voice = np.zeros(156, dtype=np.int32)
    voice[134] = 32  # algorithm 32
    voice[135] = 0   # feedback off
    for i in range(126, 134):
        voice[i] = 99 if i < 130 else 50  # pitch EG instant
    voice[137] = 0  # LFO off
    voice[142] = 0
    voice[138] = 0

    # All OPs silent except OP6
    for op in range(6):
        base = op * 21  # DX7 OP layout: OP6=0, OP5=21, ..., OP1=105
        voice[base + 20] = 0
        voice[base + 14] = 0
        voice[base + 15] = 0
        voice[base + 8] = 60
        voice[base + 9] = 99
        voice[base + 10] = 99
        voice[base + 11] = 0
        voice[base + 12] = 0
        voice[base + 16] = 0
        voice[base + 17] = 1
        voice[base + 18] = 1
        voice[base + 19] = 0
        voice[base + 13] = 7

    # OP6 active carrier (DX7 OP1, base=105)
    op6_base = 5 * 21  # = 105
    voice[op6_base + 0] = r1
    voice[op6_base + 1] = r2
    voice[op6_base + 2] = r3
    voice[op6_base + 3] = r4
    voice[op6_base + 4] = l1
    voice[op6_base + 5] = l2
    voice[op6_base + 6] = l3
    voice[op6_base + 7] = l4
    voice[op6_base + 16] = ol
    voice[op6_base + 17] = 0
    voice[op6_base + 18] = 16
    voice[op6_base + 20] = 0
    voice[op6_base + 13] = 7
    voice[op6_base + 14] = 0
    voice[op6_base + 15] = 0
    return bytearray(voice.tolist())


def render(voice, duration, note_off_time=None) -> np.ndarray:
    """Render voice to float64 array (raw synth output, unscaled)."""
    synth = DX7Synth(voice)
    return synth.render(
        60, 100,
        duration=duration,
        sr=SR,
        output_gain=1.0,
        note_off_time=note_off_time,
    )


# ── Experiment configurations ────────────────────────────────────────────────

EXPERIMENTS = {
    "attack_fast": {
        "voice": make_voice(r1=99, l1=99, r2=0, l2=99, ol=99),
        "duration": 0.5,
        "note_off": None,
    },
    "attack_med": {
        "voice": make_voice(r1=50, l1=99, r2=0, l2=99, ol=99),
        "duration": 1.0,
        "note_off": None,
    },
    "attack_lowlv": {
        "voice": make_voice(r1=99, l1=50, r2=0, l2=50, ol=99),
        "duration": 0.5,
        "note_off": None,
    },
    "decay_r2_10": {
        "voice": make_voice(r1=99, l1=99, r2=10, l2=0, r3=0, l3=0, ol=99),
        "duration": 10.0,
        "note_off": None,
    },
    "decay_r2_50": {
        "voice": make_voice(r1=99, l1=99, r2=50, l2=0, r3=0, l3=0, ol=99),
        "duration": 4.0,
        "note_off": None,
    },
    "release_r4_71": {
        "voice": make_voice(r1=99, l1=99, r2=0, l2=99, r4=71, ol=99),
        "duration": 3.0,
        "note_off": 1.0,
    },
    "release_r4_50": {
        "voice": make_voice(r1=99, l1=99, r2=0, l2=99, r4=50, ol=99),
        "duration": 3.0,
        "note_off": 1.0,
    },
}


def render_all(experiment=None):
    """Render SIM experiments to WAV (for manual comparison/playback)."""
    exps = EXPERIMENTS.items() if experiment is None \
        else [(experiment, EXPERIMENTS[experiment])]
    for name, cfg in exps:
        audio = render(cfg["voice"], cfg["duration"], cfg.get("note_off"))
        # Scale for playback: typical output gain ~0.08
        audio_play = (audio * 200000).astype(np.int16)
        path = os.path.join(OUTPUT_DIR, f"sim_{name}.wav")
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        wavfile.write(path, SR, audio_play)
        print(f"  {name}: {len(audio)} samples -> {path}")


# ── Comparison ──────────────────────────────────────────────────────────────


def extract_envelope(x: np.ndarray) -> np.ndarray:
    return np.abs(sp_signal.hilbert(x))


def smooth_env(env: np.ndarray, win_ms: float = 0.2) -> np.ndarray:
    sigma = max(1, int(win_ms / 1000 * SR))
    size = int(sigma * 4) | 1
    kernel = sp_signal.windows.gaussian(size, sigma)
    kernel /= kernel.sum()
    return np.convolve(env, kernel, mode="same")


def load_wav(path: str) -> np.ndarray:
    sr, frames = wavfile.read(path)
    if frames.ndim == 2:
        frames = frames.mean(axis=1)
    return frames.astype(np.float64) / 32768.0


def find_sustain_or_peak(env: np.ndarray, sr: int = 44100):
    """Find the best reference level: either a flat sustain region, or peak.

    Returns (level, is_sustain) where is_sustain indicates if it's a flat region.
    """
    # First try to find a flat sustain region in first half
    mid = min(len(env) // 2, int(sr * 3))  # up to 3s
    if mid > int(sr * 0.3):
        window = int(0.1 * sr)
        best_flatness = float('inf')
        best_idx = 0
        for i in range(int(0.05 * sr), mid - window, window // 2):
            seg = env[i:i + window]
            if np.mean(seg) < 1e-10:
                continue
            flatness = np.std(seg) / max(np.mean(seg), 1e-10)
            if flatness < best_flatness:
                best_flatness = flatness
                best_idx = i

        if best_flatness < 0.05:  # <5% variation = flat
            level = float(np.mean(env[best_idx:best_idx + window]))
            return level, True

    # Fallback: use 95th percentile in first 500ms (peak region)
    peak_region = env[:int(0.5 * sr)]
    level = float(np.percentile(peak_region, 95))
    return level, False


def align_and_compare(hw: np.ndarray, sim: np.ndarray, sr: int = 44100) -> dict:
    """Align SIM envelope amplitude to HW, compute shape metrics."""
    # Truncate to same length
    length = min(len(hw), len(sim))
    hw, sim = hw[:length], sim[:length]

    # Extract envelopes
    hw_env = smooth_env(extract_envelope(hw), 0.2)
    sim_raw = smooth_env(extract_envelope(sim), 0.2)

    # Find reference levels for gain alignment
    hw_ref, hw_is_sustain = find_sustain_or_peak(hw_env, sr)
    sim_ref, sim_is_sustain = find_sustain_or_peak(sim_raw, sr)
    gain = hw_ref / max(sim_ref, 1e-12)

    # Scale SIM to match HW sustain level
    sim_env = sim_raw * gain

    # ── Time alignment: find best cross-correlation offset ──
    # Use the attack onset as reference
    hw_atk = hw_env[:int(0.1 * sr)]
    sim_atk = sim_env[:int(0.1 * sr)]
    corr = np.correlate(hw_atk - np.mean(hw_atk),
                        sim_atk - np.mean(sim_atk), mode='full')
    offset = int(np.argmax(corr)) - len(sim_atk) + 1

    # Shift SIM to align
    if offset > 0:
        sim_env_aligned = np.zeros_like(sim_env)
        sim_env_aligned[offset:] = sim_env[:-offset] if offset < len(sim_env) else sim_env
    elif offset < 0:
        sim_env_aligned = np.zeros_like(sim_env)
        sim_env_aligned[:offset] = sim_env[-offset:] if -offset < len(sim_env) else sim_env
    else:
        sim_env_aligned = sim_env.copy()

    # Trim to valid region (after alignment)
    trim_start = max(0, offset) + 50
    if trim_start >= length:
        trim_start = 0

    hw_t = hw_env[trim_start:]
    sim_t = sim_env_aligned[trim_start:]
    min_len = min(len(hw_t), len(sim_t))
    hw_t, sim_t = hw_t[:min_len], sim_t[:min_len]

    # Error metrics
    error = hw_t - sim_t
    rmse = float(np.sqrt(np.mean(error ** 2)))
    mae = float(np.mean(np.abs(error)))
    max_err = float(np.max(np.abs(error)))
    nrmse = rmse / max(float(np.mean(hw_t)), 1e-10)
    cos_sim = float(np.dot(hw_t, sim_t) / max(np.linalg.norm(hw_t) * np.linalg.norm(sim_t), 1e-10))
    corr = float(np.corrcoef(hw_t, sim_t)[0, 1]) if min_len > 10 else 0

    # ── Key shape metrics ──
    def rise_time_10_90(env_seg):
        """10-90% rise time in ms."""
        peak = float(np.max(env_seg))
        if peak < 1e-8:
            return None
        t10 = np.where(env_seg > peak * 0.1)[0]
        t90 = np.where(env_seg > peak * 0.9)[0]
        if len(t10) == 0 or len(t90) == 0:
            return None
        return (t90[0] - t10[0]) / sr * 1000

    def half_life_ms(env_seg, start_idx, sr=44100):
        """Find half-life from start_idx in ms."""
        seg = env_seg[start_idx:]
        if len(seg) < 2:
            return None
        peak = seg[0]
        if peak < 1e-8:
            return None
        half = peak * 0.5
        below = np.where(seg < half)[0]
        if len(below) == 0:
            return None
        return below[0] / sr * 1000

    # Attack rise time
    hw_r10_90 = rise_time_10_90(hw_env)
    sim_r10_90 = rise_time_10_90(sim_env_aligned)
    hw_peak = float(np.max(hw_env[:int(0.1 * sr)]))
    sim_peak = float(np.max(sim_env_aligned[:int(0.1 * sr)]))

    # Release half-life (for release experiments)
    # Find note-off as point where envelope drops below 50% of sustain
    hw_release_hl = None
    sim_release_hl = None
    if "release" in str(type(hw).__module__):
        pass
    # Actually, let's find the last flat region (sustain) before decay
    # For release experiments, note-off is at known time

    return {
        "rmse": rmse,
        "mae": mae,
        "max_err": max_err,
        "nrmse": nrmse,
        "cosine_sim": cos_sim,
        "correlation": corr,
        "gain": gain,
        "hw_ref": hw_ref,
        "sim_ref_raw": sim_ref,
        "ref_is_sustain": hw_is_sustain,
        "hw_rise_10_90_ms": hw_r10_90,
        "sim_rise_10_90_ms": sim_r10_90,
        "hw_peak": hw_peak,
        "sim_peak": sim_peak,
        "n_samples": min_len,
        "align_offset_samples": offset,
    }


def compare_one(name: str) -> dict | None:
    """Compare HW vs SIM for a single experiment."""
    hw_path = os.path.join(OUTPUT_DIR, f"hw_{name}.wav")
    sim_path = os.path.join(OUTPUT_DIR, f"sim_{name}.wav")
    if not os.path.exists(hw_path) or not os.path.exists(sim_path):
        print(f"  {name}: SKIP (missing files)")
        return None

    hw = load_wav(hw_path)
    sim = render(EXPERIMENTS[name]["voice"],
                 EXPERIMENTS[name]["duration"],
                 EXPERIMENTS[name].get("note_off"))
    return align_and_compare(hw, sim, SR)


def compare_all() -> dict:
    """Compare all experiments."""
    results = {}
    for name in EXPERIMENTS:
        r = compare_one(name)
        if r:
            results[name] = r
            r10 = r.get("hw_rise_10_90_ms")
            s10 = r.get("sim_rise_10_90_ms")
            rise_str = f"  HW_rise={r10:.2f}ms SIM_rise={s10:.2f}ms" if r10 and s10 else ""
            print(f"  {name}: nRMSE={r['nrmse']:.4f} cos={r['cosine_sim']:.4f}{rise_str}")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", choices=list(EXPERIMENTS.keys()) + ["all"],
                    default="all")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args()

    exps = None if args.experiment == "all" else [args.experiment]

    if args.render:
        print("\nRendering SIM experiments...")
        render_all(exps)

    if args.compare:
        print("\nComparing HW vs SIM (shape experiments)...")
        r = compare_all()
        print(f"\nSummary:")
        if r:
            nrmse_vals = [v['nrmse'] for v in r.values()]
            cos_vals = [v['cosine_sim'] for v in r.values()]
            print(f"  nRMSE: mean={np.mean(nrmse_vals):.4f} median={np.median(nrmse_vals):.4f}")
            print(f"  Cosine: mean={np.mean(cos_vals):.4f} median={np.median(cos_vals):.4f}")
            # Rise time comparison for attack experiments
            for k in ['attack_fast', 'attack_med', 'attack_lowlv']:
                if k in r and r[k].get('hw_rise_10_90_ms'):
                    v = r[k]
                    print(f"  {k}: HW_rise={v['hw_rise_10_90_ms']:.2f}ms "
                          f"SIM_rise={v['sim_rise_10_90_ms']:.2f}ms "
                          f"ratio={v['hw_rise_10_90_ms']/max(v['sim_rise_10_90_ms'],0.001):.2f}x")

    if not args.render and not args.compare:
        print("Specify --render and/or --compare")


if __name__ == "__main__":
    main()
