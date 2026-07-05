"""Compare HW vs SIM envelope shapes with proper onset detection and alignment.

Usage:
  uv run python scripts/compare_envelopes.py results/shape_experiments/hw_attack_fast.wav
  uv run python scripts/compare_envelopes.py results/shape_experiments/hw_attack_fast.wav --sim-wav results/shape_experiments/sim_attack_fast.wav
  uv run python scripts/compare_envelopes.py --all
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from scipy.io import wavfile
from scipy import signal

SR = 44100


# ── Envelope extraction ─────────────────────────────────────────────────────


def rms_envelope(x: np.ndarray, window_ms: float = 1.0) -> np.ndarray:
    """Extract envelope via sliding RMS."""
    win = max(1, int(window_ms / 1000 * SR))
    # Use odd window for centered result
    if win % 2 == 0:
        win += 1
    # Pad with reflection to avoid edge effects
    padded = np.pad(x.astype(np.float64), win // 2, mode="reflect")
    squared = padded ** 2
    kernel = np.ones(win) / win
    rms = np.sqrt(np.convolve(squared, kernel, mode="valid"))
    return rms


def find_onset(x: np.ndarray, sr: int = 44100) -> int:
    """Find sample where audio starts (first significant RMS above noise)."""
    rms = rms_envelope(x, window_ms=2.0)
    # Use noise floor from first 10ms (silence before onset)
    noise_floor = float(np.percentile(rms[:max(10, int(0.01 * sr))], 90))
    threshold = max(noise_floor * 5, 1e-8)
    above = np.where(rms > threshold)[0]
    if len(above) == 0:
        return 0
    return max(0, above[0] - int(0.002 * sr))  # back off 2ms


# ── Shape metrics ───────────────────────────────────────────────────────────


def rise_time_10_90(env: np.ndarray, sr: int = 44100) -> dict:
    """Compute 10-90% rise time and related metrics."""
    peak = float(np.max(env))
    if peak < 1e-10:
        return {"error": "no signal"}
    t10 = np.where(env > peak * 0.1)[0]
    t50 = np.where(env > peak * 0.5)[0]
    t90 = np.where(env > peak * 0.9)[0]

    if len(t10) == 0 or len(t90) == 0:
        return {"error": "threshold not reached"}

    r10_90 = (t90[0] - t10[0]) / sr * 1000  # ms
    r0_50 = t50[0] / sr * 1000 if len(t50) > 0 else None
    return {
        "rise_10_90_ms": float(r10_90),
        "peak": float(peak),
        "t10_sample": int(t10[0]),
        "t90_sample": int(t90[0]),
    }


def half_life_from_peak(env: np.ndarray, peak_idx: int, sr: int = 44100) -> float | None:
    """Find time from peak_idx to cross 50% of peak value (half-life)."""
    if peak_idx >= len(env):
        return None
    peak_val = env[peak_idx]
    if peak_val < 1e-10:
        return None
    half = peak_val * 0.5
    seg = env[peak_idx:]
    below = np.where(seg < half)[0]
    if len(below) == 0:
        return None
    return below[0] / sr * 1000


def t10_from_peak(env: np.ndarray, peak_idx: int, sr: int = 44100) -> float | None:
    """Find time from peak_idx to cross 10% of peak value."""
    if peak_idx >= len(env):
        return None
    peak_val = env[peak_idx]
    if peak_val < 1e-10:
        return None
    tenth = peak_val * 0.1
    seg = env[peak_idx:]
    below = np.where(seg < tenth)[0]
    if len(below) == 0:
        return None
    return below[0] / sr * 1000


# ── Loader ──────────────────────────────────────────────────────────────────


def load_wav(path: str) -> np.ndarray:
    sr, frames = wavfile.read(path)
    if frames.ndim == 2:
        frames = frames.mean(axis=1)
    return frames.astype(np.float64)


def load_render(voice, duration, note_off_time=None) -> np.ndarray:
    """Render and return as float64 array."""
    from vaver.test.sysex_params import DX7Synth
    synth = DX7Synth(voice)
    return synth.render(
        60, 100, duration=duration, sr=SR,
        output_gain=1.0, note_off_time=note_off_time,
    ).astype(np.float64)


# ── Comparison ──────────────────────────────────────────────────────────────


def compare(hw: np.ndarray, sim: np.ndarray, label: str = "",
            sr: int = 44100) -> dict:
    """Compare HW and SIM signals. Return shape metrics for each.

    Steps:
      1. Find onset of each (trim silence before audio)
      2. Extract RMS envelope (small window)
      3. Find attack peak
      4. Compute shape metrics independently for each
    """
    # Find onset
    hw_onset = find_onset(hw, sr)
    sim_onset = find_onset(sim, sr)

    # Trim to onset
    hw_audio = hw[hw_onset:]
    sim_audio = sim[sim_onset:]

    # RMS envelope (0.5ms window for high time resolution)
    hw_env = rms_envelope(hw_audio, window_ms=0.5)
    sim_env = rms_envelope(sim_audio, window_ms=0.5)

    # Normalize each to own peak
    hp = float(np.max(hw_env))
    sp = float(np.max(sim_env))
    if hp > 1e-10:
        hw_env = hw_env / hp
    if sp > 1e-10:
        sim_env = sim_env / sp

    # Shape metrics
    hw_rise = rise_time_10_90(hw_env, sr)
    sim_rise = rise_time_10_90(sim_env, sr)

    # Decay half-life (from peak onward)
    if "error" not in hw_rise:
        hw_peak_idx = hw_rise["t90_sample"]
        sim_peak_idx = sim_rise.get("t90_sample", 0) if "error" not in sim_rise else 0
        hw_hl = half_life_from_peak(hw_env, hw_peak_idx, sr)
        sim_hl = half_life_from_peak(sim_env, sim_peak_idx, sr) if "error" not in sim_rise else None
        hw_t10 = t10_from_peak(hw_env, hw_peak_idx, sr)
        sim_t10 = t10_from_peak(sim_env, sim_peak_idx, sr) if "error" not in sim_rise else None
    else:
        hw_hl = sim_hl = hw_t10 = sim_t10 = None

    # Envelope correlation (time aligned)
    min_len = min(len(hw_env), len(sim_env))
    if min_len > 10:
        hw_t = hw_env[:min_len]
        sim_t = sim_env[:min_len]
        corr = float(np.corrcoef(hw_t, sim_t)[0, 1])
        cos_sim = float(np.dot(hw_t, sim_t) / max(np.linalg.norm(hw_t) * np.linalg.norm(sim_t), 1e-10))
        # nRMSE
        rmse = float(np.sqrt(np.mean((hw_t - sim_t) ** 2)))
        nrmse = rmse / max(float(np.mean(hw_t)), 1e-10)
    else:
        corr = cos_sim = nrmse = 0.0

    result = {
        "label": label,
        "hw_onset_ms": hw_onset / sr * 1000,
        "sim_onset_ms": sim_onset / sr * 1000,
        "hw_rise_10_90_ms": hw_rise.get("rise_10_90_ms"),
        "sim_rise_10_90_ms": sim_rise.get("rise_10_90_ms"),
        "hw_half_life_ms": hw_hl,
        "sim_half_life_ms": sim_hl,
        "hw_t10_ms": hw_t10,
        "sim_t10_ms": sim_t10,
        "hw_peak_abs": hp,
        "sim_peak_abs": sp,
        "envelope_corr": corr,
        "cosine_sim": cos_sim,
        "nrmse": nrmse,
        "hw_n_samples": len(hw_audio),
        "sim_n_samples": len(sim_audio),
    }
    return result


# ── Individual experiment comparison ────────────────────────────────────────


def make_voice(r1=99, r2=50, r3=50, r4=50,
               l1=99, l2=50, l3=50, l4=0, ol=127):
    """Build a single-OP voice (OP6 only, algorithm 32)."""
    voice = np.zeros(156, dtype=np.int32)
    voice[134] = 32
    voice[135] = 0
    for i in range(126, 134):
        voice[i] = 99 if i < 130 else 50
    voice[137] = 0
    voice[142] = 0
    voice[138] = 0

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

    op6_base = 5 * 21  # = 105, DX7 OP1 = FM-1 OP6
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav", nargs="?", help="Single HW WAV to compare")
    ap.add_argument("--sim-wav", help="SIM WAV file (for pre-rendered comparison)")
    ap.add_argument("--all", action="store_true", help="Compare all experiments")
    args = ap.parse_args()

    if args.wav:
        hw = load_wav(args.wav)
        if args.sim_wav:
            sim = load_wav(args.sim_wav)
            r = compare(hw, sim, os.path.basename(args.wav))
        else:
            # Auto-detect: SIM is generated on-the-fly
            print("For single file, provide --sim-wav or use --all")
            return

        print(f"\nResults: {os.path.basename(args.wav)}")
        for k, v in r.items():
            if v is not None:
                print(f"  {k}: {v}")

    elif args.all:
        base_dir = "results/shape_experiments"
        results = {}
        for name, cfg in EXPERIMENTS.items():
            hw_path = os.path.join(base_dir, f"hw_{name}.wav")
            if not os.path.exists(hw_path):
                print(f"  {name}: no HW file, skipping")
                continue

            hw = load_wav(hw_path)
            sim = load_render(cfg["voice"], cfg["duration"], cfg.get("note_off"))
            r = compare(hw, sim, name)
            results[name] = r

            rise_str = ""
            if r.get("hw_rise_10_90_ms") and r.get("sim_rise_10_90_ms"):
                ratio = r["hw_rise_10_90_ms"] / max(r["sim_rise_10_90_ms"], 0.01)
                rise_str = f" rise_ratio={ratio:.2f}x"
            hl_str = ""
            if r.get("hw_half_life_ms") and r.get("sim_half_life_ms"):
                hl_ratio = r["hw_half_life_ms"] / max(r["sim_half_life_ms"], 0.01)
                hl_str = f" hl_ratio={hl_ratio:.2f}x"
            t10_str = ""
            if r.get("hw_t10_ms") and r.get("sim_t10_ms"):
                t10_ratio = r["hw_t10_ms"] / max(r["sim_t10_ms"], 0.01)
                t10_str = f" t10_ratio={t10_ratio:.2f}x"

            print(f"  {name}: corr={r['envelope_corr']:.4f} cos={r['cosine_sim']:.4f}"
                  f"{rise_str}{hl_str}{t10_str}")

        print(f"\nSummary:")
        if results:
            corrs = [v["envelope_corr"] for v in results.values() if v["envelope_corr"] is not None]
            coss = [v["cosine_sim"] for v in results.values() if v["cosine_sim"] is not None]
            print(f"  Envelope corr: mean={np.mean(corrs):.4f} median={np.median(corrs):.4f}")
            print(f"  Cosine sim:    mean={np.mean(coss):.4f} median={np.median(coss):.4f}")

            # Detailed attack shape comparison
            for k in ["attack_fast", "attack_med"]:
                if k in results:
                    r = results[k]
                    print(f"\n  {k} DETAIL:")
                    print(f"    HW  rise_10_90={r.get('hw_rise_10_90_ms'):.2f}ms  peak={r.get('hw_peak_abs'):.6f}")
                    print(f"    SIM rise_10_90={r.get('sim_rise_10_90_ms'):.2f}ms  peak={r.get('sim_peak_abs'):.6f}")

            for k in ["decay_r2_10", "decay_r2_50"]:
                if k in results:
                    r = results[k]
                    print(f"\n  {k} DETAIL:")
                    print(f"    HW  half_life={r.get('hw_half_life_ms'):.1f}ms")
                    print(f"    SIM half_life={r.get('sim_half_life_ms'):.1f}ms")

            for k in ["release_r4_71", "release_r4_50"]:
                if k in results:
                    r = results[k]
                    print(f"\n  {k} DETAIL:")
                    print(f"    HW  t10={r.get('hw_t10_ms'):.1f}ms half_life={r.get('hw_half_life_ms'):.1f}ms")
                    print(f"    SIM t10={r.get('sim_t10_ms'):.1f}ms half_life={r.get('sim_half_life_ms'):.1f}ms")

    else:
        ap.print_help()


if __name__ == "__main__":
    main()
