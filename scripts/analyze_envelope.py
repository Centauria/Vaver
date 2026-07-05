"""Analyze FM-1 envelope shapes from calibration WAV files.

Extracts the true envelope shape (attack/decay/release) from hardware recordings
and fits competing models to determine the correct shape.

Usage:
  uv run python scripts/analyze_envelope.py --wav results/eg_calibration/r1_99.wav
  uv run python scripts/analyze_envelope.py --all-phase r1
  uv run python scripts/analyze_envelope.py --all
"""
from __future__ import annotations

import argparse
import glob
import math
import os
from collections import Counter

import numpy as np
from scipy import signal, io


SR = 44100


# ── Envelope extraction ─────────────────────────────────────────────────────


def load_wav(path: str) -> np.ndarray:
    """Load WAV, convert to mono float64 in [-1, 1]."""
    sr, frames = io.wavfile.read(path)
    if frames.ndim == 2:
        frames = frames.mean(axis=1)
    return frames.astype(np.float64) / 32768.0


def extract_envelope(x: np.ndarray, method: str = "hilbert") -> np.ndarray:
    """Extract amplitude envelope.

    Methods:
      hilbert  – analytic signal via Hilbert transform
      rectify  – |signal| + moving average
    """
    if method == "hilbert":
        analytic = signal.hilbert(x)
        return np.abs(analytic)
    elif method == "rectify":
        return np.abs(x)
    else:
        raise ValueError(f"Unknown method: {method}")


def smooth_envelope(env: np.ndarray, win_ms: float = 0.5) -> np.ndarray:
    """Gaussian smoothing of envelope."""
    sigma_samples = max(1, int(win_ms / 1000 * SR))
    size = int(sigma_samples * 4) | 1
    kernel = signal.windows.gaussian(size, sigma_samples)
    kernel /= kernel.sum()
    return np.convolve(env, kernel, mode="same")


# ── Segments ────────────────────────────────────────────────────────────────


def find_attack_segment(env: np.ndarray, sr: int = 44100) -> tuple[int, int, float]:
    """Find attack segment via relative thresholds.

    1. Find peak level (95th percentile in first 2s)
    2. Find where envelope crosses 5% of peak (start)
    3. Find where envelope crosses 95% of peak (end)

    Returns (start_idx, peak_idx, peak_value).
    """
    search_end = min(int(sr * 2.0), len(env))
    peak_val = float(np.percentile(env[:search_end], 95))
    if peak_val < 1e-8:
        return 0, 0, 0.0

    low_thresh = peak_val * 0.05
    high_thresh = peak_val * 0.95

    # Find start: first crossing above low threshold
    above_low = np.where(env[:search_end] > low_thresh)[0]
    if len(above_low) == 0:
        return 0, 0, peak_val
    start_idx = max(0, above_low[0])

    # Find end: first crossing above high threshold
    above_high = np.where(env[start_idx:search_end] > high_thresh)[0]
    if len(above_high) > 0:
        peak_idx = start_idx + above_high[0]
    else:
        # If never reaches 95%, use max
        peak_idx = int(np.argmax(env[start_idx:search_end])) + start_idx

    return max(0, start_idx - 5), peak_idx, peak_val


# ── Model fitting ────────────────────────────────────────────────────────────


def fit_linear_attack(t: np.ndarray, y: np.ndarray):
    """Fit linear ramp: y = a*t + b."""
    from numpy.polynomial import polynomial as P
    coeffs = P.polyfit(t, y, 1)
    y_pred = P.polyval(t, coeffs)
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
    return {
        "model": "linear",
        "slope": float(coeffs[1]),
        "intercept": float(coeffs[0]),
        "r2": r2,
        "y_pred": y_pred,
    }


def fit_exponential_attack(t: np.ndarray, y: np.ndarray):
    """Fit exponential approach: y = A*(1 - exp(-t/tau))."""
    from scipy.optimize import curve_fit
    A0 = float(np.max(y))
    tau0 = float(np.max(t)) / 3.0

    def model(t, A, tau):
        return A * (1 - np.exp(-t / tau))

    try:
        popt, _ = curve_fit(model, t, y, p0=[A0, tau0], maxfev=5000)
        A, tau = popt
        y_pred = model(t, A, tau)
    except Exception:
        return {"model": "exp_attack", "A": A0, "tau_ms": 9999, "r2": 0, "y_pred": y}

    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
    rise_10_90 = tau * math.log(9) * 1000  # ln(0.9/0.1) = ln(9)
    return {
        "model": "exp_approach",
        "A": float(A),
        "tau_ms": float(tau * 1000),
        "rise_10_90_ms": float(rise_10_90),
        "r2": r2,
        "y_pred": y_pred,
    }


# ── Full analysis ────────────────────────────────────────────────────────────


def analyze_attack(env: np.ndarray, sr: int = 44100) -> dict:
    """Analyze attack phase: find segment, fit linear vs exponential."""
    start, peak_idx, peak_val = find_attack_segment(env, sr)
    if peak_idx <= start:
        return {"error": "no attack found"}

    segment = env[start:peak_idx + 1]
    t = np.arange(len(segment), dtype=np.float64) / sr

    results = {
        "segment_start_s": start / sr,
        "segment_end_s": peak_idx / sr,
        "peak_val": peak_val,
        "n_samples": len(segment),
    }

    if len(segment) < 5:
        results["error"] = "too few points"
        return results

    # Normalize to [0, 1]
    y_norm = segment.astype(np.float64)
    y_norm = (y_norm - y_norm[0]) / max(peak_val - y_norm[0], 1e-10)
    y_norm = np.clip(y_norm, 0, 1)
    t_norm = t.copy()

    # Fit linear
    lin = fit_linear_attack(t_norm, y_norm)
    # Fit exponential
    exp_approx = fit_exponential_attack(t_norm, y_norm)

    # Power law: y = (t/T)^k
    from scipy.optimize import curve_fit as cf

    def power_model(t, k):
        T = float(np.max(t_norm))
        eps = 1e-10
        return ((t + eps) / (T + eps)) ** k

    try:
        popt, _ = cf(power_model, t_norm, y_norm, p0=[1.0], maxfev=5000)
        y_power = power_model(t_norm, popt[0])
        ss_res = float(np.sum((y_norm - y_power) ** 2))
        ss_tot = float(np.sum((y_norm - np.mean(y_norm)) ** 2))
        power_r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
    except Exception:
        popt = [1.0]
        power_r2 = 0
        y_power = t_norm / max(t_norm)

    # Also fit: y = 1 - exp(-(t/tau)^k)  (Weibull / stretched exponential)
    def stretched_exp(t, tau, k):
        return 1 - np.exp(-(t / tau) ** k)

    try:
        popt_se, _ = cf(stretched_exp, t_norm, y_norm, p0=[np.max(t_norm)/3, 1.0], maxfev=5000)
        y_se = stretched_exp(t_norm, *popt_se)
        ss_res = float(np.sum((y_norm - y_se) ** 2))
        ss_tot = float(np.sum((y_norm - np.mean(y_norm)) ** 2))
        se_r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
    except Exception:
        popt_se = [1.0, 1.0]
        se_r2 = 0
        y_se = y_norm * 0

    results["linear"] = {"r2": lin["r2"]}
    results["exp_approach"] = {"r2": exp_approx["r2"], "tau_ms": exp_approx["tau_ms"], "rise_10_90_ms": exp_approx["rise_10_90_ms"]}
    results["power"] = {"r2": power_r2, "k": float(popt[0])}
    results["stretched_exp"] = {"r2": se_r2, "tau": float(popt_se[0]), "k": float(popt_se[1])}

    models = [("linear", lin["r2"]), ("exp_approach", exp_approx["r2"]), ("power", power_r2), ("stretched_exp", se_r2)]
    results["best"] = max(models, key=lambda x: x[1])[0]
    results["segment_norm"] = y_norm
    results["segment_t"] = t_norm
    return results


def analyze_decay(env: np.ndarray, peak_idx: int, sr: int = 44100) -> dict:
    """Analyze exponential decay quality via sliding window half-life check."""
    segment = env[peak_idx:min(peak_idx + int(sr * 2), len(env))]
    if len(segment) < 10:
        return {"error": "too few points"}

    t = np.arange(len(segment), dtype=np.float64) / sr
    results = {}

    # Log-linear fit
    eps = 1e-10
    log_y = np.log(np.maximum(segment, eps))
    coeffs = np.polyfit(t, log_y, 1)
    tau = -1.0 / coeffs[0] if coeffs[0] < 0 else 9999
    half_life = tau * math.log(2) * 1000
    y_pred = np.exp(np.polyval(coeffs, t))
    ss_res = float(np.sum((segment - y_pred) ** 2))
    ss_tot = float(np.sum((segment - np.mean(segment)) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

    results["log_fit"] = {
        "tau_ms": float(tau * 1000),
        "half_life_ms": half_life,
        "r2": r2,
    }

    # Check constancy of half-life in sliding windows
    window_samps = max(5, int(100 / 1000 * sr))
    half_lives = []
    for i in range(0, len(segment) - window_samps, window_samps // 2):
        seg = segment[i:i + window_samps]
        if len(seg) < 5 or seg[0] < 1e-8:
            continue
        log_seg = np.log(np.maximum(seg, eps))
        t_seg = np.arange(len(seg), dtype=np.float64) / sr
        try:
            c = np.polyfit(t_seg, log_seg, 1)
            if c[0] < 0:
                hl = -1.0 / c[0] * math.log(2) * 1000
                half_lives.append(hl)
        except Exception:
            pass

    if half_lives:
        results["half_life_stability"] = {
            "mean_ms": float(np.mean(half_lives)),
            "std_ms": float(np.std(half_lives)),
            "cv": float(np.std(half_lives) / np.mean(half_lives)) if np.mean(half_lives) > 0 else 999,
        }

    results["segment_raw"] = segment
    results["segment_t"] = t
    return results


def analyze_release(env: np.ndarray, note_off_idx: int, sr: int = 44100) -> dict:
    """Analyze release phase."""
    segment = env[note_off_idx:min(note_off_idx + int(sr * 3), len(env))]
    if len(segment) < 10:
        return {"error": "too few points"}

    t = np.arange(len(segment), dtype=np.float64) / sr
    sustain_level = float(np.mean(env[max(0, note_off_idx - 200):note_off_idx]))
    results = {"sustain_level": sustain_level}

    # Log-linear fit
    eps = 1e-10
    log_y = np.log(np.maximum(segment, eps))
    coeffs = np.polyfit(t, log_y, 1)
    tau = -1.0 / coeffs[0] if coeffs[0] < 0 else 9999
    half_life = tau * math.log(2) * 1000
    t10_pred = tau * math.log(10) * 1000
    y_pred = np.exp(np.polyval(coeffs, t))
    ss_res = float(np.sum((segment - y_pred) ** 2))
    ss_tot = float(np.sum((segment - np.mean(segment)) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

    results["log_fit"] = {
        "tau_ms": float(tau * 1000),
        "half_life_ms": half_life,
        "t10_pred_ms": t10_pred,
        "r2": r2,
    }

    # Check for hold phase before decay
    d_env = np.diff(segment)
    threshold = float(np.std(segment[:min(200, len(segment))]) * 0.1)
    flat_samples = 0
    first_decay_idx = 0
    for i in range(min(500, len(d_env))):
        if abs(d_env[i]) < threshold:
            flat_samples += 1
        else:
            if flat_samples > 50:
                first_decay_idx = max(0, i - flat_samples)
            flat_samples = 0

    results["hold_before_decay"] = {
        "has_hold": first_decay_idx > 200,
        "hold_ms": first_decay_idx / sr * 1000 if first_decay_idx > 0 else 0,
    }

    # Exponential with offset model: y = target + (start - target) * exp(-t/tau)
    from scipy.optimize import curve_fit
    try:
        def off_model(t, target, tau):
            return target + (sustain_level - target) * np.exp(-t / tau)
        popt, _ = curve_fit(off_model, t, segment, p0=[0, tau], maxfev=5000)
        y_off = off_model(t, *popt)
        ss_res = float(np.sum((segment - y_off) ** 2))
        se_r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        results["offset_model"] = {
            "target": float(popt[0]),
            "tau_ms": float(popt[1] * 1000),
            "r2": se_r2,
        }
    except Exception:
        pass

    results["segment_raw"] = segment
    results["segment_norm"] = segment / max(sustain_level, 1e-10)
    return results


def full_analysis(path: str, note_off_time: float | None = None) -> dict:
    """Run full envelope shape analysis on a WAV file."""
    sig = load_wav(path)
    env = extract_envelope(sig, method="hilbert")
    env_s = smooth_envelope(env, win_ms=0.2)

    note_off_idx = None
    if note_off_time is not None:
        note_off_idx = int(note_off_time * SR)
    else:
        mid = len(env_s) // 2
        sustain_level = float(np.median(env_s[mid:mid + int(SR * 0.5)]))
        for i in range(mid, len(env_s)):
            if env_s[i] < sustain_level * 0.5:
                note_off_idx = i
                break

    results = {"file": path, "duration_s": len(sig) / SR}
    results["attack"] = analyze_attack(env_s, SR)

    peak_idx = int(results["attack"].get("segment_end_s", 0) * SR) if "segment_end_s" in results.get("attack", {}) else 0

    if peak_idx > 0:
        results["decay"] = analyze_decay(env_s, peak_idx, SR)

    if note_off_idx is not None and note_off_idx > peak_idx:
        results["release"] = analyze_release(env_s, note_off_idx, SR)

    return results


# ── Batch analysis ─────────────────────────────────────────────────────────


def analyze_phase(phase: str) -> list[dict]:
    """Analyze all WAV files for a given calibration phase."""
    pattern = f"results/eg_calibration/{phase}_*.wav"
    files = sorted(glob.glob(pattern))
    results = []
    for f in files:
        basename = os.path.basename(f)
        try:
            val_str = basename.replace(f"{phase}_", "").replace(".wav", "")
            param_val = int(val_str)
        except ValueError:
            param_val = -1

        note_off_time = 1.5 if phase == "r4" else None
        analysis = full_analysis(f, note_off_time=note_off_time)
        analysis["param_value"] = param_val
        results.append(analysis)
        a = analysis.get("attack", {})
        print(f"  {basename}: best={a.get('best','?')}  n={a.get('n_samples',0):4d}  "
              f"lin_r2={a.get('linear',{}).get('r2',0):.4f}  "
              f"exp_r2={a.get('exp_approach',{}).get('r2',0):.4f}  "
              f"stexp_r2={a.get('stretched_exp',{}).get('r2',0):.4f}  "
              f"peak={a.get('peak_val',0):.6f}")
    return results


# ── CLI ─────────────────────────────────────────────────────────────────────


def main():
    ap = argparse.ArgumentParser(description="FM-1 envelope shape analyzer")
    ap.add_argument("--wav", help="Analyze a single WAV file")
    ap.add_argument("--all-phase", choices=["r1", "r2", "r3", "r4"], help="Analyze all WAVs for a phase")
    ap.add_argument("--all", action="store_true", help="Analyze all phases")
    ap.add_argument("--note-off", type=float, help="Note-off time in seconds")
    args = ap.parse_args()

    if args.wav:
        r = full_analysis(args.wav, note_off_time=args.note_off)
        a = r.get("attack", {})
        print(f"File: {args.wav}")
        print(f"Attack: best={a.get('best','N/A')} n={a.get('n_samples',0)}")
        print(f"  linear:          r2={a.get('linear',{}).get('r2',0):.6f}")
        print(f"  exp_approach:    r2={a.get('exp_approach',{}).get('r2',0):.6f}  tau={a.get('exp_approach',{}).get('tau_ms','?'):.1f}ms")
        print(f"  power:           r2={a.get('power',{}).get('r2',0):.6f}  k={a.get('power',{}).get('k','?'):.2f}")
        print(f"  stretched_exp:   r2={a.get('stretched_exp',{}).get('r2',0):.6f}  k={a.get('stretched_exp',{}).get('k','?'):.2f}")

        d = r.get("decay", {})
        if "log_fit" in d:
            lf = d["log_fit"]
            print(f"Decay: tau={lf.get('tau_ms','?'):.1f}ms  half_life={lf.get('half_life_ms','?'):.1f}ms  r2={lf.get('r2',0):.6f}")
        if "half_life_stability" in d:
            hs = d["half_life_stability"]
            print(f"  half-life stability: mean={hs.get('mean_ms','?'):.1f}ms  cv={hs.get('cv','?'):.3f}")

        rel = r.get("release", {})
        if "log_fit" in rel:
            lf = rel["log_fit"]
            print(f"Release: tau={lf.get('tau_ms','?'):.1f}ms  half_life={lf.get('half_life_ms','?'):.1f}ms  r2={lf.get('r2',0):.6f}")
            print(f"  pred T10={lf.get('t10_pred_ms','?'):.1f}ms")
        if "hold_before_decay" in rel:
            hb = rel["hold_before_decay"]
            print(f"  hold: {hb.get('has_hold',False)}  hold_ms={hb.get('hold_ms','?'):.1f}")

    elif args.all_phase:
        print(f"\n=== Phase: {args.all_phase} ===")
        results = analyze_phase(args.all_phase)
        lin_r2s = [r["attack"].get("linear", {}).get("r2", 0) for r in results if "linear" in r.get("attack", {})]
        exp_r2s = [r["attack"].get("exp_approach", {}).get("r2", 0) for r in results if "exp_approach" in r.get("attack", {})]
        se_r2s = [r["attack"].get("stretched_exp", {}).get("r2", 0) for r in results if "stretched_exp" in r.get("attack", {})]
        bests = [r["attack"].get("best", "?") for r in results if "best" in r.get("attack", {})]
        print(f"\nSummary ({len(results)} files):")
        print(f"  Linear:   mean_r2={np.mean(lin_r2s):.4f}  median_r2={np.median(lin_r2s):.4f}")
        print(f"  Exp:      mean_r2={np.mean(exp_r2s):.4f}  median_r2={np.median(exp_r2s):.4f}")
        print(f"  Strexp:   mean_r2={np.mean(se_r2s):.4f}  median_r2={np.median(se_r2s):.4f}")
        print(f"  Best model: {dict(Counter(bests))}")

        # Also show decay analysis for r2/r3
        if args.all_phase in ("r2", "r3"):
            hl_cvs = []
            hl_means = []
            for r in results:
                d = r.get("decay", {})
                hs = d.get("half_life_stability", {})
                if "mean_ms" in hs:
                    hl_means.append(hs["mean_ms"])
                    hl_cvs.append(hs["cv"])
            if hl_means:
                print(f"  Decay HL stability: mean_cv={np.mean(hl_cvs):.3f}  mean_hl={np.mean(hl_means):.1f}ms")

        if args.all_phase == "r4":
            for r in results:
                rel = r.get("release", {})
                lf = rel.get("log_fit", {})
                hb = rel.get("hold_before_decay", {})
                pv = r.get("param_value", -1)
                r2_val = lf.get("r2", 0)
                hl = lf.get("half_life_ms", 0)
                hold = hb.get("has_hold", False)
                hold_ms = hb.get("hold_ms", 0)
                print(f"  R4={pv:2d}: half_life={hl:.1f}ms  r2={r2_val:.6f}  hold={hold}  hold_ms={hold_ms:.1f}")

    elif args.all:
        for phase in ["r1", "r2", "r3", "r4"]:
            print(f"\n=== Phase: {phase} ===")
            analyze_phase(phase)

    else:
        ap.print_help()


if __name__ == "__main__":
    main()
