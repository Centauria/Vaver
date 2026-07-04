import warnings
import numpy as np
import librosa
from scipy.signal import spectrogram


def _trim_silence(y: np.ndarray, threshold: float = 1e-4) -> np.ndarray:
    """Remove leading silence to align hardware onset with simulator output."""
    eps = 1e-10
    rms = np.sqrt(np.cumsum(y ** 2) / (np.arange(len(y)) + 1))
    above = np.where(rms > threshold)[0]
    start = int(above[0]) if len(above) else 0
    return y[start:]


def spectral_diff(frames_a: np.ndarray, frames_b: np.ndarray, sr: int,
                  threshold: float = 0.15) -> dict:
    """Compare two audio bursts and return a dict with diff metrics.

    Handles stereo input by averaging to mono before analysis.
    """
    try:
        y_a = frames_a.astype(np.float32)
        y_b = frames_b.astype(np.float32)

        if y_a.ndim == 2:
            y_a = np.mean(y_a, axis=1)
        if y_b.ndim == 2:
            y_b = np.mean(y_b, axis=1)

        min_len = min(len(y_a), len(y_b))
        if min_len < 512:
            return {"cosine": 0.0, "rms_ratio": 1.0, "changed": False, "error": "too_short"}

        # Trim leading silence from hardware to align with simulator onset
        y_a = _trim_silence(y_a[:min_len])
        min_len = min(len(y_a), min_len)
        if min_len < 512:
            return {"cosine": 0.0, "rms_ratio": 1.0, "changed": False, "error": "too_short_after_trim"}
        y_b = y_b[:min_len]
        y_a = y_a[:min_len]

        eps = 1e-10
        rms_a = np.sqrt(np.mean(y_a ** 2))
        rms_b = np.sqrt(np.mean(y_b ** 2))
        rms_ratio = rms_b / (rms_a + eps)

        if rms_a < eps and rms_b < eps:
            return {"cosine": 0.0, "rms_ratio": 1.0, "changed": False, "error": "silence"}

        n_fft = min(2048, len(y_a))
        hop_length = max(1, n_fft // 4)

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                S_a = np.abs(librosa.stft(y_a, n_fft=n_fft, hop_length=hop_length)) ** 2
                S_b = np.abs(librosa.stft(y_b, n_fft=n_fft, hop_length=hop_length)) ** 2

            n_bands = 8
            min_frames = min(S_a.shape[1], S_b.shape[1])
            if min_frames == 0:
                return {"cosine": 0.0, "rms_ratio": rms_ratio, "changed": False, "error": "no_frames"}

            S_a = S_a[:, :min_frames]
            S_b = S_b[:, :min_frames]

            n_bins = S_a.shape[0]
            band_size = n_bins // n_bands
            cosine_total = 0.0
            bands_compared = 0

            for i in range(n_bands):
                start = i * band_size
                end = start + band_size if i < n_bands - 1 else n_bins
                ba = np.mean(S_a[start:end, :], axis=1)
                bb = np.mean(S_b[start:end, :], axis=1)
                norm_a = np.linalg.norm(ba)
                norm_b = np.linalg.norm(bb)
                if norm_a > eps and norm_b > eps:
                    cos = np.dot(ba, bb) / (norm_a * norm_b)
                    cosine_total += float(np.clip(cos, 0.0, 1.0))
                    bands_compared += 1

            cosine = 1.0 - (cosine_total / bands_compared) if bands_compared > 0 else 0.0
        except Exception:
            cosine = 0.0

        changed = cosine > threshold or rms_ratio > 3.0 or rms_ratio < 0.3
        return {
            "cosine": round(float(cosine), 4),
            "rms_ratio": round(float(rms_ratio), 4),
            "changed": bool(changed),
        }
    except Exception as e:
        return {"cosine": 0.0, "rms_ratio": 1.0, "changed": False, "error": str(e)}


def spectral_distribution_compare(frames_a: np.ndarray, frames_b: np.ndarray,
                                  sr: int = 44100,
                                  bands: list = None) -> dict:
    """Compare spectral energy distribution across specific Hz bands.

    Uses log-compressed magnitude spectra and per-band cosine similarity,
    so the metric rewards matching the *relative spectral shape* rather
    than absolute energy levels.  Bands where both inputs are near-silent
    are treated as perfect matches (no penalty for natural FM harmonics).
    """
    try:
        y_a = frames_a.astype(np.float32)
        y_b = frames_b.astype(np.float32)

        if y_a.ndim == 2:
            y_a = np.mean(y_a, axis=1)
        if y_b.ndim == 2:
            y_b = np.mean(y_b, axis=1)

        min_len = min(len(y_a), len(y_b))
        if min_len < 512:
            return {"error": "too_short"}

        y_a = _trim_silence(y_a[:min_len])
        min_len = min(len(y_a), min_len)
        if min_len < 512:
            return {"error": "too_short_after_trim"}
        y_b = y_b[:min_len]
        y_a = y_a[:min_len]

        if bands is None:
            bands = [
                (0, 200), (200, 500), (500, 1000), (1000, 2000),
                (2000, 4000), (4000, 8000), (8000, 20000)
            ]

        n_fft = min(4096, min_len)
        hop_length = max(1, n_fft // 4)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f_a, t_a, S_a = spectrogram(y_a, sr, nperseg=n_fft, noverlap=n_fft // 2)
            f_b, t_b, S_b = spectrogram(y_b, sr, nperseg=n_fft, noverlap=n_fft // 2)

        # Mean magnitude per frequency bin (time-averaged)
        hw_mag = np.mean(np.abs(S_a), axis=1)
        sim_mag = np.mean(np.abs(S_b), axis=1)

        # Skip DC bin
        dc_mask = f_a > 0
        f_a = f_a[dc_mask]
        hw_mag = hw_mag[dc_mask]
        sim_mag = sim_mag[dc_mask]

        # Log-compress: log10(magnitude + eps) for perceptual comparison
        eps = 1e-10
        hw_log = np.log10(hw_mag + eps)
        sim_log = np.log10(sim_mag + eps)

        band_details = []

        for lo, hi in bands:
            mask = (f_a >= lo) & (f_a < hi)
            hw_b = hw_log[mask]
            sim_b = sim_log[mask]
            hw_e = float(np.sum(hw_mag[mask]))
            sim_e = float(np.sum(sim_mag[mask]))

            # Energy match: harmonic ratio (1.0 = perfect match, handles silence gracefully)
            if hw_e < 1e-6 and sim_e < 1e-6:
                energy_match = 1.0
            elif hw_e < 1e-6 or sim_e < 1e-6:
                energy_match = 0.0
            else:
                energy_match = min(sim_e / hw_e, hw_e / sim_e)

            # Shape match: cosine similarity of log-magnitude vectors
            if hw_e < 1e-6 and sim_e < 1e-6:
                shape_sim = 1.0
            elif hw_e < 1e-6 or sim_e < 1e-6:
                shape_sim = 0.0
            else:
                norm_hw = np.linalg.norm(hw_b)
                norm_sim = np.linalg.norm(sim_b)
                if norm_hw > eps and norm_sim > eps:
                    shape_sim = float(np.clip(np.dot(hw_b, sim_b) / (norm_hw * norm_sim), 0.0, 1.0))
                else:
                    shape_sim = 0.0

            # Combined: 60% shape + 40% energy
            combined = 0.6 * shape_sim + 0.4 * energy_match

            band_details.append({
                "band": f"{lo}-{hi}Hz",
                "hw_energy": round(hw_e, 8),
                "sim_energy": round(sim_e, 8),
                "shape_similarity": round(shape_sim, 4),
                "energy_match": round(energy_match, 4),
                "combined_score": round(combined, 4),
            })

        # Weighted combined score: 60% shape + 40% energy per band
        weights = [0.05, 0.20, 0.25, 0.25, 0.15, 0.05, 0.05]
        weighted_score = sum(
            weights[i] * band_details[i]["combined_score"]
            for i in range(len(band_details))
        )

        # Log-spectral distance (LSD) on log-magnitude
        lsd = float(np.sqrt(np.mean((hw_log - sim_log) ** 2)))

        return {
            "bands": band_details,
            "lsd": round(lsd, 4),
            "weighted_score": round(weighted_score, 4),
            "mean_shape_sim": round(np.mean([b["shape_similarity"] for b in band_details]), 4),
            "mean_energy_match": round(np.mean([b["energy_match"] for b in band_details]), 4),
        }
    except Exception as e:
        return {"error": str(e)}


def analyze_change(frames_a: np.ndarray, frames_b: np.ndarray, sr: int = 44100,
                   threshold: float = 0.08) -> str:
    result = spectral_diff(frames_a, frames_b, sr, threshold=threshold)
    if result.get("error"):
        return f"[分析错误: {result['error']}]"
    cos = result["cosine"]
    ratio = result["rms_ratio"]
    changed = result["changed"]
    status = "可能已变" if changed else "似无变化"
    return f"[{status}] spectral_cosine={cos:.3f} rms_ratio={ratio:.3f}"
