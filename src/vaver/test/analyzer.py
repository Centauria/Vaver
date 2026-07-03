import warnings
import numpy as np
import librosa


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

        y_a = y_a[:min_len]
        y_b = y_b[:min_len]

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
