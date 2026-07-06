import threading
import time
from typing import Optional, List, Callable
import numpy as np
import sounddevice as sd
import soundfile as sf
from dataclasses import dataclass, field


@dataclass
class AudioCapture:
    device_index: Optional[int] = None
    sample_rate: int = 44100
    channels: int = 2
    dtype: str = "int16"
    buffer_frames: int = 1024
    output_path: Optional[str] = None

    _stream: Optional[sd.InputStream] = field(default=None, repr=False)
    _frames: List[np.ndarray] = field(default_factory=list, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _start_time: float = field(default=0.0, repr=False)
    _recording: bool = field(default=False, repr=False)
    _elapsed: float = field(default=0.0, repr=False)
    _callback_fn: Optional[Callable[[np.ndarray, int], None]] = field(default=None, repr=False)

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: sd.CallbackFlags,
        status: sd.CallbackFlags,
    ) -> None:
        if status:
            pass
        with self._lock:
            self._frames.append(indata.copy())
        if self._callback_fn:
            self._callback_fn(indata, frames)

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def elapsed(self) -> float:
        if self._recording:
            return time.time() - self._start_time
        return self._elapsed

    def get_frames(self) -> np.ndarray:
        with self._lock:
            if not self._frames:
                return np.zeros((0, self.channels), dtype=self.dtype)
            return np.concatenate(self._frames, axis=0)

    def set_callback(self, callback: Callable[[np.ndarray, int], None]) -> None:
        self._callback_fn = callback

    def start(self) -> None:
        if self._recording:
            raise RuntimeError("Already recording.")
        self._frames = []
        self._start_time = time.time()
        self._recording = True

        channels = self.channels
        sample_rate = self.sample_rate
        if self.device_index is not None:
            try:
                dev_info = sd.query_devices(self.device_index)
                max_in = dev_info["max_input_channels"]
                if channels > max_in:
                    channels = max_in
                default_sr = dev_info["default_samplerate"]
                if sample_rate != default_sr:
                    try:
                        sd.check_input_settings(
                            device=self.device_index,
                            samplerate=sample_rate,
                            channels=channels,
                        )
                    except Exception:
                        sample_rate = int(default_sr)
            except Exception:
                pass

        kwargs = {
            "samplerate": sample_rate,
            "channels": channels,
            "dtype": self.dtype,
            "callback": self._audio_callback,
            "blocksize": self.buffer_frames,
        }
        if self.device_index is not None:
            kwargs["device"] = self.device_index
        self._stream = sd.InputStream(**kwargs)
        self._stream.start()

    def stop(self) -> np.ndarray:
        if not self._recording:
            return np.zeros((0, self.channels), dtype=self.dtype)
        self._recording = False
        self._elapsed = time.time() - self._start_time
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        return self.get_frames()

    def flush(self) -> None:
        """Clear captured frames without closing the stream.

        Use this between recordings to discard stale data while keeping
        the audio stream open — avoids driver-level buffer residual issues.
        """
        with self._lock:
            self._frames.clear()
        self._start_time = time.time()

    def save(self, path: Optional[str] = None, frames: Optional[np.ndarray] = None) -> str:
        if path is None:
            path = self.output_path or "output.wav"
        if frames is None:
            frames = self.get_frames()
        if frames.size == 0:
            raise RuntimeError("No audio frames captured. Call start()/stop() first.")
        sf.write(path, frames, self.sample_rate, subtype="PCM_16")
        return path

    def record_duration(self, duration: float) -> np.ndarray:
        self.start()
        time.sleep(duration)
        frames = self.stop()
        return frames

    def record_burst(self, duration: float = 0.5) -> np.ndarray:
        """Record a short burst and return frames (stream stays closed)."""
        self.start()
        time.sleep(duration)
        return self.stop()

    def __enter__(self) -> "AudioCapture":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._recording:
            self.stop()

    def __repr__(self) -> str:
        status = "recording" if self._recording else "idle"
        return (
            f"AudioCapture(device={self.device_index}, sr={self.sample_rate}, "
            f"ch={self.channels}, dtype={self.dtype}, status={status})"
        )
