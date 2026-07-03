from __future__ import annotations
from dataclasses import dataclass


@dataclass
class VaverConfig:
    midi_channel: int = 1
    midi_device: int | None = None
    midi_input_device: int | None = None

    audio_device_index: int | None = None
    sample_rate: int = 44100
    channels: int = 2
    dtype: str = "int16"
    buffer_frames: int = 1024
    output_path: str = "output.wav"
