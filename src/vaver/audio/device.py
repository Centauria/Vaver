import sounddevice as sd
from typing import Optional, List, Tuple
from dataclasses import dataclass, field


@dataclass
class AudioDevice:
    index: int
    name: str
    host_api: str
    max_input_channels: int
    max_output_channels: int
    default_samplerate: float
    is_default_input: bool = False
    is_default_output: bool = False


def list_input_devices() -> List[AudioDevice]:
    devices = sd.query_devices()
    default_input = sd.default.device[0]
    result = []
    for i, d in enumerate(devices):
        if d["max_input_channels"] > 0:
            result.append(
                AudioDevice(
                    index=i,
                    name=d["name"],
                    host_api=d["hostapi"],
                    max_input_channels=d["max_input_channels"],
                    max_output_channels=d["max_output_channels"],
                    default_samplerate=d["default_samplerate"],
                    is_default_input=(i == default_input),
                )
            )
    return result


def list_output_devices() -> List[AudioDevice]:
    devices = sd.query_devices()
    default_output = sd.default.device[1]
    result = []
    for i, d in enumerate(devices):
        if d["max_output_channels"] > 0:
            result.append(
                AudioDevice(
                    index=i,
                    name=d["name"],
                    host_api=d["hostapi"],
                    max_input_channels=d["max_input_channels"],
                    max_output_channels=d["max_output_channels"],
                    default_samplerate=d["default_samplerate"],
                    is_default_output=(i == default_output),
                )
            )
    return result


def find_fm1_audio() -> Tuple[Optional[AudioDevice], Optional[AudioDevice]]:
    fm1_names = ("M-VAVE", "FM1", "FM-1")
    input_dev = None
    output_dev = None
    for dev in list_input_devices():
        if any(fm1 in dev.name for fm1 in fm1_names):
            input_dev = dev
            break
    for dev in list_output_devices():
        if any(fm1 in dev.name for fm1 in fm1_names):
            output_dev = dev
            break
    return input_dev, output_dev


def print_all_devices() -> None:
    devices = sd.query_devices()
    print(f"{'Idx':<5} {'Name':<40} {'In':<4} {'Out':<4} {'SR':<8} {'Host API':<20} {'Default':<10}")
    print("-" * 95)
    for i, d in enumerate(devices):
        default_mark = ""
        if sd.default.device[0] == i:
            default_mark += "[IN] "
        if sd.default.device[1] == i:
            default_mark += "[OUT]"
        host_api_name = sd.query_hostapis(d["hostapi"])["name"]
        print(
            f"{i:<5} {d['name']:<40} {d['max_input_channels']:<4} "
            f"{d['max_output_channels']:<4} {int(d['default_samplerate']):<8} "
            f"{host_api_name:<20} {default_mark:<10}"
        )
