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


def find_lineout_device(prefer_host_api: Optional[str] = "WDM-KS",
                         exclude: Optional[tuple] = None) -> Optional[AudioDevice]:
    """Find the PC Line-In device used to capture FM-1's analog Line Out.

    A line input is identified by the substring ``line`` (English device
    names such as "Line input") or ``线路`` (Chinese "线路输入"). Microphone
    inputs are explicitly excluded so a fallback search can never resolve to a
    mic instead of the line input.

    Parameters
    ----------
    prefer_host_api : str, optional
        If given, line inputs on this host API are tried first (defaults to
        "WDM-KS" for lowest latency).
    exclude : tuple of str, optional
        Substrings (lowercase) that disqualify a device. Defaults to
        ``("mic", "麦克风", "microphone")``.

    Returns
    -------
    AudioDevice or None
    """
    exclude = exclude or ("mic", "麦克风", "microphone")

    def is_line(d: AudioDevice) -> bool:
        low = d.name.lower()
        if any(p in low for p in exclude):
            return False
        return ("line" in low) or ("线路" in low)

    candidates = [d for d in list_input_devices() if is_line(d)]
    if prefer_host_api:
        api_lower = prefer_host_api.lower()
        pref = [d for d in candidates
                if api_lower in sd.query_hostapis(d.host_api)["name"].lower()]
        if pref:
            candidates = pref

    return candidates[0] if candidates else None


def find_input_device(name_pattern: str,
                      host_api: Optional[str] = None,
                      prefer_channel_count: Optional[int] = None,
                      ) -> Optional[AudioDevice]:
    """Find an input device whose name contains *name_pattern*.

    Parameters
    ----------
    name_pattern : str
        Substring to match (case-insensitive) in device name.
        Use e.g. "Realtek" + "Line" by passing "Line" and checking
        caller-side, or pass a single keyword that uniquely identifies
        the device.
    host_api : str, optional
        If given, only match devices whose host API name contains this
        substring (case-insensitive).  Common values: "WDM-KS", "WASAPI",
        "MME".
    prefer_channel_count : int, optional
        If given, prefer devices with exactly this many input channels.
        Ties are broken by picking the first match.

    Returns
    -------
    AudioDevice or None
    """
    pattern_lower = name_pattern.lower()
    api_lower = host_api.lower() if host_api else None

    candidates: List[AudioDevice] = []
    for dev in list_input_devices():
        if pattern_lower not in dev.name.lower():
            continue
        if api_lower:
            dev_api = sd.query_hostapis(dev.host_api)["name"].lower()
            if api_lower not in dev_api:
                continue
        candidates.append(dev)

    if not candidates:
        return None

    if prefer_channel_count is not None:
        exact = [d for d in candidates if d.max_input_channels == prefer_channel_count]
        if exact:
            candidates = exact

    return candidates[0]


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
