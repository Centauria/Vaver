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


def find_active_line_input(midi_device: Optional[str] = None,
                          note: int = 60, sr: int = 44100,
                          test_duration: float = 0.3) -> Optional[AudioDevice]:
    """Detect which audio input the FM-1 is physically connected to.

    Instead of matching device names, this sends a MIDI note to the FM-1,
    records a short burst on every candidate input device, and picks the
    one with the strongest carrier signal.  Works with any audio interface.

    Parameters
    ----------
    midi_device : str, optional
        MIDI output port name (auto-detected if None).
    note : int
        MIDI note number to play (default 60 = C4).
    sr : int
        Sample rate.
    test_duration : float
        Recording length per candidate in seconds.

    Returns
    -------
    AudioDevice or None
    """
    import time
    import numpy as np

    # ── 1. MIDI auto-detect & open ────────────────────────────────────
    from vaver.midi.port import MidiPort
    midi = MidiPort()
    try:
        midi.open_output(midi_device)
    except RuntimeError:
        return None

    # Load 128 SINE preset — sustain is short but enough for detection
    midi.send_pc(127)
    time.sleep(0.3)

    # ── 2. Enumerate candidate input devices ──────────────────────────
    mic_exclude = ("mic", "麦克风", "microphone")
    fm1_exclude = ("fm-1", "fm1", "m-vave", "microsoft")
    virtual_exclude = ("virtual", "cable", "voicemeeter")
    all_inputs = list_input_devices()
    candidates: list[AudioDevice] = []
    for d in all_inputs:
        low = d.name.lower()
        skip = False
        for p in mic_exclude + fm1_exclude + virtual_exclude:
            if p in low:
                skip = True
                break
        if skip:
            continue
        if d.max_input_channels < 1:
            continue
        # Prefer WDM-KS, then WASAPI, then others
        candidates.append(d)

    if not candidates:
        midi.close()
        return None

    # ── 3. Fast path: only one candidate ─────────────────────────────
    if len(candidates) == 1:
        midi.close()
        return candidates[0]

    # ── 4. Test each candidate ────────────────────────────────────────
    n_samples = int(sr * test_duration)
    base_freq = 440.0 * (2.0 ** ((note - 69) / 12.0))
    carrier_hz = base_freq * 8.0  # FreqCoarse=8 for 128 SINE
    freq_bin_hz = sr / n_samples
    lo_bin = max(0, int((carrier_hz - 50) / freq_bin_hz))
    hi_bin = min(n_samples // 2, int((carrier_hz + 50) / freq_bin_hz))

    best_power = -1.0
    best_dev: Optional[AudioDevice] = None

    for d in candidates:
        midi.send_note_on(note)
        time.sleep(0.05)
        try:
            rec = sd.rec(n_samples, samplerate=sr, device=d.index,
                         channels=min(2, d.max_input_channels),
                         dtype='float32', blocking=True)
        except Exception:
            midi.send_note_off(note)
            continue
        midi.send_note_off(note)

        mono = rec.mean(axis=1) if rec.ndim > 1 else np.squeeze(rec)
        spec = np.abs(np.fft.rfft(mono))
        power = float(spec[lo_bin:hi_bin + 1].max()) if lo_bin <= hi_bin else 0.0

        if power > best_power:
            best_power = power
            best_dev = d
        time.sleep(0.05)

    # ── 5. Cleanup ────────────────────────────────────────────────────
    midi.close()

    if best_dev is None:
        return None
    if best_power < 1e-5:
        raise RuntimeError(
            "All input devices returned near-zero carrier power. "
            "Is the FM-1 connected, powered on, and producing audio?"
        )
    return best_dev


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
