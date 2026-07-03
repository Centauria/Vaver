from typing import Optional, Callable, List
import mido
from mido import Message

from vaver.midi.constants import FM1_CHANNEL_DEFAULT, FM1_CC, FM1_NOTE_NAMES, FM1_PAD_NOTES, FM1_TRANSPORT_NOTES


class MidiPort:
    def __init__(self, channel: int = FM1_CHANNEL_DEFAULT):
        self.channel = channel - 1
        self._output: Optional[mido.ports.IOPort] = None
        self._input: Optional[mido.ports.IOPort] = None
        self._callback: Optional[Callable[[Message], None]] = None

    @staticmethod
    def list_outputs() -> List[str]:
        return mido.get_output_names()

    @staticmethod
    def list_inputs() -> List[str]:
        return mido.get_input_names()

    @staticmethod
    def find_fm1_ports() -> dict:
        all_outputs = mido.get_output_names()
        all_inputs = mido.get_input_names()
        fm1_names = ("M-VAVE", "FM-1", "FM1")
        fm1_outputs = [p for p in all_outputs if any(fm1 in p for fm1 in fm1_names)]
        fm1_inputs = [p for p in all_inputs if any(fm1 in p for fm1 in fm1_names)]
        return {"outputs": fm1_outputs, "inputs": fm1_inputs}

    def open_output(self, port_name: Optional[str] = None) -> "MidiPort":
        if self._output is not None:
            return self
        if port_name is None:
            ports = self.list_outputs()
            fm1_names = ("M-VAVE", "FM-1", "FM1")
            fm1_ports = [p for p in ports if any(fm1 in p for fm1 in fm1_names)]
            port_name = fm1_ports[0] if fm1_ports else (ports[0] if ports else None)
        if port_name is None:
            raise RuntimeError("No MIDI output port found. Connect FM1 and retry.")
        self._output = mido.open_output(port_name)
        return self

    def open_input(self, port_name: Optional[str] = None) -> "MidiPort":
        if self._input is not None:
            return self
        if port_name is None:
            ports = self.list_inputs()
            fm1_names = ("M-VAVE", "FM-1", "FM1")
            fm1_ports = [p for p in ports if any(fm1 in p for fm1 in fm1_names)]
            port_name = fm1_ports[0] if fm1_ports else (ports[0] if ports else None)
        if port_name is None:
            raise RuntimeError("No MIDI input port found. Connect FM1 and retry.")
        self._input = mido.open_input(port_name, callback=self._on_message if self._callback else None)
        return self

    def _on_message(self, message: Message):
        if self._callback:
            self._callback(message)

    def set_callback(self, callback: Callable[[Message], None]) -> "MidiPort":
        self._callback = callback
        if self._input is not None:
            self._input.callback = callback
        return self

    def send(self, message: Message) -> None:
        if self._output is None:
            raise RuntimeError("MIDI output not opened. Call open_output() first.")
        self._output.send(message)

    def send_note_on(self, note: int, velocity: int = 100) -> None:
        self.send(Message("note_on", channel=self.channel, note=note, velocity=velocity))

    def send_note_off(self, note: int, velocity: int = 0) -> None:
        self.send(Message("note_off", channel=self.channel, note=note, velocity=velocity))

    def send_cc(self, control: int, value: int) -> None:
        if not 0 <= value <= 127:
            raise ValueError(f"CC value must be 0-127, got {value}")
        self.send(Message("control_change", channel=self.channel, control=control, value=value))

    def send_pc(self, program: int) -> None:
        if not 0 <= program <= 127:
            raise ValueError(f"PC value must be 0-127, got {program}")
        self.send(Message("program_change", channel=self.channel, program=program))

    def send_pitch_bend(self, value: int) -> None:
        if not -8192 <= value <= 8191:
            raise ValueError(f"Pitch bend value must be -8192..8191, got {value}")
        self.send(Message("pitchwheel", channel=self.channel, pitch=value))

    def send_aftertouch(self, pressure: int) -> None:
        self.send(Message("aftertouch", channel=self.channel, value=pressure))

    def send_polytouch(self, note: int, pressure: int) -> None:
        self.send(Message("polytouch", channel=self.channel, note=note, value=pressure))

    def send_sysex(self, data: List[int]) -> None:
        payload = [b for b in data if b not in (0xF0, 0xF7)]
        self.send(Message("sysex", data=payload))

    def send_dx7_param(self, param_number: int, value: int) -> None:
        """Send Yamaha DX7 SysEx Parameter Change.

        param_number: 0–155 (DX7 voice parameter number)
        value: 0–127 (7-bit)
        """
        if not 0 <= param_number <= 155:
            raise ValueError(f"DX7 param number must be 0-155, got {param_number}")
        if not 0 <= value <= 127:
            raise ValueError(f"Value must be 0-127, got {value}")
        if param_number <= 127:
            group = 0x00
            pp = param_number
        else:
            group = 0x01
            pp = param_number - 128
        channel = self.channel & 0x0F
        sub_status = 0x10
        data = [0x43, sub_status | channel, group, pp, value]
        self.send_sysex(data)

    def send_algo(self, algorithm: int) -> None:
        """Set DX7 Algorithm (0–31)."""
        if not 0 <= algorithm <= 31:
            raise ValueError(f"Algorithm must be 0-31, got {algorithm}")
        self.send_dx7_param(134, algorithm)

    def send_nrpn(self, param_msb: int, param_lsb: int, value_msb: int, value_lsb: int) -> None:
        self.send_cc(99, param_msb)
        self.send_cc(98, param_lsb)
        self.send_cc(6, value_msb)
        self.send_cc(38, value_lsb)

    def send_note_by_name(self, name: str, velocity: int = 100) -> None:
        name_upper = name.upper()
        if name_upper in FM1_NOTE_NAMES:
            note = FM1_NOTE_NAMES[name_upper]
        elif name_upper in FM1_PAD_NOTES:
            note = FM1_PAD_NOTES[name_upper]
        elif name_upper in FM1_TRANSPORT_NOTES:
            note = FM1_TRANSPORT_NOTES[name_upper]
        else:
            raise KeyError(f"Unknown FM1 note/pad name: {name}")
        self.send_note_on(note, velocity)

    def close(self) -> None:
        if self._output is not None:
            self._output.close()
            self._output = None
        if self._input is not None:
            self._input.close()
            self._input = None

    def __enter__(self) -> "MidiPort":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __repr__(self) -> str:
        out = self._output.name if self._output else "None"
        inp = self._input.name if self._input else "None"
        return f"MidiPort(ch={self.channel + 1}, output={out}, input={inp})"
