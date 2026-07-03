import time
import threading
from typing import Callable, Optional
import mido
from mido import Message

from vaver.test.results import ResultStore


def _listen_worker(port_name: str, callback: Callable[[dict], None], stop_event: threading.Event):
    try:
        with mido.open_input(port_name) as port:
            port.callback = lambda msg: _on_msg(msg, callback, stop_event)
            while not stop_event.is_set():
                time.sleep(0.05)
    except Exception as e:
        if not stop_event.is_set():
            callback({"type": "error", "message": str(e)})


def _on_msg(msg: Message, callback: Callable[[dict], None], stop_event: threading.Event):
    if stop_event.is_set():
        return
    if msg.type == "control_change":
        callback({
            "type": "cc",
            "channel": msg.channel,
            "control": msg.control,
            "value": msg.value,
            "timestamp": time.time(),
        })
    elif msg.type == "note_on":
        callback({
            "type": "note_on",
            "channel": msg.channel,
            "note": msg.note,
            "velocity": msg.velocity,
            "timestamp": time.time(),
        })
    elif msg.type == "note_off":
        callback({
            "type": "note_off",
            "channel": msg.channel,
            "note": msg.note,
            "velocity": msg.velocity,
            "timestamp": time.time(),
        })
    elif msg.type == "program_change":
        callback({
            "type": "program_change",
            "channel": msg.channel,
            "program": msg.program,
            "timestamp": time.time(),
        })
    elif msg.type == "pitchwheel":
        callback({
            "type": "pitchwheel",
            "channel": msg.channel,
            "pitch": msg.pitch,
            "timestamp": time.time(),
        })
    elif msg.type == "sysex":
        callback({
            "type": "sysex",
            "data": list(msg.data) if msg.data else [],
            "timestamp": time.time(),
        })


def run_listener(output: str = "results/listen.csv", duration: float = 30.0,
                 port_name: Optional[str] = None) -> None:
    """Passive MIDI listener: records all inbound MIDI messages to CSV.

    Note: FM-1 knobs are local-only and do NOT emit MIDI CC.
    This tool is useful for:
      - Verifying Program Change / Note / Pitch Bend reception
      - Capturing SysEx dumps from the device
      - Confirming key press messages
    """
    from vaver.midi.port import MidiPort

    midi = MidiPort()
    midi.open_input(port_name)
    input_name = midi._input.name if midi._input else "unknown"

    store = ResultStore(
        output,
        ["timestamp", "port", "type", "channel", "control", "value",
         "note", "velocity", "program", "pitch", "sysex_data"],
    )
    collected: dict[str, list] = {}
    start = time.time()

    def on_event(ev: dict):
        row = {
            "timestamp": ev.get("timestamp", time.time()),
            "port": input_name,
            "type": ev.get("type", ""),
            "channel": ev.get("channel", ""),
            "control": ev.get("control", ""),
            "value": ev.get("value", ""),
            "note": ev.get("note", ""),
            "velocity": ev.get("velocity", ""),
            "program": ev.get("program", ""),
            "pitch": ev.get("pitch", ""),
            "sysex_data": str(ev.get("data", []))[:80],
        }
        store.write(row)
        msg_type = ev.get("type", "")
        if msg_type not in collected:
            collected[msg_type] = []
        collected[msg_type].append(ev)

    stop_event = threading.Event()
    worker = threading.Thread(
        target=_listen_worker,
        args=(input_name, on_event, stop_event),
        daemon=True,
    )
    worker.start()

    print(f"Listening on {input_name} for {duration}s...")
    print("FM-1 knobs are LOCAL-ONLY and will NOT appear here.")
    print("Use this to capture:")
    print("  - Key press/release (note_on/note_off)")
    print("  - Program Change messages (if FM-1 emits them)")
    print("  - SysEx dumps (use 'vaver test sysex --dx7-dump')")
    print("  - Any CC from external controllers connected to FM-1")
    print(f"\nAuto-stop in {duration}s. Ctrl+C to stop early.\n")

    try:
        time.sleep(duration)
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        worker.join(timeout=2)
        store.close()

    total = sum(len(v) for v in collected.values())
    print(f"\nRecorded {total} messages.")
    for msg_type, events in sorted(collected.items()):
        print(f"  {msg_type}: {len(events)} messages")
    print(f"\nSaved to: {output}")
