import time
from typing import List, Optional, Tuple
import click
import numpy as np

from mido import Message

from vaver.midi.port import MidiPort
from vaver.audio.capture import AudioCapture
from vaver.audio.device import find_fm1_audio
from vaver.test.results import ResultStore
from vaver.test.analyzer import analyze_change
from vaver.test.session import prompt_user


TEST_NOTE = 60  # C4


def _sysex_to_hex(data: list[int]) -> str:
    return " ".join(f"{b:02X}" for b in data)


def _with_note_bursts(midi: MidiPort, cap: AudioCapture,
                      action_fn,
                      attack_dur: float = 0.2,
                      sustain_dur: float = 0.3,
                      release_dur: float = 0.3,
                      burst_gap: float = 0.2,
                      settle_time: float = 0.5,
                      sr: int = 44100) -> Tuple[np.ndarray, np.ndarray, str]:
    """Two independent note bursts with full envelope.

    Resets sustain pedal (CC#64=0) before each burst.
    """
    midi.send_cc(64, 0)
    try:
        cap.start()
        time.sleep(0.05)
        midi.send_note_on(TEST_NOTE, velocity=100)
        time.sleep(attack_dur + sustain_dur)
        midi.send_note_off(TEST_NOTE)
        time.sleep(release_dur)
        baseline = cap.stop()
    except BaseException:
        midi.send_note_off(TEST_NOTE)
        raise

    midi.send_cc(64, 0)
    time.sleep(burst_gap)
    action_fn()
    time.sleep(settle_time)

    midi.send_cc(64, 0)
    try:
        cap.start()
        time.sleep(0.05)
        midi.send_note_on(TEST_NOTE, velocity=100)
        time.sleep(attack_dur + sustain_dur)
        midi.send_note_off(TEST_NOTE)
        time.sleep(release_dur)
        after = cap.stop()
    except BaseException:
        midi.send_note_off(TEST_NOTE)
        raise

    hint = analyze_change(baseline, after, sr)
    return baseline, after, hint


def run_sysex_test(dx7_dump: bool = False,
                   midi_device: Optional[str] = None,
                   audio_device: Optional[int] = None,
                   record_dir: str = "recordings/") -> None:
    """阶段三：SysEx / NRPN 探测。Batch 模式，自动写入 CSV，监听 input 端口。"""
    import os
    os.makedirs(record_dir, exist_ok=True)

    midi = MidiPort(channel=1)
    midi.open_output(midi_device)
    midi.open_input()

    fm1_in, _ = find_fm1_audio()
    audio_dev = audio_device if audio_device is not None else (fm1_in.index if fm1_in else None)

    cap = AudioCapture(
        device_index=audio_dev,
        sample_rate=44100,
        channels=2,
        output_path=f"{record_dir}sysex_baseline.wav",
    )

    csv_path = "results/sysex.csv"
    store = ResultStore(csv_path,
                        ["test", "sent_data", "received_messages",
                         "spectral_hint", "auto_changed", "notes"],
                        mode="w")

    received_log: List[str] = []

    def on_message(msg: Message) -> None:
        hex_str = " ".join(f"{b:02X}" for b in msg.bytes())
        received_log.append(hex_str)

    midi.set_callback(on_message)

    click.echo("=== Phase 3: SysEx / NRPN 探测 (batch mode, input monitor ON) ===\n")
    click.echo(f"Listening on: {midi._input.name if midi._input else 'None'}\n")

    def flush_log() -> List[str]:
        msgs = list(received_log)
        received_log.clear()
        return msgs

    try:
        # Step 1: Universal Device Inquiry
        click.echo("Step 1: Universal Device Inquiry")
        received_log.clear()
        time.sleep(0.1)

        def action1():
            midi.send_sysex([0xF0, 0x7E, 0x7F, 0x06, 0x01, 0xF7])

        _, _, hint1 = _with_note_bursts(midi, cap, action1, settle_time=3.0)
        cap.save(f"{record_dir}sysex_step1_inquiry.wav")
        msgs1 = flush_log()
        auto1 = "YES" if "可能已变" in hint1 else "NO"
        click.echo(f"  {hint1}  auto_changed={auto1}")
        click.echo(f"  Received: {msgs1 if msgs1 else '(none)'}")
        store.write({
            "test": "device_inquiry",
            "sent_data": "F0 7E 7F 06 01 F7",
            "received_messages": " | ".join(msgs1) if msgs1 else "",
            "spectral_hint": hint1,
            "auto_changed": auto1,
            "notes": "",
        })

        # Step 2: NRPN probe (param 0,0 value 0)
        click.echo("\nStep 2: NRPN 探测 (param=0,0 value=0)")
        received_log.clear()
        time.sleep(0.1)

        def action2():
            midi.send_cc(99, 0)
            midi.send_cc(98, 0)
            midi.send_cc(6, 0)
            midi.send_cc(38, 0)

        _, _, hint2 = _with_note_bursts(midi, cap, action2, settle_time=1.0)
        cap.save(f"{record_dir}sysex_step2_nrpn_0_0_0.wav")
        msgs2 = flush_log()
        auto2 = "YES" if "可能已变" in hint2 else "NO"
        click.echo(f"  {hint2}  auto_changed={auto2}")
        click.echo(f"  Received: {msgs2 if msgs2 else '(none)'}")
        store.write({
            "test": "nrpn_probe_param_0_0_value_0",
            "sent_data": "CC99=0 CC98=0 CC6=0 CC38=0",
            "received_messages": " | ".join(msgs2) if msgs2 else "",
            "spectral_hint": hint2,
            "auto_changed": auto2,
            "notes": "",
        })

        # Step 3: NRPN probe (param 0,1 value 127)
        click.echo("\nStep 3: NRPN 探测 (param=0,1 value=127)")
        received_log.clear()
        time.sleep(0.1)

        def action3():
            midi.send_cc(99, 0)
            midi.send_cc(98, 1)
            midi.send_cc(6, 127)
            midi.send_cc(38, 127)

        _, _, hint3 = _with_note_bursts(midi, cap, action3, settle_time=1.0)
        cap.save(f"{record_dir}sysex_step3_nrpn_0_1_127.wav")
        msgs3 = flush_log()
        auto3 = "YES" if "可能已变" in hint3 else "NO"
        click.echo(f"  {hint3}  auto_changed={auto3}")
        click.echo(f"  Received: {msgs3 if msgs3 else '(none)'}")
        store.write({
            "test": "nrpn_probe_param_0_1_value_127",
            "sent_data": "CC99=0 CC98=1 CC6=127 CC38=127",
            "received_messages": " | ".join(msgs3) if msgs3 else "",
            "spectral_hint": hint3,
            "auto_changed": auto3,
            "notes": "",
        })

        # Step 4: DX7 Voice Dump Request
        if dx7_dump:
            click.echo("\nStep 4: DX7 Voice Dump Request")
            received_log.clear()
            time.sleep(0.1)

            def action4():
                midi.send_sysex([0xF0, 0x43, 0x00, 0x09, 0x00, 0xF7])

            _, _, hint4 = _with_note_bursts(midi, cap, action4, settle_time=3.0)
            cap.save(f"{record_dir}sysex_step4_dx7_dump.wav")
            msgs4 = flush_log()
            auto4 = "YES" if "可能已变" in hint4 else "NO"
            click.echo(f"  {hint4}  auto_changed={auto4}")
            click.echo(f"  Received: {msgs4 if msgs4 else '(none)'}")
            store.write({
                "test": "dx7_voice_dump",
                "sent_data": "F0 43 00 09 00 F7",
                "received_messages": " | ".join(msgs4) if msgs4 else "",
                "spectral_hint": hint4,
                "auto_changed": auto4,
                "notes": "",
            })

        click.echo("\n=== Summary ===")
        with open(store.path, newline="", encoding="utf-8") as f:
            import csv
            reader = csv.DictReader(f)
            for row in reader:
                auto = row.get("auto_changed", "")
                hint = row.get("spectral_hint", "(no spectral data)")
                received = row.get("received_messages", "(none)")
                marker = " [AUTO-CHANGED]" if auto == "YES" else ""
                click.echo(f"  {row['test']}: {hint}{marker}")
                if received:
                    click.echo(f"    RX: {received}")

    finally:
        store.close()
        midi.close()
        click.echo(f"\nResults + recordings saved to results/sysex.csv + {record_dir}")
