import time
from typing import Optional, Tuple
import click
import numpy as np

from vaver.midi.port import MidiPort
from vaver.audio.capture import AudioCapture
from vaver.audio.device import find_fm1_audio
from vaver.test.results import ResultStore
from vaver.test.analyzer import analyze_change
from vaver.test.session import prompt_user

TEST_NOTE = 60  # C4


def _record_note_burst(midi: MidiPort, cap: AudioCapture,
                        note: int = TEST_NOTE,
                        velocity: int = 100,
                        attack_dur: float = 0.2,
                        sustain_dur: float = 0.3,
                        release_dur: float = 0.3) -> np.ndarray:
    """Full envelope: pedal_off → note_on → attack+sustain → note_off → release → stop."""
    midi.send_cc(64, 0)
    try:
        cap.start()
        time.sleep(0.05)
        midi.send_note_on(note, velocity=velocity)
        time.sleep(attack_dur + sustain_dur)
        midi.send_note_off(note)
        time.sleep(release_dur)
        return cap.stop()
    except BaseException:
        midi.send_note_off(note)
        raise


def run_program_change(sample: str = "0,1,2,63,64,65,126,127",
                        sample_all: bool = False,
                        with_bank: bool = False,
                        record_dir: str = "recordings/",
                        midi_device: Optional[str] = None,
                        audio_device: Optional[int] = None) -> None:
    """阶段一：Program Change 预设切换测试。

    每个 PC 在 C4 发声状态下对比：先录当前预设的音色，再切 PC 再录新预设的音色。
    """
    import os
    os.makedirs(record_dir, exist_ok=True)

    if sample_all:
        programs = list(range(128))
    else:
        programs = [int(x.strip()) for x in sample.split(",") if x.strip().isdigit()]

    store = ResultStore(
        "results/program_change.csv",
        ["sent_pc", "sent_bank_msb", "sent_bank_lsb", "screen_display",
         "sound_description", "spectral_hint", "notes"],
        mode="w",
    )

    midi = MidiPort(channel=1)
    midi.open_output(midi_device)

    fm1_in, _ = find_fm1_audio()
    audio_dev = audio_device if audio_device is not None else (fm1_in.index if fm1_in else None)

    cap = AudioCapture(device_index=audio_dev, sample_rate=44100, channels=2,
                       output_path=f"{record_dir}pc_baseline.wav")

    click.echo(f"Testing {len(programs)} program changes with note C4.")
    click.echo("Each PC: record current preset sound → send PC → record new preset sound → compare.\n")

    try:
        for pc in programs:
            bank_tests = [(0, 0)]
            if with_bank:
                bank_tests.extend([(0, 1), (1, 0), (1, 1)])

            for bank_msb, bank_lsb in bank_tests:
                if bank_msb or bank_lsb:
                    midi.send_cc(0, bank_msb)
                    midi.send_cc(32, bank_lsb)

                label = f"PC={pc}" + (f" bank=({bank_msb},{bank_lsb})" if with_bank else "")

                # Record "before" sound (current preset)
                baseline = _record_note_burst(midi, cap, note=TEST_NOTE)
                cap.save(f"{record_dir}pc_{pc:03d}_bank{bank_msb}{bank_lsb}_before.wav",
                         frames=baseline)

                # Send PC
                midi.send_pc(pc)
                time.sleep(0.8)

                # Record "after" sound (new preset)
                after = _record_note_burst(midi, cap, note=TEST_NOTE)
                cap.save(f"{record_dir}pc_{pc:03d}_bank{bank_msb}{bank_lsb}_after.wav",
                         frames=after)

                hint = analyze_change(baseline, after, 44100)
                click.echo(f"  {label}  {hint}")

                ans = prompt_user("  Screen shows? (or skip/quit)")
                if ans == "quit":
                    raise SystemExit(0)
                if ans == "skip":
                    store.write({
                        "sent_pc": pc,
                        "sent_bank_msb": bank_msb,
                        "sent_bank_lsb": bank_lsb,
                        "screen_display": "SKIP",
                        "sound_description": "",
                        "spectral_hint": hint,
                        "notes": "",
                    })
                    continue

                parts = ans.split(None, 1)
                screen_display = parts[0] if parts else ans
                sound_desc = parts[1] if len(parts) > 1 else ""

                store.write({
                    "sent_pc": pc,
                    "sent_bank_msb": bank_msb,
                    "sent_bank_lsb": bank_lsb,
                    "screen_display": screen_display,
                    "sound_description": sound_desc,
                    "spectral_hint": hint,
                    "notes": "",
                })
    finally:
        store.close()
        midi.close()
        click.echo(f"\nResults saved to results/program_change.csv")
