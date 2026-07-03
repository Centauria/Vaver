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


def _parse_cc_list(cc_str: str) -> list[int]:
    result = []
    for part in cc_str.split(","):
        p = part.strip()
        if p.isdigit():
            result.append(int(p))
    return result


def _with_note_bursts(midi: MidiPort, cap: AudioCapture,
                      action_fn,
                      note: int = TEST_NOTE,
                      velocity: int = 100,
                      attack_dur: float = 0.2,
                      sustain_dur: float = 0.5,
                      release_dur: float = 0.3,
                      cc_send_time: float = 0.25,
                      sr: int = 44100) -> Tuple[np.ndarray, np.ndarray, str]:
    """Two bursts: baseline (no CC change) vs after (CC sent mid-sustain).

    action_fn is called DURING the note's sustain phase so the synth applies
    the change in real time.  Pedal is reset before each burst.
    """
    midi.send_cc(64, 0)
    try:
        cap.start()
        time.sleep(0.05)
        midi.send_note_on(note, velocity=velocity)
        time.sleep(cc_send_time)
        time.sleep(attack_dur + sustain_dur - cc_send_time)
        midi.send_note_off(note)
        time.sleep(release_dur)
        baseline = cap.stop()
    except BaseException:
        midi.send_note_off(note)
        raise

    midi.send_cc(64, 0)
    time.sleep(0.2)
    try:
        cap.start()
        time.sleep(0.05)
        midi.send_note_on(note, velocity=velocity)
        time.sleep(cc_send_time)
        action_fn()
        time.sleep(attack_dur + sustain_dur - cc_send_time)
        midi.send_note_off(note)
        time.sleep(release_dur)
        after = cap.stop()
    except BaseException:
        midi.send_note_off(note)
        raise

    hint = analyze_change(baseline, after, sr)
    return baseline, after, hint


def run_cc_coarse(auto_mode: bool = True,
                  record_dir: str = "recordings/",
                  midi_device: Optional[str] = None,
                  audio_device: Optional[int] = None) -> None:
    """阶段二粗扫：CC 0-127 + Pitch Bend。

    每个 CC 在 C4 两次独立音符中发送 0→127→64，然后用频谱对比判断是否有变化。
    AUTO 模式：不停顿，全部自动写入 CSV，跑完后 review CSV 再手动验证。
    """
    import os
    os.makedirs(record_dir, exist_ok=True)

    midi = MidiPort(channel=1)
    midi.open_output(midi_device)

    fm1_in, _ = find_fm1_audio()
    audio_dev = audio_device if audio_device is not None else (fm1_in.index if fm1_in else None)

    cap = AudioCapture(device_index=audio_dev, sample_rate=44100, channels=2,
                       output_path=f"{record_dir}cc_coarse_baseline.wav")

    store = ResultStore(
        "results/cc_coarse.csv",
        ["cc_number", "value_0", "value_127", "value_64",
         "has_effect", "description", "spectral_hint", "notes"],
        mode="w",
    )

    click.echo("Coarse sweep: CC 0-127 + Pitch Bend (batch mode, no prompts).")
    click.echo("Review results/cc_coarse.csv after completion.\n")

    try:
        for cc in range(128):
            if 64 <= cc <= 69:
                store.write({
                    "cc_number": cc, "value_0": 0, "value_127": 127,
                    "value_64": 64, "has_effect": "?", "description": "",
                    "spectral_hint": "skipped", "notes": "hardware pedal CC",
                })
                continue

            def action_cc(v, cc=cc):
                midi.send_cc(cc, v)

            _, _, hint0 = _with_note_bursts(midi, cap, lambda: action_cc(0))
            _, _, hint127 = _with_note_bursts(midi, cap, lambda: action_cc(127))
            _, _, hint64 = _with_note_bursts(midi, cap, lambda: action_cc(64))

            combined_hint = f"v0:{hint0} | v127:{hint127} | v64:{hint64}"

            any_changed = any("可能已变" in h for h in [hint0, hint127, hint64])
            has_effect = "y" if any_changed else "n"
            store.write({
                "cc_number": cc,
                "value_0": 0,
                "value_127": 127,
                "value_64": 64,
                "has_effect": has_effect,
                "description": "",
                "spectral_hint": combined_hint,
                "notes": "",
            })
            if cc % 16 == 0:
                click.echo(f"  CC#{cc:3d}: {combined_hint}")

        # Pitch Bend sweep
        click.echo("\n--- Pitch Bend sweep ---")
        for pb_val, label in [(-8192, "min"), (0, "center"), (8191, "max")]:
            def pb_action(v=pb_val):
                midi.send_pitch_bend(v)

            _, _, hint = _with_note_bursts(midi, cap, pb_action)
            has_pb = "y" if "可能已变" in hint else "n"
            click.echo(f"  PitchBend {label} ({pb_val:+d}): {hint}")
            store.write({
                "cc_number": "PITCH_BEND",
                "value_0": pb_val,
                "value_127": "",
                "value_64": "",
                "has_effect": has_pb,
                "description": label,
                "spectral_hint": hint,
                "notes": "pitch_bend_test",
            })

        click.echo("\n=== Sweep complete. Review results/cc_coarse.csv ===")
        click.echo("CCs marked has_effect=y are candidates for manual verification.")

    finally:
        try:
            midi.send_cc(64, 0)
            midi.send_cc(123, 0)
            time.sleep(0.1)
        except Exception:
            pass
        store.close()
        midi.close()
        click.echo(f"\nResults saved to results/cc_coarse.csv")


def run_cc_fine(cc_numbers: str, points: int = 9,
                record_dir: str = "recordings/",
                midi_device: Optional[str] = None,
                audio_device: Optional[int] = None) -> None:
    """细扫指定 CC，每个值在两次独立音符中测试。"""
    import os
    os.makedirs(record_dir, exist_ok=True)

    targets = _parse_cc_list(cc_numbers)
    if not targets:
        click.echo("Please provide CC numbers, e.g.: vaver test cc fine 20,21,45")
        return

    step_values = [int(x * 127 / (points - 1)) for x in range(points)]

    midi = MidiPort(channel=1)
    midi.open_output(midi_device)

    fm1_in, _ = find_fm1_audio()
    audio_dev = audio_device if audio_device is not None else (fm1_in.index if fm1_in else None)

    cap = AudioCapture(device_index=audio_dev, sample_rate=44100, channels=2,
                       output_path=f"{record_dir}cc_fine_baseline.wav")

    store = ResultStore(
        "results/cc_fine.csv",
        ["cc_number", "value", "screen_value", "sound_description",
         "spectral_hint", "notes"],
        mode="w",
    )

    click.echo(f"Fine sweep CC {targets} with {points} points each: {step_values}")

    try:
        for cc in targets:
            for v in step_values:
                def action(v=v):
                    midi.send_cc(cc, v)

                _, _, hint = _with_note_bursts(midi, cap, action)
                label = f"CC#{cc} = {v}"
                click.echo(f"  {label}  {hint}")

                ans = prompt_user("  Screen value + description (or skip/quit)")
                if ans == "quit":
                    raise SystemExit(0)
                if ans == "skip":
                    store.write({
                        "cc_number": cc, "value": v, "screen_value": "",
                        "sound_description": "", "spectral_hint": hint, "notes": "skip",
                    })
                    continue

                parts = ans.split(None, 1)
                screen_val = parts[0] if parts else ""
                sound_desc = parts[1] if len(parts) > 1 else ""
                store.write({
                    "cc_number": cc, "value": v, "screen_value": screen_val,
                    "sound_description": sound_desc, "spectral_hint": hint, "notes": "",
                })
    finally:
        store.close()
        midi.close()
        click.echo(f"\nResults saved to results/cc_fine.csv")


def run_cc_14bit(cc_numbers: str,
                 record_dir: str = "recordings/",
                 midi_device: Optional[str] = None,
                 audio_device: Optional[int] = None) -> None:
    """验证指定 CC 是否存在 14bit 精度 (CC + CC+32 LSB)。"""
    import os
    os.makedirs(record_dir, exist_ok=True)

    targets = _parse_cc_list(cc_numbers)
    if not targets:
        click.echo("Please provide CC numbers, e.g.: vaver test cc 14bit 20,21")
        return

    midi = MidiPort(channel=1)
    midi.open_output(midi_device)

    fm1_in, _ = find_fm1_audio()
    audio_dev = audio_device if audio_device is not None else (fm1_in.index if fm1_in else None)

    cap = AudioCapture(device_index=audio_dev, sample_rate=44100, channels=2,
                       output_path=f"{record_dir}cc_14bit_baseline.wav")

    store = ResultStore(
        "results/cc_14bit.csv",
        ["cc_number", "lsb_cc", "msb_value", "lsb_value",
         "spectral_hint", "resolution_improved", "notes"],
        mode="w",
    )

    click.echo(f"14-bit test CC {targets}: CC=n (MSB) + CC=n+32 (LSB)\n")

    try:
        for cc in targets:
            lsb_cc = cc + 32
            for msb in [0, 64, 127]:
                for lsb in [0, 64, 127]:
                    def action(msb=msb, lsb=lsb, lsb_cc=lsb_cc):
                        midi.send_cc(cc, msb)
                        midi.send_cc(lsb_cc, lsb)

                    _, _, hint = _with_note_bursts(midi, cap, action)
                    label = f"CC#{cc}={msb} CC#{lsb_cc}={lsb}"
                    click.echo(f"  {label}  {hint}")

                    ans = prompt_user("  Resolution improved? (y/n/skip/quit)")
                    if ans == "quit":
                        raise SystemExit(0)
                    if ans == "skip":
                        store.write({
                            "cc_number": cc, "lsb_cc": lsb_cc,
                            "msb_value": msb, "lsb_value": lsb,
                            "spectral_hint": hint, "resolution_improved": "?",
                            "notes": "skip",
                        })
                        continue

                    store.write({
                        "cc_number": cc, "lsb_cc": lsb_cc,
                        "msb_value": msb, "lsb_value": lsb,
                        "spectral_hint": hint, "resolution_improved": ans,
                        "notes": "",
                    })
    finally:
        store.close()
        midi.close()
        click.echo(f"\nResults saved to results/cc_14bit.csv")
