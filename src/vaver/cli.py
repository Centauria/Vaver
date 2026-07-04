import click
import time

from vaver.midi.port import MidiPort
from vaver.midi.constants import FM1_CC, FM1_NOTE_NAMES
from vaver.audio.capture import AudioCapture
from vaver.audio.device import print_all_devices, find_fm1_audio, list_input_devices
from vaver.config import VaverConfig


@click.group()
def cli():
    pass


@cli.command("list-devices")
def list_devices_cmd():
    click.echo("=== MIDI Output Ports ===")
    outputs = MidiPort.list_outputs()
    if outputs:
        for i, name in enumerate(outputs):
            click.echo(f"  [{i}] {name}")
    else:
        click.echo("  (none found)")

    click.echo("\n=== MIDI Input Ports ===")
    inputs = MidiPort.list_inputs()
    if inputs:
        for i, name in enumerate(inputs):
            click.echo(f"  [{i}] {name}")
    else:
        click.echo("  (none found)")

    click.echo("\n=== Audio Devices ===")
    print_all_devices()

    click.echo("\n=== FM1 Auto-Detection ===")
    fm1_midi = MidiPort.find_fm1_ports()
    if fm1_midi["outputs"]:
        all_out = MidiPort.list_outputs()
        idx = all_out.index(fm1_midi["outputs"][0])
        click.echo(f"  FM1 MIDI Output:  idx={idx} {fm1_midi['outputs'][0]}")
    else:
        click.echo("  FM1 MIDI Output:  not found")
    if fm1_midi["inputs"]:
        all_in = MidiPort.list_inputs()
        idx = all_in.index(fm1_midi["inputs"][0])
        click.echo(f"  FM1 MIDI Input:   idx={idx} {fm1_midi['inputs'][0]}")
    else:
        click.echo("  FM1 MIDI Input:   not found")
    fm1_in, fm1_out = find_fm1_audio()
    if fm1_in:
        click.echo(f"  FM1 Audio Input:  idx={fm1_in.index} {fm1_in.name}")
    else:
        click.echo("  FM1 Audio Input:  not found")
    if fm1_out:
        click.echo(f"  FM1 Audio Output: idx={fm1_out.index} {fm1_out.name}")
    else:
        click.echo("  FM1 Audio Output: not found")


@cli.command("send-note")
@click.argument("note", type=str)
@click.option("--velocity", "-v", default=100, show_default=True, type=click.IntRange(0, 127))
@click.option("--duration", "-d", default=0.5, show_default=True, type=float)
@click.option("--channel", "-c", default=1, show_default=True, type=click.IntRange(1, 16))
@click.option("--midi-device", "-m", default=None, help="MIDI output port name (auto-detect FM1 if omitted)")
@click.option("--wait/--no-wait", default=True, show_default=True, help="Wait for note-off before returning")
def send_note_cmd(note: str, velocity: int, duration: float, channel: int, midi_device: str | None, wait: bool):
    config = VaverConfig(midi_channel=channel, midi_device=midi_device)
    with MidiPort(channel=config.midi_channel) as midi:
        midi.open_output(midi_device)
        try:
            note_num = int(note)
        except ValueError:
            note_num = None
            for key, val in FM1_NOTE_NAMES.items():
                if key.lower() == note.lower():
                    note_num = val
                    break
            if note_num is None:
                raise click.BadParameter(f"Unknown note: {note}")
        midi.send_note_on(note_num, velocity)
        click.echo(f"Sent note_on {note_num} vel={velocity} ch={channel}")
        if duration > 0 and wait:
            click.echo(f"Holding for {duration}s...")
            click.pause(info="")
            midi.send_note_off(note_num)
            click.echo(f"Sent note_off {note_num}")


@cli.command("send-cc")
@click.argument("control", type=str)
@click.argument("value", type=click.IntRange(0, 127))
@click.option("--channel", "-c", default=1, show_default=True, type=click.IntRange(1, 16))
@click.option("--midi-device", "-m", default=None)
def send_cc_cmd(control: str, value: int, channel: int, midi_device: str | None):
    try:
        cc_num = int(control)
    except ValueError:
        cc_upper = control.upper()
        if cc_upper in FM1_CC:
            cc_num = FM1_CC[cc_upper]
        else:
            raise click.BadParameter(f"Unknown CC control: {control}")
    with MidiPort(channel=channel) as midi:
        midi.open_output(midi_device)
        midi.send_cc(cc_num, value)
        click.echo(f"Sent CC {cc_num}={value} ch={channel}")


@cli.command("send-algo")
@click.argument("algorithm", type=click.IntRange(0, 31))
@click.option("--channel", "-c", default=1, show_default=True, type=click.IntRange(1, 16))
@click.option("--midi-device", "-m", default=None)
def send_algo_cmd(algorithm: int, channel: int, midi_device: str | None):
    """Send DX7 SysEx Algorithm change (0–31)."""
    with MidiPort(channel=channel) as midi:
        midi.open_output(midi_device)
        midi.send_algo(algorithm)
        click.echo(f"Sent Algorithm={algorithm} ch={channel}")


@cli.command("send-param")
@click.argument("param", type=int)
@click.argument("value", type=click.IntRange(0, 127))
@click.option("--channel", "-c", default=1, show_default=True, type=click.IntRange(1, 16))
@click.option("--midi-device", "-m", default=None)
@click.option("--preset", "-p", default=127, show_default=True, type=click.IntRange(0, 127),
              help="Load this preset first to establish a clean base state")
@click.option("--no-preset", is_flag=True, help="Skip preset reload")
def send_param_cmd(param: int, value: int, channel: int, midi_device: str | None,
                   preset: int, no_preset: bool):
    """Send a single DX7 SysEx parameter to FM-1.

    First reloads preset 127 (or --preset) to clear any previous state,
    then sends PARAM=VALUE.  Watch the FM-1 screen for the change.
    """
    if not 0 <= param <= 155:
        raise click.BadParameter(f"DX7 param must be 0-155, got {param}")
    with MidiPort(channel=channel) as midi:
        midi.open_output(midi_device)
        if not no_preset:
            midi.send_pc(preset)
            click.echo(f"Loaded preset {preset} to clear state")
            time.sleep(2.0)
        midi.send_dx7_param(param, value)
        click.echo(f"Sent param {param}={value} ch={channel}  -- check FM-1 screen!")


@cli.command("record")
@click.argument("output", default="output.wav", type=click.Path())
@click.option("--sample-rate", "-sr", default=44100, show_default=True, type=int)
@click.option("--channels", "-ch", default=2, show_default=True, type=click.IntRange(1, 8))
@click.option("--duration", "-d", default=None, type=float, help="Duration in seconds (omit for manual stop)")
@click.option("--device", "-dev", default=None, type=int, help="Audio device index (auto-detect FM1 if omitted)")
@click.option("--note", "-n", default=None, type=str, help="MIDI note to send while recording")
@click.option("--note-velocity", default=100, show_default=True, type=click.IntRange(0, 127))
@click.option("--cc", default=None, type=(str, int), multiple=True, help="CC control=value (repeatable)")
@click.option("--midi-channel", default=1, show_default=True, type=click.IntRange(1, 16))
@click.option("--midi-device", "-m", default=None, help="MIDI output port")
def record_cmd(
    output: str,
    sample_rate: int,
    channels: int,
    duration: float | None,
    device: int | None,
    note: str | None,
    note_velocity: int,
    cc: tuple,
    midi_channel: int,
    midi_device: str | None,
):
    audio_dev = device
    if audio_dev is None:
        fm1_audio_in, _ = find_fm1_audio()
        if fm1_audio_in:
            audio_dev = fm1_audio_in.index
            click.echo(f"Auto-detected FM1 audio input: idx={audio_dev} {fm1_audio_in.name}")
        else:
            click.echo("Auto-detect: no FM1 audio found, using default device")

    capture = AudioCapture(
        device_index=audio_dev,
        sample_rate=sample_rate,
        channels=channels,
        output_path=output,
    )

    midi_port = None
    try:
        if note or cc:
            midi_port = MidiPort(channel=midi_channel)
            midi_port.open_output(midi_device)

        if duration:
            if midi_port:
                if note:
                    try:
                        n = int(note)
                    except ValueError:
                        n = None
                        for key, val in FM1_NOTE_NAMES.items():
                            if key.lower() == note.lower():
                                n = val
                                break
                        if n is None:
                            raise click.BadParameter(f"Unknown note: {note}")
                    midi_port.send_note_on(n, note_velocity)
                for ctrl_str, val in cc:
                    try:
                        cc_num = int(ctrl_str)
                    except ValueError:
                        cc_upper = ctrl_str.upper()
                        cc_num = FM1_CC.get(cc_upper)
                        if cc_num is None:
                            raise click.BadParameter(f"Unknown CC: {ctrl_str}")
                    midi_port.send_cc(cc_num, val)

            click.echo(f"Recording {duration}s at {sample_rate}Hz/{channels}ch...")
            capture.start()
            time.sleep(duration)
            frames = capture.stop()
            if midi_port and note:
                midi_port.send_note_off(n)
            path = capture.save(frames=frames)
            click.echo(f"Saved: {path} ({capture.elapsed:.1f}s, {frames.shape[0]} frames)")
        else:
            click.echo(
                f"Recording {sample_rate}Hz/{channels}ch... Press Ctrl+C to stop."
            )
            capture.start()
            if midi_port:
                if note:
                    try:
                        n = int(note)
                    except ValueError:
                        n = None
                        for key, val in FM1_NOTE_NAMES.items():
                            if key.lower() == note.lower():
                                n = val
                                break
                        if n is None:
                            raise click.BadParameter(f"Unknown note: {note}")
                    midi_port.send_note_on(n, note_velocity)
                for ctrl_str, val in cc:
                    try:
                        cc_num = int(ctrl_str)
                    except ValueError:
                        cc_upper = ctrl_str.upper()
                        cc_num = FM1_CC.get(cc_upper)
                        if cc_num is None:
                            raise click.BadParameter(f"Unknown CC: {ctrl_str}")
                    midi_port.send_cc(cc_num, val)
            try:
                while True:
                    time.sleep(0.1)
            except KeyboardInterrupt:
                pass
            frames = capture.stop()
            if midi_port and note:
                midi_port.send_note_off(n)
            path = capture.save(frames=frames)
            click.echo(f"\nSaved: {path} ({capture.elapsed:.1f}s, {frames.shape[0]} frames)")

    finally:
        if midi_port:
            midi_port.close()


@cli.command("session")
@click.argument("output", default="session.wav", type=click.Path())
@click.option("--note", "-n", default="C4", show_default=True, type=str)
@click.option("--note-velocity", default=100, show_default=True, type=click.IntRange(0, 127))
@click.option("--duration", "-d", default=5.0, show_default=True, type=float)
@click.option("--sample-rate", "-sr", default=44100, show_default=True, type=int)
@click.option("--channels", "-ch", default=2, show_default=True, type=click.IntRange(1, 8))
@click.option("--midi-channel", default=1, show_default=True, type=click.IntRange(1, 16))
@click.option("--midi-device", "-m", default=None)
@click.option("--audio-device", "-a", default=None, type=int)
def session_cmd(
    output: str,
    note: str,
    note_velocity: int,
    duration: float,
    sample_rate: int,
    channels: int,
    midi_channel: int,
    midi_device: str | None,
    audio_device: int | None,
):
    audio_dev = audio_device
    if audio_dev is None:
        fm1_audio_in, _ = find_fm1_audio()
        if fm1_audio_in:
            audio_dev = fm1_audio_in.index

    capture = AudioCapture(
        device_index=audio_dev,
        sample_rate=sample_rate,
        channels=channels,
        output_path=output,
    )

    try:
        n = int(note)
    except ValueError:
        n = None
        for key, val in FM1_NOTE_NAMES.items():
            if key.lower() == note.lower():
                n = val
                break
        if n is None:
            raise click.BadParameter(f"Unknown note: {note}")

    with MidiPort(channel=midi_channel) as midi:
        midi.open_output(midi_device)
        click.echo(f"Session: note={note}({n}) dur={duration}s sr={sample_rate} ch={channels}")
        capture.start()
        midi.send_note_on(n, note_velocity)
        try:
            time.sleep(duration)
        finally:
            midi.send_note_off(n)
            frames = capture.stop()
            path = capture.save(frames=frames)
            click.echo(f"Saved: {path} ({capture.elapsed:.1f}s, {frames.shape[0]} frames)")

@click.group("test")
def test_group():
    """MIDI 协议探测测试套件（交互式，需人工配合）。"""
    pass


@test_group.command("listen")
@click.option("--output", default="results/listen.csv", show_default=True)
@click.option("--duration", "-d", default=30.0, show_default=True, help="监听时长（秒）")
@click.option("--midi-device", "-m", default=None, help="MIDI input port (auto)")
def test_listen_cmd(output: str, duration: float, midi_device: str | None):
    """被动侦听：记录面板旋钮/按键产生的 MIDI 消息。"""
    from vaver.test.listener import run_listener
    run_listener(output=output, duration=duration, port_name=midi_device)


@test_group.command("pc")
@click.option("--sample", default="0,1,2,63,64,65,126,127", show_default=True,
              help="要测试的 PC 编号列表（逗号分隔）")
@click.option("--all", "sample_all", is_flag=True, help="测试全部 128 个 PC")
@click.option("--bank", is_flag=True, help="同时测试 Bank Select (CC0/CC32)")
@click.option("--record-dir", default="recordings/", show_default=True)
@click.option("--midi-device", "-m", default=None)
@click.option("--audio-device", "-a", default=None, type=int)
def test_pc_cmd(sample: str, sample_all: bool, bank: bool, record_dir: str,
                midi_device: str | None, audio_device: int | None):
    """阶段一：Program Change 预设切换测试。"""
    from vaver.test.program_change import run_program_change
    run_program_change(sample=sample, sample_all=sample_all, with_bank=bank,
                       record_dir=record_dir, midi_device=midi_device,
                       audio_device=audio_device)


@test_group.group("cc")
def test_cc_group():
    """阶段二：Control Change 参数探测。"""
    pass


@test_cc_group.command("coarse")
@click.option("--auto/--manual", default=True, show_default=True,
              help="AUTO: 仅频谱有变化时才询问；MANUAL: 每个 CC 都确认")
@click.option("--record-dir", default="recordings/", show_default=True)
@click.option("--midi-device", "-m", default=None)
@click.option("--audio-device", "-a", default=None, type=int)
def test_cc_coarse_cmd(auto: bool, record_dir: str, midi_device: str | None,
                       audio_device: int | None):
    """粗扫 CC 0-127，筛选有效编号。"""
    from vaver.test.cc_sweep import run_cc_coarse
    run_cc_coarse(auto_mode=auto, record_dir=record_dir,
                  midi_device=midi_device, audio_device=audio_device)


@test_cc_group.command("fine")
@click.argument("cc_numbers", required=True)
@click.option("--points", default=9, show_default=True, help="每个 CC 的采样点数")
@click.option("--record-dir", default="recordings/", show_default=True)
@click.option("--midi-device", "-m", default=None)
@click.option("--audio-device", "-a", default=None, type=int)
def test_cc_fine_cmd(cc_numbers: str, points: int, record_dir: str,
                     midi_device: str | None, audio_device: int | None):
    """细扫指定 CC，9 档采样摸清映射。用法: test cc fine 20,21,45"""
    from vaver.test.cc_sweep import run_cc_fine
    run_cc_fine(cc_numbers, points=points, record_dir=record_dir,
                midi_device=midi_device, audio_device=audio_device)


@test_cc_group.command("14bit")
@click.argument("cc_numbers", required=True)
@click.option("--record-dir", default="recordings/", show_default=True)
@click.option("--midi-device", "-m", default=None)
@click.option("--audio-device", "-a", default=None, type=int)
def test_cc_14bit_cmd(cc_numbers: str, record_dir: str, midi_device: str | None,
                      audio_device: int | None):
    """验证指定 CC 是否存在 14bit 精度 (CC + CC+32 LSB)。用法: test cc 14bit 20,21"""
    from vaver.test.cc_sweep import run_cc_14bit
    run_cc_14bit(cc_numbers, record_dir=record_dir,
                 midi_device=midi_device, audio_device=audio_device)


@test_group.command("sysex")
@click.option("--dx7-dump", is_flag=True, help="同时发送 DX7 Voice Dump Request")
@click.option("--midi-device", "-m", default=None)
@click.option("--audio-device", "-a", default=None, type=int)
@click.option("--record-dir", default="recordings/", show_default=True)
def test_sysex_cmd(dx7_dump: bool, midi_device: str | None,
                   audio_device: int | None, record_dir: str):
    """阶段三：SysEx 探测 (Device Inquiry + NRPN + DX7 dump)。"""
    from vaver.test.sysex import run_sysex_test
    run_sysex_test(dx7_dump=dx7_dump, midi_device=midi_device,
                   audio_device=audio_device, record_dir=record_dir)


@test_group.command("sysex-params")
@click.option("--yaml", "yaml_path", default="001 PIANO 1.yaml",
              show_default=True, help="Baseline YAML voice file")
@click.option("--from-param", default=0, show_default=True, type=int,
              help="Start from this DX7 param number")
@click.option("--to-param", default=155, show_default=True, type=int,
              help="End at this DX7 param number")
@click.option("--no-sim", is_flag=True, help="Disable simulator comparison")
@click.option("--record-dir", default="recordings/sysex_params/", show_default=True)
@click.option("--midi-device", "-m", default=None)
@click.option("--audio-device", "-a", default=None, type=int)
@click.option("--sr", default=44100, show_default=True, type=int)
def test_sysex_params_cmd(yaml_path: str, from_param: int, to_param: int,
                          no_sim: bool, record_dir: str,
                          midi_device: str | None, audio_device: int | None,
                          sr: int):
    """阶段三增强：全自动 SysEX 参数验证（含 FM 模拟器对照）。"""
    from vaver.test.sysex_params import run_sysex_param_test
    run_sysex_param_test(
        yaml_path=yaml_path,
        from_param=from_param,
        to_param=to_param,
        record_dir=record_dir,
        midi_device=midi_device,
        audio_device=audio_device,
        use_sim=not no_sim,
        sr=sr,
    )


@test_group.command("promote")
@click.argument("csv_file", required=True, type=click.Path(exists=True))
@click.option("--target", required=True, type=click.Path(), help="输出文件路径")
@click.option("--dry-run", is_flag=True, help="只打印到 stdout，不写文件")
def test_promote_cmd(csv_file: str, target: str, dry_run: bool):
    """将 CSV 测试结果固化进 Python 常量文件。用法: test promote results/cc_fine.csv --target src/vaver/midi/fm1_params.py"""
    from vaver.test.promote import run_promote
    run_promote(csv_file, target, dry_run=dry_run)


cli.add_command(test_group)


if __name__ == "__main__":
    cli()
