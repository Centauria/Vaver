# Vaver — FM-1 Synthesizer Calibration & Automated Testing

## 项目概述

Vaver 是一个用于校准和测试 **M-VAVE FM-1** 硬件 FM 合成器的 Python 工具包。FM-1 是一款预算 DX7 风格合成器，通过 MIDI SysEx 可编程。项目目标：

1. **逆向工程** FM-1 的 MIDI 协议（SysEx parameter change）
2. **校准** FM-1 的 6 个 operator × 4-stage envelope（Rate/Level）
3. **自动化测试** 所有 156 个 voice parameter，对比硬件 vs 软件 simulator

## 项目结构

```
vaver/
├── src/vaver/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py                 # Click CLI (record, test, send-note, etc.)
│   ├── config.py              # Configuration dataclass
│   ├── audio/
│   │   ├── __init__.py
│   │   ├── capture.py         # AudioCapture (sounddevice wrapper)
│   │   └── device.py          # FM-1 audio device auto-detection
│   ├── midi/
│   │   ├── __init__.py
│   │   ├── port.py            # MidiPort (mido wrapper)
│   │   └── constants.py       # FM-1 CC, note names, channel defaults
│   └── test/
│       ├── __init__.py
│       ├── sysex_params.py    # Core: DX7Synth, _Env, automated test harness
│       ├── sysex.py           # SysEx protocol tests
│       ├── cc_sweep.py        # CC parameter sweep tests
│       ├── program_change.py  # Program change tests
│       ├── envelope_data.py   # Hardware-calibrated lookup tables (R1-R4, L1-L4)
│       ├── analyzer.py        # Spectral analysis (STFT, cosine distance)
│       ├── results.py         # ResultStore (CSV output)
│       ├── listener.py        # MIDI listener for debugging
│       ├── session.py         # Session recorder
│       └── promote.py         # CSV → Python file generator
├── scripts/
│   ├── calibrate_full*.py     # Full envelope calibration (latest)
│   ├── calibrate_levels*.py   # Level amplitude measurement
│   ├── calibrate_rates*.py    # Rate time measurement
│   ├── render_compare.py      # Hardware vs simulator render
│   └── measure_envelope.py    # Original envelope measurement
├── tests/                     # pytest unit tests
├── docs/
│   └── findings.md            # All discoveries & calibration data
├── results/
│   ├── envelope_calibration.csv  # Latest R1-R4/L1-L4 measurement data
│   └── read_calibration.m        # MATLAB reader/plotter
├── recordings/                # WAV files (hardware + simulator)
├── 128 SINE.yaml              # Calibration preset (Algorithm 32, OP6 only)
├── 001 PIANO 1.yaml           # Baseline preset (Algorithm 19)
└── tune_v35.py                # Legacy tuning script
```

## 核心发现

### 1. MIDI 协议
- **FM-1 是 write-only 设备**：SysEx 读回全部失败（voice dump, param request, device inquiry）
- **可靠写入方式**：`send_pc(127)` + `send_dx7_param(n, v)`，每个 param 间隔 300ms+
- **OP 编号反转**：FM-1 屏幕 OP(N) = DX7 param for OP(7-N)

### 2. Envelope 校准（最新）

**Level 映射（标准 DX7）**：
- L=0 = 最小振幅，L=99 = 最大振幅
- L1 峰值：L1=99 → 0.059，L1=80 → 0.012，L1=60 → 0.002
- L2/L3/L4 低值平台（0-60 ≈ 0.002），高值快速上升（99 → 0.04-0.06）

**Rate 映射**：
- R1：hardware 比旧表快 26x（R1=99: 1.8ms vs 旧表 48ms）
- R2/R3：0-30 平台期（~1.04s），40+ 才开始加速
- R4：0-30 长 hold（>1s），40+ 才开始 release

**关键硬件特性**：
- L4≠0 时声音永远不停（sustain forever）
- FM-1 不能通过改 L4 停止已发声的音，必须 `PC#0 → PC#127` 切换 preset

**音阶曲线（L Curve / R Curve）**：
- 屏幕显示：**LN** = Linear（线性），**EX** = Exponential（指数）
- 四个选项：`-LN`(0), `-EX`(1), `+LN`(2), `+EX`(3)
- 所有 6 个 OP 已验证，屏幕响应与 SysEx 发送一致

### 3. Simulator 实现
- `src/vaver/test/sysex_params.py` 包含完整 DX7 FM 合成器
- `DX7Synth.render()` 输出 float32 WAV
- `_Env` class 实现 4-stage envelope with calibrated tables
- 当前状态：Release cosine 0.94，Full cosine 0.19（持续改进中）

## 关键文件说明

| 文件 | 用途 |
|------|------|
| `src/vaver/test/sysex_params.py` | Core: DX7Synth, _Env, run_sysex_param_test |
| `src/vaver/test/envelope_data.py` | Hardware-calibrated lookup tables |
| `docs/findings.md` | All discoveries & calibration data |
| `results/envelope_calibration.csv` | Latest R1-R4/L1-L4 measurements |
| `results/read_calibration.m` | MATLAB reader/plotter |
| `scripts/calibrate_full2.py` | Latest full calibration script |

## 使用方式

### 硬件测试
```bash
# 录制硬件音频
uv run vaver record output.wav -d 2.0 -n C4 -m "FM-1 Midi 4" -dev 1

# 全参数自动化测试
uv run vaver test sysex-params --from-param 0 --to-param 155
```

### 软件渲染
```python
from src.vaver.test.sysex_params import DX7Synth, load_yaml_voice
synth = DX7Synth(load_yaml_voice('128 SINE.yaml'))
audio = synth.render(60, 100, output_gain=0.08, note_off_time=1.5, duration=2.0)
```

### MATLAB 分析
```matlab
read_calibration
```

## 待办

- [ ] 更新 simulator envelope model（Rate 新表 + R4 hold+decay）
- [ ] 完成全 156 参数自动化 sweep
- [ ] 验证 OP 非 EG 参数（Output Level, PM Coarse/Fine）
- [ ] 优化 L2/L3/L4 测量（减少噪声）
- [ ] 生成 `src/vaver/midi/fm1_params.py` 常量文件
