# Vaver — FM-1 Synthesizer Calibration & Automated Testing

## 项目概述

Vaver 是一个用于校准和测试 **M-VAVE FM-1** 硬件 FM 合成器的 Python 工具包。FM-1 是一款预算 DX7 风格合成器，通过 MIDI SysEx 可编程。

**最终目标**：精准测定 FM-1 合成器的包络特性（Level → amplitude, Rate → time）并在模拟器中实现。

项目阶段：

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
│   ├── calibrate_eg.py        * Unified calibration script (latest)
│   ├── render_compare.py      # Hardware vs simulator render
│   ├── measure_envelope.py    # Original envelope measurement
│   ├── analyze_envelope.py    # Envelope shape analyzer (linear/exp/stretched exp)
│   ├── capture_shape_experiments.py  # Targeted HW envelope experiments
│   ├── render_shape_experiments.py   # SIM equivalent + comparison
│   └── compare_envelopes.py   # Onset-aligned HW vs SIM envelope comparison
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

### 2. Envelope 校准（2026-07-05 重新校准）

**校准脚本**：`scripts/calibrate_eg.py`（新增 Phase 0-4）

#### 测量方法（改进版）

用 RMS 包络（0.5ms 窗口）+ onset 检测替代旧版 128-sample 平滑：

| Phase | 方法 | 关键 |
|-------|------|------|
| `levels` | L1=L2=L3=X, R2=R3=R4=0 → 稳态 hold | 统一 LEVEL_TABLE，L1-L4 共用 |
| `r1Full` | R1 0-99 step 1, R2=0, L2=99 → 100 点 sweep | RMS 提取 10-90% rise time |
| `r2Grid` | R1=99,L1=99, R2×L2 网格 (10 R2 × 4 L2) | 验证指数衰减+目标独立性 |
| `r2L0` | R2×L2=0, 三种 R3 配置 | 验证 L=0 非特殊行为 |
| `r4Full` | R4 0-99, R2=0 维持 sustain, note_off | T10 测量 |
| `shape128` | 128 SINE OP6 参数完整录制 | ground truth 对照 |

#### Level 映射（dB-linear 拟合）

L1-L4 共用一个 0→99 映射。拟合公式：

```
amp = amp_ref * 10^((L - 99) * slope)
  ≈ LEVEL_TABLE[L] * (outlevel / 127)
```

实测值（OL=99，稳态 RMS）：
| L | amp |
|---|-----|
| 0 | ~0.000010 |
| 50 | ~0.000801 |
| 99 | ~0.054274 |

拟合系数：`amp_ref ≈ 0.0544`, `slope ≈ 0.0378` (≈0.76 dB/step)

#### Rate 映射（**2026-07-05 修正版** — 旧表误差 100x）

**R1 Attack**（10-90% rise time, RMS 包络）：

| R1 | rise ms |
|-----|---------|
| 0-32 | 未测（需更长录音） |
| 33 | 278 |
| 50 | 145 |
| 70 | 12 |
| 85 | 1.6 |
| 86-99 | 0.6（RMS 窗限） |

**R2/R3 Decay**（半衰期 ms，独立于 target level）：

| R2 | half-life |
|-----|-----------|
| 0-40 | ~40ms（平台区） |
| 50 | 30ms |
| 60 | 18ms |
| 70 | 10ms |
| 80 | 3ms |
| 90 | 1.2ms |
| 99 | 0.5ms |

**关键发现**：
- **R2=10 半衰期 40ms（旧表说 4261ms，差 100x）**
- 衰减是纯指数 → 半衰期与 L2 target 无关（L2=25/50/75 结果一致）
- **L=0 不是特殊行为**（与 L>0 相同的半衰期）
- Attack 时间依赖 target level（R1×L1 交互确认）
- R1=0-32 未测（6s 录音不够长，探测窗限制）

**128 SINE 实测**：t=5ms 到 peak，t=50ms 衰减到半，**t=100ms 已衰到底噪**。旧模型以为 sustain 在 80%，实机 sustain 在 ~8%（噪声地板）。

#### 数据文件
- `results/eg_calibration/r1_full.csv` — R1 0-99 高精度 sweep
- `results/eg_calibration/r2_grid.csv` — R2×L2 网格
- `results/eg_calibration/shape128_hw.wav` — 最新 128 SINE HW 录制
- `results/eg_calibration/sim_C4.wav` — 修正版模拟器输出

### 3. Simulator 实现

`src/vaver/test/sysex_params.py` 包含完整 DX7 FM 合成器。

`_Env` class 模型：
- **Attack**：线性斜坡，10-90% rise time 从 R1_ATTACK_TABLE 查表，总 ramp 时间 = rise_time / 0.8
- **Decay1/Decay2**：指数衰减，半衰期 = R2_TIME_TABLE / R3_TIME_TABLE
- **Sustain**：decay2 完成后 hold 在 L3，直到 note_off
- **Release**（note_off 触发）：指数衰减，半衰期 = R4_TIME_TABLE / 3.3219
- **Level 映射**：统一 `LEVEL_TABLE`（dB-linear，所有 L1-L4 共用）

已知问题：
- Attack: 模拟器线性 ramp 可能不是 FM-1 的真实 attack shape（分析显示 stretched exponential 拟合更好，R²>0.99 vs 线性 R²<0.85）
- Release: 模拟器略快于实机（T10 SIM 68ms vs HW 91ms for R4=71）
- L=0 特殊行为：当 target level=0 时，HW 强制快速衰减（即使 Rate 很低），模拟器未实现
- Rate Scaling 未实现（128 SINE 的 RateScale=0 不影响）

#### 校准—模拟器闭环

```
scripts/calibrate_eg.py --phase all    # 测量硬件
scripts/calibrate_eg.py --phase update  # 生成 envelope_data.py
# 渲染对比: DX7Synth.render() → sim_C4.wav
# 实机录音: vaver record → hw_C4.wav
```

## 关键文件说明

| 文件 | 用途 |
|------|------|
| `src/vaver/test/sysex_params.py` | Core: DX7Synth, _Env, run_sysex_param_test |
| `src/vaver/test/envelope_data.py` | Hardware-calibrated lookup tables (R1-R4, L1-L4) |
| `docs/findings.md` | All discoveries & calibration data |
| `results/eg_calibration/*.csv` | Latest R1-R4/L1-L4 measurement data |
| `results/read_calibration.m` | MATLAB reader/plotter |
| `scripts/calibrate_eg.py` | Unified calibration script (replaces calibrate_full2.py)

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

## CLI 参考

所有命令通过 `uv run vaver <command>` 调用。

### 设备管理

```bash
uv run vaver list-devices
```
列出所有 MIDI 输入/输出端口和音频设备，并自动检测 FM-1。

### MIDI 发送

```bash
# 发送单个音符
uv run vaver send-note C4 -v 100 -d 2.0
uv run vaver send-note 60 --velocity 100 --duration 2.0 --channel 1 --midi-device "FM-1 Midi 4"

# 发送 CC（支持名称或编号）
uv run vaver send-cc 7 100
uv run vaver send-cc MODULATION 100

# 发送 Program Change
uv run vaver send-pc 127

# 发送 Algorithm
uv run vaver send-algo 19

# 发送任意 DX7 SysEx 参数（先载入 preset 再发 param）
uv run vaver send-param 11 0    # L Curve = -LN
uv run vaver send-param 116 2   # OP6 L Curve = +LN
uv run vaver send-param --no-preset 134 5   # 跳过 preset 重载
```

### 音频录制

```bash
# 基础录音
uv run vaver record output.wav -d 5.0

# 录音 + 同时发送音符
uv run vaver record output.wav -d 2.0 -n C4 -v 100

# 录音 + CC
uv run vaver record output.wav -d 2.0 -n C4 --cc "MODULATION=100" --cc "VOLUME=100"

# 指定设备
uv run vaver record output.wav -d 2.0 -n C4 -m "FM-1 Midi 4" -dev 1

# 手动停止（不指定 -d）
uv run vaver record output.wav -n C4
```

### Session（一次性录音）

```bash
# 发送音符 → 录音 → 自动停止
uv run vaver session session.wav -n C4 -d 5.0
```

### 测试套件（`vaver test`）

```bash
# 被动侦听 MIDI 消息（调试用）
uv run vaver test listen -d 30 -o results/listen.csv

# Program Change 测试
uv run vaver test pc --sample "0,1,127" --all --record-dir recordings/

# CC 粗扫（0-127）
uv run vaver test cc coarse --auto --record-dir recordings/

# CC 细扫（指定编号）
uv run vaver test cc fine 20,21,45 --points 9 --record-dir recordings/

# CC 14bit 验证
uv run vaver test cc 14bit 20,21

# SysEx 协议探测
uv run vaver test sysex --dx7-dump -m "FM-1 Midi 4"

# 全参数自动化测试（156 params + 频谱分析）
uv run vaver test sysex-params --from-param 0 --to-param 155
uv run vaver test sysex-params --yaml "128 SINE.yaml" --from-param 105 --to-param 125

# 禁用 simulator 对照
uv run vaver test sysex-params --no-sim

# CSV 结果固化
uv run vaver test promote results/cc_fine.csv --target src/vaver/midi/fm1_params.py
uv run vaver test promote results/sysex.csv --target src/vaver/midi/fm1_params.py --dry-run
```

### 全局选项

| 选项 | 说明 |
|------|------|
| `--midi-device, -m` | MIDI 输出端口名（省略则自动检测 FM-1） |
| `--midi-channel, -c` | MIDI 通道（默认 1） |
| `--audio-device, -a` | 音频设备索引（省略则自动检测 FM-1） |
| `--sample-rate, -sr` | 采样率（默认 44100） |
| `--channels, -ch` | 声道数（默认 2） |

## 待办

- [x] 确认 L/R Curve 屏幕显示：LN=Linear, EX=Exponential，所有 6 OP 已验证
- [x] 更新 simulator envelope model（sustain phase, half-life decay, unified levels）
- [x] 统一 Level 映射（不再分 L1/L2/L3/L4 四张表）
- [x] 修复 attack ramp 转换（R1 表存的是 10-90% rise time，模拟器错用为总 ramp 时间）
- [x] 修复 note_off 在 sustain 阶段被忽略的 bug（ix=4 时 release 不触发）
- [ ] 攻击形状改进（从线性改为 stretched exponential，R² 0.99+ vs 线性 0.41）
- [ ] L=0 特殊行为：当 target level=0 时 HW 强制快速衰减（低 Rate 时差 100x）
- [ ] Release 衰减速度（SIM 略快于 HW，T10 差 ~1.7x）
- [ ] 实现 Rate Scaling
- [ ] 完成全 156 参数自动化 sweep
- [ ] 验证 OP 非 EG 参数（Output Level, PM Coarse/Fine）
- [ ] 生成 `src/vaver/midi/fm1_params.py` 常量文件
