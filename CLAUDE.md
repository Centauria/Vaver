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
│   ├── calibrate_v2.py        * Latest calibration + validation (12 HW/SIM sample configs)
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
├── 128 SINE.yaml              # Calibration preset (Algorithm 32, OP6 only, FreqCoarse=8)
├── 001 PIANO 1.yaml           # Baseline preset (Algorithm 19)
└── tune_v35.py                # Legacy tuning script
```

## 核心发现

### 1. MIDI 协议
- **FM-1 是 write-only 设备**：SysEx 读回全部失败（voice dump, param request, device inquiry）
- **可靠写入方式**：`send_pc(127)` + `send_dx7_param(n, v)`，每个 param 间隔 300ms+
- **OP 编号反转**：FM-1 屏幕 OP(N) = DX7 param for OP(7-N)

### 2. 内部采样率（⚠ 2026-07-09 修正：原"53333Hz 已确认"结论已被推翻）

**FM-1 是 44100 Hz 原生 USB 音频设备**（WASAPI/KS 接口仅接受 44100，所有高采样率为 OS 重采样）。原"内部以 53333.33 Hz 运行 Dexed 引擎再 SRC 到 44100 Hz"的结论已通过 2026-07-09 的离线判别实验推翻：

- **推翻证据**：对 298 频点 AM-vs-f 数据拟合 5 种模型，纯幂律 `A·f^c`（c=2.347）R²=0.9992 **远超** SRC 模型（R²=0.986）；SRC 模型 fs 自由拟合时 fs→70000(∞)，`(1-cos(πf/fs))/2` 函数形式被数据明确拒绝
- **33.33Hz 再解释**：原"边带间隔 = 44100/1323 → 1600/1323 → 53333Hz"假设内部率为 44100 的干净有理倍数。但 33.33Hz = 30ms USB 缓冲区同样说得通，且 33.33Hz 分量在信号谱中极弱（侧带/载波 ≈ 0.7%，仅为总 AM 5.3% 的 ~26%）
- **AM 根因**：AM 主因是 FM-1 内部 ~20.75/22.40 Hz 的 DSP 块处理（48/45ms buffer），表现为 f^2.35 幂律宽带振幅噪声，不是 SRC 降采样
- 详见 `docs/findings.md` 和 `scripts/analyze_am_root_cause.py`

**原"已确认"数据（保留作历史对照，但结论已推翻）**：
- AM 深度拟合：50 频点，fs = 53355 ± 177 Hz，R²=0.995 → 现已证明是错误模型拟合出的虚假参数
- 边带间隔：33.3142 ± 0.0106 Hz → 现可等价解释为 30ms USB 缓冲区
- `(1 - cos(πf/53333)) / 2` 理论公式 → 被数据拒绝

**最佳输出配置**：44100 Hz（唯一原生率）。

**AM 参数模型**（6 参数，第一性原理）：`scripts/sim_fm1_engine.py` — 
`gain(t,f_c) = 1 + (f_c/8000)^2.347 × [0.071·cos(20.73t)(1+0.5·cos(1.65t)) + 0.01·cos(f_c/1024·t)]`。
三个物理层：(1) DSP块处理@20.73Hz, (2) USB DPLL@1.65Hz, (3) 1024-sinLUT@f_c/1024。500Hz-15kHz验证全部<1%偏差，包络峰位与硬件完全一致。

### 3. 频率参数模型（2026-07-06 实验验证）

**FM-1 和 DX7 的频率参数解释完全不同。**

#### FreqCoarse（0-31）：直接整数倍率
- 0 → 0.5×, 1 → 1.0×, 2 → 2.0×, **n → n×**
- 与 DX7 coarsemul 表的关键区别：DX7 在 index 16 处是 15.0×（跳过 16×），FM-1 是真正的 16×

#### FreqFine（0-99）：**线性**频率偏移
```
ratio = (100 + FreqFine) / 100
```
- 0 = 原音调（×1.0），25 = ×1.25，50 = ×1.50，75 = ×1.75，99 = ×1.99
- 99 时 +99% 频率 ≈ 0.993 八度（**不是**恰好八度，差 8.7 音分）
- 与 DX7 的本质区别：DX7 的 FreqFine=50=中心（±50音分指数变化），FM-1 是纯线性加法

**代码**：`src/vaver/test/sysex_params.py:_osc_freq_hz()` — `fine_ratio = (100.0 + fine) / 100.0`
**实验脚本**：`scripts/exp_freqfine.py`
**数据文件**：`results/eg_calibration/fine_exp_*.wav`

### 4. Envelope 校准（2026-07-06 重新校准 V2）

**校准脚本**：`scripts/calibrate_v2.py`（完全重写，替代旧的 `calibrate_eg.py`）

#### 测量方法（改进版）

用 RMS 包络（0.5ms 窗口）+ 自适应录音时长 + 绝对阈值 onset 检测：

| Phase | 方法 | 关键 |
|-------|------|------|
| `levels` | L1=L2=L3=X, R2=R3=R4=0 → 稳态 hold | 统一 LEVEL_TABLE，L1-L4 共用 |
| `r1` | R1 0-99 关键点, 自适应录音 8-90s | 首次完整测量 R1=0（25.4s） |
| `r2` | R1=99,L1=99, R2×L2 网格 (10 R2 × 3 L2) | **R3=0,L3=L2** 消除 transition artifact |
| `r3` | R1=99,L1=99, R2=99,L2=99, R3×L3 网格 (10 R3 × 3 L3) | **R4=0,L4=L3**，排除 L3=99 |
| `r4` | R4 0-99, 实测+128 SINE 验证 | T10/T50 双测量 |
| `validate` | 128 SINE HW vs SIM 对比 | 使用实际 `128 SINE.yaml`（FreqCoarse=8） |

#### Level 映射（dB-linear 拟合）

L1-L4 共用一个 0→99 映射。L=0 真实振幅 ≈ 0.00001（噪声地板），无虚假 floor cap。

实测值（OL=99，稳态 RMS）：
| L | amp |
|---|-----|
| 0 | 0.000010 |
| 50 | 0.000868 |
| 99 | 0.053862 |

拟合：`amp = 0.0566 * 10^((L-99) * 0.0376)` (≈0.75 dB/step)

#### Rate 映射（2026-07-06 V2 实测）

**R1 Attack**（10-90% rise time, ms）— 首次完整 0-99：
| R1 | rise | R1 | rise |
|-----|------|-----|------|
| 0 | 25370 | 30 | 905 |
| 10 | 8734 | 40 | 318 |
| 20 | 3209 | 50 | 100 |
| 25 | 1581 | 70 | 12 |
| | | 99 | 0.6（窗限） |

**R2 Decay1**（半衰期 ms, L2=25/50/75 中位数）：
| R2 | hl | R2 | hl |
|-----|-----|-----|-----|
| 10 | 5377 | 50 | 66 |
| 20 | 2230 | 70 | 10 |
| 30 | 693 | 90 | 1.2 |
| 40 | 235 | 99 | 0.7 |

- **R3=0,L3=L2 配置**：消除旧配置中 instant jump to 0 导致的 transition artifact

**R3 Decay2**（半衰期 ms，独立实测）：
| R3 | hl | R3 | hl |
|-----|-----|-----|-----|
| 10 | 5538 | 50 | 64 |
| 20 | 2264 | 70 | 11 |
| 30 | 678 | 90 | 1.5 |
| 40 | 235 | 99 | 1.0 |

- **旧推测 "R3 ≈ 0.4×R2" 完全错误**：R3 在低 Rate 时比 R2 稍慢，高速率时相似
- 衰减是纯指数 → 半衰期与 target level 无关
- **L3=99 排除**：target=peak 使半衰期无法测量
- R1=0-32 首次成功测量（自适应 90s 录音）

**R4 Release**（T10, ms）— R4=71 由 128 SINE HW 验证（T10=29ms）：
| R4 | T10 | R4 | T10 |
|-----|-----|-----|-----|
| 0 | 50445 | 45 | 462 |
| 10 | 19809 | 50 | 212 |
| 20 | 7661 | 60 | 81 |
| 30 | 2396 | 71 | 29 |
| 40 | 826 | 99 | 5 |

#### 数据文件
- `results/eg_calibration/r1.csv` — R1 0-99 高精度 sweep
- `results/eg_calibration/r2.csv` — R2×L2 网格（30 条，R3=0,L3=L2 配置）
- `results/eg_calibration/r3.csv` — R3×L3 网格（30 条，首次独立测量，R4=0,L4=L3）
- `results/eg_calibration/r4.csv` — R4 0-99 T10/T50
- `results/eg_calibration/levels.csv` — 统一 Level 振幅
- `results/eg_calibration/outlevel.csv` — OutLevel 振幅
- `results/eg_calibration/validate_128sine_hw.wav` — 128 SINE HW 实录
- `results/eg_calibration/validate_128sine_sim.wav` — SIM 渲染对照
- `results/compare_samples/*_hw.wav` + `*_sim.wav` — 12 组 EG 变体对照样本（单声道，便于人工对比）

### 4. Simulator 实现

`src/vaver/test/sysex_params.py` 包含完整 DX7 FM 合成器。

`_Env` class 模型：
- **Attack**：delayed-exponential（R1=99 用 fast tau=0.4ms, delay=3.3ms），**不包含** HW attack overshoot lookup table
- **Decay1/Decay2**：指数衰减，半衰期 = R2_TIME_TABLE / R3_TIME_TABLE
- **Sustain**：decay2 完成后 hold 在 L3，直到 note_off
- **Release**（note_off 触发）：指数衰减，半衰期 = T10 / 3.3219（R4_TIME_TABLE 存 T10）
- **Level 映射**：统一 `LEVEL_TABLE`（dB-linear，所有 L1-L4 共用）
- **频率**：FreqCoarse 直接整数倍率，FreqFine 线性 `(100+fine)/100`

已知问题：
- Attack overshoot settling：HW 在 R1=99 attack 后有 ~20ms 快速回落（peak→~80%），SIM 用 delayed-exponential 无此行为
- R2 在低速（≤30）时半衰期随 L2 变化 ±30%，可能受 measurement artifact 影响
- Attack shape 模型：delayed-exponential（R²<0.85），HW 数据显示 stretched exponential 更合适（R²>0.99）
- L=0 特殊行为：target level=0 时 FM-1 强制快速衰减（即使 Rate 很低），SIM 未实现
- R4≥60 高速释放时 T10 测量受 5ms search-start skip 影响，可能偏低
- **SIM 频率漂移**：部分配置的 SIM 输出在约 3.9s 处出现 +20Hz 的频率跳变，怀疑与 Pitch EG 或 LFO 的数值累积误差有关
- **R1=0 instant jump 未实现**：SIM 在 R1=0 时无输出（peak=0.0000），而 HW 正常

#### 校准—模拟器闭环

```
uv run python scripts/calibrate_v2.py --phase all    # 测量硬件
uv run python scripts/calibrate_v2.py --phase update  # 生成 envelope_data.py
uv run python scripts/calibrate_v2.py --phase validate  # 128 SINE HW vs SIM 对比
```

## 关键文件说明

| 文件 | 用途 |
|------|------|
| `src/vaver/test/sysex_params.py` | Core: DX7Synth, _Env, run_sysex_param_test |
| `src/vaver/test/envelope_data.py` | Hardware-calibrated lookup tables (R1-R4, L1-L4) |
| `docs/findings.md` | All discoveries & calibration data |
| `results/eg_calibration/*.csv` | Latest R1-R4/L1-L4 measurement data |
| `results/read_calibration.m` | MATLAB reader/plotter |
| `scripts/calibrate_v2.py` | Unified calibration script (replaces calibrate_eg.py), also exports HW/SIM comparison samples |
| `scripts/exp_freqfine.py` | FreqFine linear ratio verification experiment |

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

### 导出人工审核样本
```bash
# 生成 12 组 128 SINE 变体的 HW/SIM 配对样本
uv run python scripts/calibrate_v2.py --phase validate

# 选择特定配置（dry-run 模式，仅列出配置）
uv run python scripts/calibrate_v2.py --phase validate --dry-run
```

导出说明：
- 基于 `128 SINE.yaml`，仅修改 OP6 的 EG 参数
- HW 录音保持双声道原始采集，保存时混合为单声道（方便人类对比）
- SIM 输出为单声道 int16
- 文件名包含完整 EG 参数，如 `R1=40_L1=99_R2=30_L2=50_R3=0_L3=50_R4=0_L4=50_hw.wav`
- 保存路径：`results/compare_samples/`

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
- [x] R1 0-32 完整测量（自适应录音时长，90s 保证完整 attack）
- [x] R3 独立测量（不再推测为 R2 的 0.4×）
- [x] R4 Release 修正（128 SINE 验证：R4=71 T10=29ms）
- [x] FreqCoarse/FreqFine 模型修正（直接倍率 + 线性 FreqFine）
- [ ] 攻击形状改进（从 delayed-exponential 改为 stretched exponential，R² 0.99+ vs 线性 0.41）
- [ ] L=0 特殊行为：当 target level=0 时 HW 强制快速衰减（低 Rate 时差 100x）
- [ ] SIM attack overshoot settling（HW 在 attack 后 ~20ms 内快速回落 10-20%）
- [ ] 实现 Rate Scaling
- [ ] 完成全 156 参数自动化 sweep
- [ ] 验证 OP 非 EG 参数（Output Level, PM Coarse/Fine）
- [ ] 生成 `src/vaver/midi/fm1_params.py` 常量文件
