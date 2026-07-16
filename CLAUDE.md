# Vaver — FM-1 Synthesizer Calibration & Automated Testing

## 项目概述

Vaver 是一个用于校准和测试 **M-VAVE FM-1** 硬件 FM 合成器的 Python 工具包。FM-1 是一款低预算 DX7 风格合成器，通过 MIDI SysEx 可编程。

**最终目标**：完美复刻 FM-1 硬件合成器（音频输出与 FM-1 不可区分）。

**现阶段目标**：精准测定 FM-1 合成器的包络特性（Level → amplitude, Rate → time）并在模拟器中实现。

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
│   ├── calibrate_v2.py        * Latest calibration + validation
│   ├── lineout_characterize.py  # FM-1 Line Out vs USB AM comparison
│   ├── lineout_phase4_analysis.py  # Line Out analysis summary
│   ├── render_compare.py      # Hardware vs simulator render
│   ├── analyze_envelope.py    # Envelope shape analyzer
│   ├── sim_fm1_engine.py      # USB artifact model (NOT FM-1 engine behavior)
│   ├── am_experiments.py      # AM frequency sweep experiments
│   └── ...
├── tests/                     # pytest unit tests
├── docs/
│   └── findings.md            # All discoveries & calibration data
├── results/
│   ├── eg_calibration/        # Envelope calibration data
│   ├── lineout_am/            # FM-1 Line Out vs USB comparison data
│   └── read_calibration.m     # MATLAB reader/plotter
├── recordings/                # WAV files (hardware + simulator)
├── 128 SINE.yaml              # Calibration preset (Algorithm 32, OP6 only, FreqCoarse=8)
└── 001 PIANO 1.yaml           # Baseline preset (Algorithm 19)
```

## 核心发现

### 1. MIDI 协议
- **FM-1 是 write-only 设备**：SysEx 读回全部失败（voice dump, param request, device inquiry）
- **可靠写入方式**：`send_pc(127)` + `send_dx7_param(n, v)`，每个 param 间隔 300ms+
- **OP 编号反转**：FM-1 屏幕 OP(N) = DX7 param for OP(7-N)

### 2. AM 来源判别（2026-07-10 最终结论）

**FM-1 的模拟输出（Line Out）本质上是干净的——此前观测到的 AM 几乎全部来自 USB 传输层。**

通过对比 FM-1 USB 数字输出与 FM-1 模拟 Line Out（经 Realtek 声卡采集），确认：

| 指标 | FM-1 USB | FM-1 Line Out |
|------|---------|---------------|
| 8kHz AM 深度 | 5.34% | 0.62% |
| AM 频率依赖 | `f^2.33` 幂律 (R²=0.9992) | 平坦 ~0.6-1.7% |
| 包络谱 20.73Hz 峰 | magnitude 463 | 无 (magnitude 0.5) |
| 包络谱 7.81Hz 峰 | magnitude 51 | 无 (magnitude 0.8) |
| 包络谱 1.65Hz 峰 | magnitude 77 | 无 (magnitude 0.7) |
| 信号谱 ±1.65Hz 侧带 | 6-10% 载波 | 0.3% 载波（弱30×） |
| 信号谱 ±7.81Hz 侧带 | 4-5% 载波 | 无 (<0.05%) |
| 信号谱 ±20.73Hz 侧带 | 0.6-2% 载波 | 无 (<0.02%) |

**结论**：
1. `f^2.33` 幂律 AM 是 **USB 传输层 artifact**，不是 FM-1 引擎行为
2. 20.73Hz "DSP 块处理" AM 实际是 **Windows USB 音频驱动的缓冲区处理**
3. 7.81Hz "sine LUT 量化" AM 也是 **USB 传输 artifact**
4. 1.65Hz "DPLL FM" 主要是 USB，模拟路径有微弱残余（可能是 DAC 时钟抖动）
5. FM-1 的实际音频信号（DAC 输出）本质上是干净的

**对包络校准的影响**：USB AM 是测量 artifact，但不影响低频包络 shape（attack/decay/sustain/release 是几 Hz 的现象，20.73Hz AM 会被 Hilbert 包络提取滤掉）。如需干净的 AM-free 录音，应使用模拟路径。

**实验脚本**：`scripts/lineout_characterize.py`（动态设备检测，Phase 0-3 自动化）
**数据目录**：`results/lineout_am/`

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

### 4. Envelope 校准（2026-07-12 最新）

**校准脚本**：`scripts/calibrate_lineout.py`

#### 测量方法

使用 **Hilbert 包络**（带通滤波 2093Hz ±1000Hz）替代旧版 RMS 包络，消除 RMS 窗口对快速 attack 的平滑偏差和慢速 attack 的噪声底板污染。

| Phase | 方法 | 关键 |
|-------|------|------|
| `levels` | L1=L2=L3=X, R2=R3=R4=0 → 稳态 hold | 统一 LEVEL_TABLE，L1-L4 共用 |
| `r1` | R1 0-99 29点精细扫, Hilbert 包络提取 | **Hilbert 替代 RMS**，消除测量偏差 |
| `r2` | R1=99,L1=99, R2×L2 网格 (10 R2 × 3 L2) | R3=0,L3=L2 |
| `r3` | R1=99,L1=99, R2=99,L2=99, R3×L3 网格 (10 R3 × 3 L3) | R4=0,L4=L3 |
| `r4` | R4 0-99, 实测+128 SINE 验证 | T10/T50 双测量（实时检测 note-off 拐点） |

#### R1 Attack（10-90% rise time, ms）— Hilbert 包络，Rubix22

| R1 | 0 | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 99 |
|----|----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| ms | 2542 | 6099 | 2251 | 750 | 202 | 84 | 32 | 12 | 3.5 | 0.6 | 0.6 |

#### R2/R3 Decay（半衰期 ms，纯指数 toward 0 定义）— Rubix22 Hilbert 校准

半衰期 = 从 peak 衰减到 peak*50% 的时间（不依赖 target level，路径无关）：

| Rate | R2 | R3 |
|------|-----|-----|
| 50 | 82 | 83 |
| 60 | 27 | 28 |
| 70 | 10 | 11 |
| 80 | 2.9 | 3.9 |

#### 数据文件
- `results/lineout_calibration/r1.csv` — R1 29点高精度 sweep（Hilbert）
- `results/lineout_calibration/r2.csv` — R2×L2 网格
- `results/lineout_calibration/r3.csv` — R3×L3 网格
- `results/lineout_calibration/r4.csv` — R4 0-99 T10/T50
- `results/lineout_calibration/levels.csv` — 统一 Level 振幅

### 5. Simulator 实现（2026-07-13 更新）

`_Env` class 模型：
- **Attack**：**power-law y=(t/T)²**（concave-up 加速曲线，匹配 HW "向上翘" 的形状），onset 延迟 0ms
- **Decay1/Decay2**：**纯指数衰减 toward 0**（`level *= decay_factor`），到达 target level 时截断。半衰期 = R2_TIME_TABLE / R3_TIME_TABLE。HW 在对数振幅 vs 时间图上为直线，纯指数衰减正确复现此特性。
- **Sustain**：decay2 完成后 hold 在 L3，直到 note_off
- **Release**：纯指数衰减，半衰期 = R4_time / 3.3219
- **Stage 过渡**：对称阈值 0.999/1.001（创建 sharp kink，匹配 DX7 离散速率阶梯）
- **Level 映射**：统一 LEVEL_TABLE（dB-linear），绝对值路径绑定（声卡增益不确定）
- **频率**：FreqCoarse 直接整数倍率，FreqFine 线性 `(100+fine)/100`

**关键认知**：声卡录音的绝对电平值无法代表 FM-1 实际输出的绝对电平（声卡增益不确定）。Level 表值是路径绑定的，但 random_test 的 hw_peak/sim_peak 归一化消除了这个问题。measure_half_life 不应依赖 target_amplitude（路径污染）。

### 6. 随机测试与验证（2026-07-16）

**测试脚本**：`scripts/random_test.py`

**Preset**：`128 SINE.yaml` — Algorithm 32（全 OP 相加），OP1 固定 instant attack (R1=99, FreqCoarse=31, OutLevel=60) 作为 onset 参考载波；OP2-OP5 静音 (OutLevel=0)；OP6 为被测 OP (FreqCoarse=8, EG 参数随机)。

**Onset 检测（OP1 参考载波）**：
- 从 HW 录音中 bandpass 提取 OP1 频段 (~8109 Hz, ±1000Hz)
- OP1 永远是 instant attack 阶跃信号，不受 OP6 参数变化影响
- 只用 `find_hw_onset_idx()` 阈值检测，不做 grid-search refinement
- OP1 频段与 OP6 (2093 Hz) 远隔，4 阶 Butterworth 自然分离
- 一致性：10 测试 onset shift 标准差 < ±2ms

**评分方法（shape-invariant + gain-tuning）**：
- **主评分（gain-tuning）**：output_gain 作为自由参数，通过 least squares 找到最优增益，检测绝对振幅误差
- **参考评分（shape-invariant）**：peak-normalized, time-from-peak, 完全不受 onset timing 影响
- **Hilbert 包络**：载波附近带通滤波后取解析信号幅度
- **dB-space RMS**：每个阶段单独重采样后，在 dB 空间计算 RMS 误差

**结果（9/10 通过，threshold 2dB, seed=42）**：
- 9/10 测试 decay+release 误差 < 2dB
- T7 FAIL（decay_err=2.62dB, R1=36,R2=42,R3=74,R4=42,L2=50,L3=25,L4=66）：R1_ATTACK_TABLE 中 R1=36 理论值 (608ms) 与 HW 实测 (896ms) 偏差 47%
- 平均 decay 误差 0.73dB，平均 release 误差 0.53dB

**校准—模拟器闭环（Line Out 路径）**：
```
uv run python scripts/calibrate_lineout.py --phase all    # 测量硬件
uv run python scripts/calibrate_lineout.py --phase update  # 生成 envelope_data.py
uv run python scripts/random_test.py --num-tests 10 --seed 42  # 验证
```

## 关键文件说明

| 文件 | 用途 |
|------|------|
| `src/vaver/test/sysex_params.py` | Core: DX7Synth, _Env, run_sysex_param_test |
| `src/vaver/test/envelope_data.py` | Hardware-calibrated lookup tables (R1-R4, L1-L4) |
| `docs/findings.md` | All discoveries & calibration data |
| `results/eg_calibration/*.csv` | Latest R1-R4/L1-L4 measurement data |
| `results/lineout_am/` | FM-1 Line Out vs USB AM comparison data |
| `scripts/calibrate_v2.py` | Unified calibration script |
| `scripts/lineout_characterize.py` | FM-1 Line Out AM characterization |
| `scripts/sim_fm1_engine.py` | USB artifact model (NOT FM-1 engine behavior) |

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

### FM-1 Line Out AM 对比实验
```bash
# 自动检测设备，运行全部 Phase
uv run python scripts/lineout_characterize.py --phase all

# 单独运行某个 Phase
uv run python scripts/lineout_characterize.py --phase 0  # 连接验证
uv run python scripts/lineout_characterize.py --phase 1  # 底噪测量
uv run python scripts/lineout_characterize.py --phase 2  # 8kHz 核心对比
uv run python scripts/lineout_characterize.py --phase 3  # 频率扫描
```

## CLI 参考

所有命令通过 `uv run vaver <command>` 调用。

### 设备管理

```bash
uv run vaver list-devices
```

### MIDI 发送

```bash
uv run vaver send-note C4 -v 100 -d 2.0
uv run vaver send-cc 7 100
uv run vaver send-pc 127
uv run vaver send-algo 19
uv run vaver send-param 11 0    # L Curve = -LN
```

### 音频录制

```bash
uv run vaver record output.wav -d 2.0 -n C4
uv run vaver session session.wav -n C4 -d 5.0
```

### 测试套件

```bash
uv run vaver test listen -d 30 -o results/listen.csv
uv run vaver test pc --sample "0,1,127" --all --record-dir recordings/
uv run vaver test cc coarse --auto --record-dir recordings/
uv run vaver test sysex-params --from-param 0 --to-param 155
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
- [x] AM 来源判别：Line Out 实验确认 AM 是 USB artifact，非 FM-1 引擎行为
- [x] 攻击形状改进：power-law y=(t/T)²（concave-up 加速曲线，匹配 HW）
- [x] Hilbert 包络 R1 校准（29点，替代 RMS 方法）
- [x] 去噪（bandpass + Hilbert 载波分离）
- [x] 最优 onset 对齐 → 已升级为 OP1 参考载波法
- [x] R2/R3 快速衰减修正（≥60 缩放 0.2-0.3×）
- [x] find_lineout_device（排除麦克风误选）
- [x] filtfilt vs sosfilt 验证（sosfilt 完全够用，cc_lag=0ms）
- [x] power-law vs 指数衰减验证（指数在所有速率上胜出）
- [x] onset 检测校准：OP1 参考载波 + 粗检测，一致性 ±2ms
- [x] 衰减公式改为纯指数 toward 0 + 截断（修复对数振幅曲线弯曲）
- [x] measure_half_life 不依赖 target（消除路径污染，半衰期路径无关）
- [x] Rubix22 全表重校准（Level/R1/R2/R3/R4，Hilbert 包络）
- [x] onset 固定偏移对齐（-0.05s，跳过 HW 预录期）
- [x] 驱动缓冲区残留修复（record() 增加 flush）
- [ ] L=0 特殊行为：当 target level=0 时 HW 强制快速衰减
- [ ] SIM attack overshoot settling（HW 在 attack 后 ~20ms 内快速回落 10-20%）
- [ ] 实现 Rate Scaling
- [ ] 完成全 156 参数自动化 sweep
- [ ] 验证 OP 非 EG 参数（Output Level, PM Coarse/Fine）
- [ ] 低电平测试（L<50）RMS 归一化评分改进
- [ ] 生成 `src/vaver/midi/fm1_params.py` 常量文件
- [ ] R1_ATTACK_TABLE 中 R1=36 校准（理论 608ms vs HW 实测 896ms，偏差 47%）
- [ ] 迁移到 Mac：蓝牙 MIDI + Rubix Line In，避开 USB 噪声
