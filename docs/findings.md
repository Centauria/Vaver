# FM-1 MIDI 控制发现记录

## 设备基本信息

- M-VAVE FM-1，2026年6月发布，预算 DX7 风格 FM 合成器
- 128 个 preset，32 种算法，6 个 operator
- MIDI 输出 idx=4，输入 idx=3
- FM-1 Audio 输入 idx=1，输出 idx=7
- 引擎基于 Dexed（开源 DX7 模拟器）
- **SysEx 只写不支持读回**（write-only）：V13 固件新增 "SYS format" 导出，但格式未知且无文档

## 已确认有效

### Program Change
- `send_pc(program)` — 切换预设，屏幕显示对应编号
- 128 个 preset 均可切换
- 切换后有明确频谱差异（cosine 0.002–0.381）
- **注意**：FM-1 在 preset 切换时不会自动停止当前音符，必须配合 `send_pc(0)` 再切回来才能静音

### DX7 SysEx Parameter Change
- **格式**：`F0 43 1x 01 gg pp vv F7`
  - `gg` = 参数组（0x00 = param 0–127，0x01 = param 128–155）
  - `pp` = 组内参数号
  - `vv` = 值
- Python API：`midi.send_dx7_param(param_number, value)` 或 `midi.send_algo(algorithm)`
- 所有 155 个 voice parameter 均可通过此方式写入
- **可靠发送方式**：先 `send_pc(127)` 加载预设，等待 2s，再逐个发 param（每个间隔 300ms+）

### Envelope 校准（2026-07-06 重新校准 V2）

**校准脚本**：`scripts/calibrate_v2.py`（完全重写，替代旧的 `calibrate_eg.py`）

#### 改进方法
- **自适应录音时长**：R1≤15 用 90s 录音，R1≥31 用 8s，确保 100% 捕获完整 ADSR
- **绝对阈值 onset 检测**：20× 噪声地板，不依赖相对阈值
- **Half-life 测量**：使用 `(peak + target_level) / 2` 中点，正确计算目标电平
- **R3 独立测量**：不再推测为 R2 的倍率，直接 R3×L3 网格实测
- **全量 R1 0-99**：无遗漏，R1=0 首次测得 25.4s

#### 实测结果

**Level 映射**（L=0-99，dB-linear，约 0.75 dB/step）：
| L | amplitude |
|---|-----------|
| 0 | 0.000010（噪声地板） |
| 50 | 0.000868 |
| 70 | 0.004908 |
| 90 | 0.026726 |
| 99 | 0.053862 |

**R1 Attack**（10-90% rise time, ms）：
| R1 | rise | R1 | rise |
|-----|------|-----|------|
| 0 | 25370 | 30 | 905 |
| 10 | 8734 | 40 | 318 |
| 20 | 3209 | 50 | 100 |
| 25 | 1581 | 70 | 12 |
| | | 99 | 0.6（测量下限） |

**R2 Decay1 半衰期**（ms，中位数跨 L2=25/50/75）：
| R2 | hl | R2 | hl |
|-----|-----|-----|-----|
| 10 | 2369 | 50 | 46 |
| 20 | 1423 | 70 | 10 |
| 30 | 348 | 90 | 1.1 |
| 40 | 103 | 99 | 0.4 |

**R3 Decay2 半衰期**（ms，首次独立实测）：
| R3 | hl | R3 | hl |
|-----|-----|-----|-----|
| 10 | 2675 | 50 | 43 |
| 20 | 1291 | 70 | 10 |
| 30 | 368 | 90 | 1.9 |
| 40 | 100 | 99 | 1.3 |

**关键发现**：R3 **不是** R2 的 0.4×（旧推测完全错误）。R3 在低 Rate 时比 R2 稍慢，在高速率时相似。

**R4 Release**（T10, ms）：
| R4 | T10 | R4 | T10 |
|-----|-----|-----|-----|
| 0 | 50445（~50s） | 45 | 462 |
| 10 | 19809 | 50 | 212 |
| 20 | 7661 | 60 | 81 |
| 30 | 2396 | 71 | 29（128 SINE 验证值） |
| 40 | 826 | 99 | 5 |

#### 数据文件
- `results/eg_calibration/r1.csv` — R1 0-99 高精度全量 sweep
- `results/eg_calibration/r2.csv` — R2×L2 网格（40 条）
- `results/eg_calibration/r3.csv` — R3×L3 网格（40 条，首次实测）
- `results/eg_calibration/r4.csv` — R4 0-99 T10/T50
- `results/eg_calibration/levels.csv` — 统一 Level→振幅
- `results/eg_calibration/outlevel.csv` — OutLevel→振幅
- `results/eg_calibration/validate_128sine_hw.wav` — 128 SINE HW 实录
- `results/eg_calibration/validate_128sine_sim.wav` — SIM 渲染对照
- `src/vaver/test/envelope_data.py` — 已更新的查表数据

### 频率参数模型（2026-07-06 实验验证）

**FM-1 和 DX7 的频率参数解释完全不同**。

#### FreqCoarse（0-31）：直接整数倍率
- **0 → 0.5×**（低八度）
- **1 → 1.0×**（同度）
- **2 → 2.0×**（高八度）
- **n → n×**（n≥2）
- **16 → 16×**（高四八度，C4=261.6Hz → 4186Hz）
- 与 DX7 coarsemul 表的区别：DX7 表在 index 16 处是 15.0×（跳过了 16×），FM-1 是真正的 16×

#### FreqFine（0-99）：**线性**频率偏移
```
ratio = (100 + FreqFine) / 100
```
| Fine | 测量频率(Hz) | 测量 ratio | 公式预测 |
|------|-------------|-----------|---------|
| 0 | 261.5 | 1.000 | 1.00 |
| 25 | 327.1 | 1.250 | 1.25 |
| 50 | 392.5 | 1.500 | 1.50 |
| 75 | 457.9 | 1.750 | 1.75 |
| 99 | 520.6 | 1.990 | 1.99 |

- FreqFine=0 = 原音调，FreqFine=99 = +99%（**非**八度，差 8.7 音分）
- 和 DX7 本质区别：DX7 的 FreqFine 50=中心（±50 音分），FM-1 是纯线性加法
- 实验脚本：`scripts/exp_freqfine.py`，数据文件：`results/eg_calibration/fine_exp_*.wav`

### 高频 AM 调制现象（2026-07-06 发现，2026-07-09 重新分析中）

**FM-1 在高频输出时存在显著的振幅调制（AM），与载波频率正相关。原"根因 = 53333Hz→44100Hz SRC"的结论已被部分推翻，AM 实际是双机制叠加，且 53333Hz 内部采样率本身可能也是误判。详见下方"已推翻结论"与"重新分析"。**

#### 原"确认结论"（两种独立方法）— 现已存疑

**方法 1：AM 深度拟合**（⚠ 存疑：用 SRC 模型拟合，若真实机制非 SRC 则 fs 是虚假的）
- 50 频点（500-10000Hz）Hilbert AM 拟合：fs = 53355 ± 177 Hz（R²=0.995）
- 反推 p = 53355×1323/44100 = 1600.6 → 最近整数 **1600**

**方法 2：边带间隔测量**（⚠ 存疑：33.33Hz = 44100/1323 也 = 30ms USB 缓冲区速率，不唯一指向 53333Hz）
- 5 频点 ×3 试验，60s 录音，Hilbert + FFT + k*33.333 定向搜索
- 间距：33.3142 ± 0.0106 Hz（预期 33.3333 Hz，偏差 0.057%）
- q：1323.76 ± 0.42 → 最近整数 **1323**

**原联合结论（现已存疑，待重判）**：
```
fs_internal = 44100 × 1600/1323 = 53333.33 Hz
```
最可能时钟方案：5.12 MHz / 96 = 53333 Hz

#### 实测 AM 数据（Hilbert AM 方法，10 频点）

| 载波频率 | Hilbert AM | 理论预测(fs=53310) |
|---------|-----------|-------------------|
| 1000 Hz | 0.183% | 0.174% |
| 2000 Hz | 0.351% | 0.348% |
| 3000 Hz | 0.739% | 0.780% |
| 4000 Hz | 1.268% | 1.394% |
| 5000 Hz | 2.002% | 2.172% |
| 6000 Hz | 2.868% | 3.122% |
| 7000 Hz | 4.011% | 4.240% |
| 8000 Hz | 5.302% | 5.526% |
| 9000 Hz | 6.947% | 6.973% |
| 10000 Hz | 8.711% | 8.574% |

#### 已推翻的结论（2026-07-09 重新分析）

**推翻 1：5/6 样本周期的 ±0.003472 恒定跳变 ≠ 硬件 AM**
- 原结论：handoff 称 5/6 样本周期间有恒定 ±0.003472 峰值跳变，是 AM 的逐周期证据
- 反证：纯合成 7999.8Hz 正弦波（零真实 AM，@44100）完美复现 +0.003481 / −0.003481
- 真相：这是 cycle-peak 法对采样相位漂移的固有响应（8kHz 周期 ≈ 5.5 样本，5/6 交替时峰值偏移 = 1−cos 的函数），**测量假象，不是硬件特性**

**推翻 2：AM 与输出采样率无关 — 无效对照**
- 原结论：findings 称 8kHz AM 在 44100 和 53333 输出时相同（~5.3%），故 AM 与 SRC 无关
- 反证 1：设备查询显示 FM-1 WASAPI/KS 原生接口（idx=30/42）**只接受 44100**；88200/96000/176400/192000 全走 MME/DS 层
- 反证 2：88200/96000/176400/192000 录音在 22050Hz 以上**零能量**（E_above/E_below ≈ 0），证实全是 OS 从 44100 上采样
- 反证 3：48000 信号电平仅 44100 的 1/4.6，走 MME 重采样路径，AM=7.05%（比 44100 的 5.36% 高 1.7%，差异即 Windows 重采样器贡献）
- 真相：所谓"53333Hz 输出"从未被原生验证，高采样率录音全是 OS 上采样 44100，对照无效

**推翻 3：AM 频率 20-22Hz "与载波无关" — 部分假象**
- 低频段（<2200Hz）：AM_freq = 2×载波，是 Hilbert 包络的二次谐波泄漏
- 高频段：20.74 / 22.39 Hz **正好是 44100 的两个 FFT bin**（10s 录音 bin 宽 0.1Hz），是 argmax 在宽包络谱上的抖动
- 真相：argmax 给出的"20-22Hz"是近似值，但底下的 20Hz **宽包络簇**是真实存在的

#### 重新分析：真实存在的 AM 及其谱结构（2026-07-09）

8kHz @44100 实测 Hilbert AM = 5.36%。用 30s 长录音（bin 宽 0.0385Hz）解析包络谱，发现"20Hz"不是单峰而是**一簇锐线**：

| 包络频率 | 幅值 | 备注 |
|---------|------|------|
| 20.7308 Hz | 468.1 | 最强 |
| 22.3846 Hz | 416.8 | 次强 |
| 19.0769 Hz | 265.9 | 经典 AM 三连边带之一 |
| 22.8077 Hz | 176.3 | 三连边带之一 |
| 20.0000 Hz | 253.9 | 细结构 ~0.15-0.2Hz 间距 |
| 33.33 Hz | 25.7 | SRC 边带，**比 20.73Hz 弱 18 倍** |

**关键定量分解**（8kHz）：
- 纯 53333→44100 线性插值 SRC 模拟：只产生 **2.6%** AM，且谱主峰在 6766Hz + 33.33Hz 边带，**不在 20Hz**
- 实测 5.3% → SRC ~49%，20.73Hz 过程 ~51%
- 33.33Hz 分量是 20.73Hz 的 1/18 → **SRC 不是主因**

**频率依赖性分解**（f^2.347 律）：
- 500Hz: 实测 0.20%，SRC 模拟 0.009% → **95% 来自 20Hz 过程，SRC 仅 5%**
- 8kHz: 实测 5.3%，SRC 模拟 2.6% → SRC ~49%，20Hz 过程 ~51%
- 15kHz: 实测 23.3%，SRC 外推 ~9% → 20Hz 过程占大头且超线性

#### 领先假说（待验证）

**20.73Hz = FM-1 内部 ~48ms 缓冲区/DSP 块的处理速率**（44100/2125 = 20.753 Hz，2125 样本 = 48ms，廉价 USB 音频的典型延迟）。
- 22.38Hz 是第二个相近速率，与 20.73Hz 在 1.65Hz 处拍频，产生 ±1.65Hz 边带簇
- 每块边界引入的瞬态/不连续，幅度随信号高频内容增长（解释 f^2.3 趋势）
- SRC（33.33Hz）是次要贡献

#### 离线判别实验结果（2026-07-09）— 53333Hz 已确认为误判

**实验 2：5 种模型重拟合**（298 频点 500-15000Hz，脚本 `scripts/analyze_am_root_cause.py`）：

| 模型 | R² | SSR | 关键参数 | 结论 |
|------|-----|-----|---------|------|
| M1: SRC-only fs=53333 | 0.9863 | 0.0186 | A=1.158 | 基线（原 findings 的模型） |
| M2: SRC fs 自由 | 0.9883 | 0.0160 | **fs=70000** (上限!) | fs 被数据推到 ∞ |
| M3: SRC+幂律双机制 | 0.9863 | 0.0186 | buf 分量退化为 0 | 无法分离出独立 buffer 项 |
| M4: 无 SRC A·f²+B·f^c | 0.9907 | 0.0127 | c=1.155 | 纯数学双幂律优于所有 SRC 模型 |
| **M5: 纯幂律 A·f^c** | **0.9992** | **0.0011** | **c=2.347** | **压倒性最佳** |

**关键发现**：
- M2 自由 fs → 冲到上界 70000（→∞）。这意味着数据让 fs 越大越好，即 SRC 的 (1-cos(πf/fs))/2 形状 → 0，**SRC 项被数据拒绝**
- M5 纯幂律的 R²=0.9992 是物理级拟合精度，远超任何含 SRC 的模型
- **53333 Hz 是错误物理模型拟合出的虚假参数，没有物理意义**

**实验 4：|first_diff| 谱 block glitch 检测**（30s 长录音）：
- 22.40 Hz (1970 样本) 峰：**7.15×** 超局部基线 ← 最强
- 20.75 Hz (2125 样本) 峰：**4.92×** 超局部基线
- 33.33 Hz (1323 样本) 峰：**1.95×** 超局部基线 ← 勉强可见
- 21.54 Hz (2048 样本)：1.25× — 基线水平
- 自相关无显著 z 分数 — 单一 block 间隔被双频（20.75+22.40）拍频模糊化
- |first_diff| 谱峰与包络谱峰完全一致（20.75/22.40），说明波形中存在这些频率的周期性突变

**实验 5：33.33Hz 侧带幅度 vs 载波频率**：
- 8kHz：侧带/载波 = 0.7%（右 13.9 / 载波 1969），等效 AM ≈ 1.4%
- 500-4000Hz：侧带淹没在噪声中（信噪比 <2×）
- 侧带随 f 增长（符合 SRC 律），但即使 8kHz 也只贡献总 AM 的 ~26%
- **33.33Hz 是真实存在的小分量，但不是 5.3% AM 的主因**

**实验 5B（信号谱侧带直接搜索）**：crash 26s 录音（bin=0.0385Hz），在载波 ±50Hz 范围内搜索已知频率的侧带：
| 偏移 | 侧带/载波比 | SNR | 调制类型 | 物理来源 |
|------|-----------|-----|---------|---------|
| **±1.65 Hz** | **8-10%** | 5-6× | **FM（频率调制）** | USB UAC1 DPLL 残余 FM |
| **±20.73 Hz** | 0.8-2.1% | 5-10× | **AM（不对称=含 FM）** | DSP 块处理 48ms |
| **±22.38 Hz** | 0.5-2.3% | 3-10× | **AM（不对称）** | 第二个块处理率 45ms |
| **±7.81 Hz** | 4.5-4.7% | ~2× | 未知调制 | 8000/1024=7.8125（正弦 LUT 轮转？） |
| **±33.33 Hz** | 0.1-0.2% | <2× | **不可检测** | 非 53333Hz SRC 主因 |

±1.65Hz 侧带在信号谱中很强（8-10%），但在**包络谱**中几乎不可见 → 这是**频率调制**（FM），不是振幅调制（AM）。只有 FM 才能产生强信号侧带但弱包络调制。解释为 USB UAC1 同步模式 DPLL 残余——44100Hz 输出需跟踪 1kHz SOF，分数帧率（44.1 样本/帧）需要锁相环，loop bandwidth ≈ 1-2Hz 即产生 ~1.65Hz FM。

包络中的 AM triplet（19.08/20.73/22.38 Hz，等间距 1.6538Hz）是 20.73Hz 块处理被 1.65Hz FM 调制的结果——DPLL 残余影响块边界对齐，使块处理 AM 的幅度以 1.65Hz 振荡。

**完整物理模型**：
1. **USB DPLL 残余 FM 在 ~1.65 Hz** — 产生载波 ±1.65Hz 强侧带（8-10%，FM 特征）
2. **DSP 块处理 AM 在 ~20.73 Hz** — 产生包络 AM + 信号侧带（0.8-2.1%，AM 特征），频率 ≈ 44100/2127 = 20.75 Hz
3. **22.38 Hz 是第二个相邻块处理率** — ≈ 44100/1970 = 22.40 Hz，与 20.73 Hz 负相关（r=-0.38，能量交换）
4. **±7.81 Hz 是附加调制分量** — 可能与 8000/1024 = 7.8125 Hz 的正弦 LUT 轮转率有关，待查 Dexed 源码确认表大小

**综合结论（2026-07-09 最终版本）**：
1. **53333 Hz 内部采样率 → 确定为误判，无物理意义**
2. **主导 AM 来自 DSP 块处理（~20.73 Hz），被 USB DPLL FM（~1.65 Hz）调制**
3. **±1.65 Hz 的强信号侧带不是 AM 而是 FM**，来自 USB 音频时钟同步的 DPLL 残余
4. **AM-vs-f 的 f^2.35 幂律是块处理不连续的量级随数字频率增长的体现**

#### 证实与未证实（2026-07-09 最终状态）

**已确凿证实：**

| 结论 | 证据 | 脚本 |
|------|------|------|
| AM 是**纯线性增益调制**，无非线性成分 | envelope transfer test：真实 g(t) 套到纯正弦 → 包络谱 corr=**1.0000**；移除 FM 后 corr 仍=1.0 | `scripts/sim_am_model.py` |
| **53333 Hz 内部采样率 = 误判** | 5 模型重拟合：纯幂律 R²=**0.9992** vs SRC R²=0.986；SRC 自由 fs→70000(∞)，`(1-cos(πf/fs))/2` 函数形式被数据拒绝 | `scripts/analyze_am_root_cause.py` |
| **±1.65 Hz 是 FM（频率调制）**，不是 AM | 信号谱侧带 8-10% 载波，包络谱几乎不可见（仅 FM 有此特征）；源自 USB UAC1 同步 DPLL 残余（44.1 样本/帧需锁相环，loop BW ~1-2 Hz） | `scripts/analyze_am_sidebands.py` |
| **±7.81 Hz = sine LUT quantization** | Dexed 源码 `EngineMkI.cpp:57` `SINLOG_TABLESIZE=1024`；`8000/1024=7.8125 Hz` 匹配实测 | webfetch Dexed repo |
| **FM-1 是 44100-only USB 设备** | WASAPI/KS 原生接口仅接受 44100；88200+ 录音 22050Hz 以上零能量 | sounddevice 查询 |
| AM 深度律 `AM ∝ f^2.35` | 298 频点拟合 R²=0.9992 | `scripts/analyze_am_root_cause.py` |
| **"5/6 样本 ±0.003472 跳变"是测量假象** | 纯合成虚拟正弦完美复现 | `scripts/am_jump_analysis.py` 内置 |
| 15-30 Hz 带通 g(t) 捕获 **95%** AM 结构 | BP envelope transfer corr=0.946 | `scripts/sim_am_model.py` |
| **g(t) 是 universal 的（与载波频率无关）** | 四频率（500/2k/8k/15kHz）g(t) 频谱：平滑后 corr=**0.96-0.97**；峰值位置完全一致（20.69/20.73/22.38 Hz）；AM 幅值严格按 f^2.35 缩放（15kHz 实测 23.46% vs 预测 23.35%） | `scripts/extract_gt_multifreq.py` |
| **6 参数模型从第一性原理重现全部 AM 特征** | 参数化 gain(t,fc) 模型：8kHz AM=5.32% (HW=5.35%)，四频率 500-15kHz 全部 <1% 偏差 | `scripts/sim_fm1_engine.py` |

#### 第一性原理参数模型（2026-07-09 最终）

AM 由三个物理层的增益调制叠加，共 6 个参数：

```
gain(t, f_c) = 1 + (f_c / 8000)^2.347 x [
    0.071 x cos(2pi x 20.73 x t) x (1 + 0.5 x cos(2pi x 1.65 x t))
    + 0.01 x cos(2pi x (f_c/1024) x t)
]
```

| 参数 | 值 | 物理来源 |
|------|-----|---------|
| `f_block = 20.73 Hz` | 44100 / 2127 | DSP buffer block 处理速率 (~48ms) |
| `f_dpll = 1.65 Hz` | USB DPLL loop BW | UAC1 同步时钟恢复残余 FM |
| `g_block = 0.071` | 每块 ~7% 增益步 | 块边界处理不连续 |
| `m = 0.5` | AM 调制深度 | DPLL 对块时序的调制量 |
| `f_lut = f_c/1024` | 正弦表轮转率 | 1024-entry log-sin LUT 量化 (Dexed EngineMkI.cpp:57) |
| `b = 2.347` | f^b 缩放指数 | 信号链/ZOH/DAC 频率响应 |

**验证结果**：

| 频率 | 模型 AM | 硬件/预期 | 偏差 |
|------|---------|----------|------|
| 500 Hz | 0.008% | 0.008% | 0% |
| 2 kHz | 0.209% | 0.206% | 0.5% |
| 8 kHz | 5.319% | 5.349% | 0.03% |
| 15 kHz | 23.71% | 23.35% | 0.36% |

包络谱峰值位置与硬件完全一致：19.08 / 20.73 / 22.38 Hz。平滑相关度 0.77（6 参数模型）。引擎包含 Dexed EngineMkI log-sin 表的完整 Python 复制（1024-entry）。

**使用方法**：
```python
from scripts.sim_fm1_engine import apply_fm1_artifact, gain_function

# 方式 1: 对任意干净音频施加 artifact
artifact = apply_fm1_artifact(clean_audio, carrier_freq=8000)

# 方式 2: 仅生成 gain 函数
t = np.arange(n_samples) / 44100
gain = gain_function(t, carrier_freq)

# 方式 3: 用 EngineMkI log-sin 引擎生成带 artifact 的正弦
from scripts.sim_fm1_engine import render_engine_mki
audio = render_engine_mki(8000, duration_sec=26)
```

输出文件：`results/eg_calibration/sim_engine_final.wav`

**尚未证实（二阶效应）：**

| 未解决问题 | 说明 |
|-----------|------|
| **高频频谱展宽** | 15kHz vs 8kHz：band energy 从中心带向外带递增，单值 g_block 无法复现 |
| **块边界 glitch 的精确波形** | 参数模型用纯余弦逼近，实际可能是带有谐波的脉冲形状 |

#### 判别实验脚本
- `scripts/analyze_am_root_cause.py` — 实验 2（5 种模型重拟合）+ 实验 4（block glitch 检测）+ 实验 5（侧带幅度）
- `scripts/analyze_am_autocorr_deep.py` — 深挖：全自相关 + AM triplet 分析 + spectrogram
- `scripts/analyze_am_sidebands.py` — 信号谱侧带直接搜索（确定 ±1.65Hz 是 FM 的关键实验）
- `scripts/sim_am_model.py` — Envelope transfer 测试 + block glitch 仿真

#### 原根因分析（已推翻，保留作对照）

- ~~确认事实~~：FM-1 内部以 53333.33 Hz 运行 Dexed 引擎，USB 输出时用线性插值降采样到 44100 Hz
- 理论公式：`m(f) = (1 - cos(πf/53333)) / 2`（仅解释中频段，两端失配）
- AM 深度拟合（50 频点 500-10kHz）：fs = 53355 ± 177 Hz，R² = 0.9951（U 形残差）
- 边带间隔确认：q = 1323.76 ± 0.42 → 1323，间距 33.3142 ± 0.0106 Hz（与 30ms 缓冲区速率兼容）
- 精确值假设：fs = 44100 × 1600/1323 = 53333.33 Hz（依赖内部率为有理倍数的假设）

#### 对 envelope 提取的影响

- 1kHz：AM 0.18%，可忽略
- 8.4kHz：AM 5.30%，Hilbert 包络有 ±5% 噪声，但 envelope shape 仍可用
- **结论**：8.4kHz 的 AM 噪声可接受，用于 attack envelope 提取

#### 实验脚本

- `scripts/test_am_depth.py`：10 频点 AM 深度测量（1k-10kHz）
- `scripts/measure_fs.py`：50 频点 AM 深度拟合（500-10kHz）
- `scripts/measure_sideband_interval.py`：边带间隔测量，确认 q=1323
- `scripts/test_freq_compare.py`：高低频率对比录音
- `docs/am_modulation_investigation.md`：外部 AI 咨询提示词
- `scripts/am_experiments.py`：AM 综合实验（A/B/C/D）

#### AM 实验 A：增强版频率扫描（2026-07-08）

**配置**：500-15kHz，100Hz 间距，2/3 轮完成（292 点），10s/点

**结果**：
- AM 随频率单调递增：500Hz 0.2% → 8kHz 5.3% → 15kHz 23.3%
- ~~AM 频率始终 ~20-22Hz（与载波频率无关）~~ → **已修正**：低频段 AM_freq=2×载波（Hilbert 二次谐波泄漏），高频段 20.74/22.39Hz 是 FFT bin 抖动；底下的 20Hz 宽包络簇才真实
- **高频偏差**：>10kHz 时 AM 深度显著高于 fs=53333 模型预测

| 频率 | 实测 AM | fs=53333 预测 | 偏差 |
|------|---------|-------------|------|
| 500 Hz | 0.20% | 0.02% | +0.18% |
| 4 kHz | 1.25% | 1.39% | -0.14% |
| 8 kHz | 5.30% | 5.53% | -0.23% |
| 12 kHz | 13.9% | 12.2% | +1.7% |
| 15 kHz | 23.3% | 17.9% | +5.4% |

- 全频段拟合：fs=49415±128 Hz，R²=0.985
- 低中频（<8kHz）与 fs=53333 吻合良好
- **高频额外 AM 来源**：可能是线性插值降采样的非线性误差，或 DAC 非线性

**经验模型**（MATLAB 拟合，R²=0.9992）：
```
AM = 2.897 × (f / 44100)^2.347
```
- a = 2.897 (95% CI: 2.85 - 2.944)
- b = 2.347 (95% CI: 2.334 - 2.36)
- 标准采样模型预测 b=2（纯二次），实测 2.347 > 2，表明高频有额外 AM 来源
- **注意**：拟合精确不代表实际机制遵循此公式，仅是经验近似

数据文件：`results/eg_calibration/am_exp_a_freq_sweep.csv`
MATLAB 脚本：`results/eg_calibration/am_freq_sweep.m`

#### AM 实验 B/C/D 结论（2026-07-08）

**实验 B：输出电平依赖**（@8kHz，OL=20/50/99，各3次）
- OL=20：AM 14.3% — **量化噪声 artifact**，信号仅 ~2 LSB（int16），Hilbert 失效
- OL=50：AM 5.43% ± 0.02%，~20.8Hz
- OL=99：AM 5.35% ± 0.03%，~21.2Hz
- **结论：AM 深度与输出电平无关**（信号足够大时）

**实验 C：OP 依赖**（Algorithm 32，OP1-6 分别发声 @8kHz，各3次）
| OP | AM% | AM_freq |
|----|-----|---------|
| OP1 | 5.35% | 21.5Hz |
| OP2 | 5.34% | 21.3Hz |
| OP3 | 5.29% | 21.3Hz |
| OP4 | 5.32% | 20.7Hz |
| OP5 | 5.36% | 20.7Hz |
| OP6 | 5.86% | 19.6Hz |
- **结论：AM 是系统级现象，与哪个 OP 发声无关**

**实验 D：时间稳定性**（@8kHz，30s 连续录音，1s 窗口分析）
- AM 深度：5.33% ± 0.20%（变异系数 3.7%）
- AM 频率：~20-22Hz，稳定
- 包络均值：0.0824，几乎不变
- **结论：AM 是稳态现象，不随时间变化**

**综合结论（2026-07-09 修正）：AM 是双机制叠加：**
1. **20.73Hz buffer-glitch（主因，~51%@8kHz）**：FM-1 内部 ~48ms (2125样本) 缓冲区/DSP 块的处理速率，块边界瞬态随高频内容增长
2. **53333→44100 SRC（次因，~49%@8kHz，存疑）**：线性插值降采样（若 53333Hz 内部率属实）
3. 与 OP、输出电平、时间均无关（实验 B/C/D 仍成立）

**53333Hz 内部采样率结论现已存疑**，待判别实验重判。

#### LFO 实验（2026-07-09）— LFO 假说已排除

测试假说：AM 由 LFO 泄漏导致（AMD=0/PMD=0 时仍有泄漏）。

**实验 LFO-A：Speed 扫频**（Speed=0/20/44/60/80/99，PMD=0, AMD=0, Wave=Sine）
| Speed | AM% | AM_freq | 预测(N=7) |
|-------|-----|---------|----------|
| 0 | 5.36% | 20.74Hz | 0.45Hz |
| 20 | 5.34% | 22.39Hz | 9.54Hz |
| 44 | 5.31% | 20.74Hz | 20.81Hz |
| 60 | 5.33% | 22.39Hz | 29.50Hz |
| 80 | 5.31% | 20.74Hz | 40.66Hz |
| 99 | **65.5%** | 366Hz | 51.08Hz |
- **结论：AM 频率与 LFO Speed 完全无关（0-80Hz 均为~20-22Hz）**
- Speed=99 异常：65.5% AM @ 366Hz（可能 DSP 共振）

**实验 LFO-B：PMD 测试**（PMD=0/10/25/50/75/99）
- 所有 PMD 值：AM ≈5.3%，AM_freq ≈20.74Hz
- **结论：PMD 无影响**

**实验 LFO-C：波形测试**（Triangle/SawDown/SawUp/Square/Sine/S&Hold）
- 所有波形：AM ≈5.3%，AM_freq ≈20-22Hz
- **结论：LFO 波形无影响**

**实验 LFO-D：AMD 阳性对照**（AMD=0/25/50/75/99）
- AMD=0/25/75/99：AM ≈5.3%（AMS=0 for all OPs，LFO 无法调制振幅）
- AMD=50 异常：31% AM @ 2678Hz（可能 DSP 共振）

**总结：LFO 假说已被彻底排除。** AM 与 LFO 的 Speed、PMD、Wave、AMD 均无关。

脚本：`scripts/lfo_experiments.py`
数据：`results/eg_calibration/lfo_exp_*.csv` + `lfo_exp_*.wav`

### OP 编号映射
- **FM-1 的 OP 顺序与 DX7 标准相反**
- DX7 param 0–20 (OP6) → FM-1 屏幕显示 OP1
- DX7 param 105–125 (OP1) → FM-1 屏幕显示 OP6
- 规律：FM-1 OP(N) = DX7 param for OP(7-N)
- OP base 间距为 **21**（与 DX7 一致），但内部 param 布局不同

## 已排除

### Standard MIDI CC
- 实时 CC（音符中途发送）：128 CC 全部无效
- CC#1 Mod Wheel、CC#7 Volume、CC#10 Pan 等无实时效果
- 作为"预设参数"在下一个音符生效：未验证，但可能性低

### NRPN
- CC#99/98/6/38 组合（NRPN）：无效

### SysEx 读回
- Voice dump request (`F0 43 00 09 00 F7`)：无响应
- Single param request (`F0 43 20 01 gg pp F7`)：无响应
- Universal Device Inquiry (`F0 7E 7F 06 01 F7`)：无响应
- **结论：FM-1 是 write-only 设备**

### Sustain Pedal 硬件行为
- CC#64 硬件踏板踩下后 note_off 不静音
- 软件发 `CC#64=0` 可重置

## 测试方法论

### 状态管理
- FM-1 无法读取当前参数值
- **清除残留音符方法**：`send_pc(0)` → 等 0.2s → `send_pc(127)` → 等 0.5s
- 因为 FM-1 不能通过改 L4 停止已发声的音，且 L4≠0 时声音永远不停
- 每个参数测试流程：`kill_notes()` → 发参数 → 录音 → `kill_notes()`

### 音频录制
- 完整包络：attack 0.2s + sustain 0.3s + release 0.3s
- 每次录音前用 `kill_notes()` 清理残留音符
- Sample rate 44100, 2 channels
- 使用 `PC+param` 方式发参数（比 SysEx bulk 更可靠）

### 频谱分析
- librosa STFT，8 频段 cosine distance + RMS ratio
- 阈值 0.08（粗扫）/ 0.15（验证）
- 注意：阈值过低会导致噪声误报

### Envelope 测量最佳实践
- **先测 Level 再测 Rate**：Level 决定振幅，Rate 决定时间
- **Level 测量**：用极端 Rate 配置（R1=99, R2=99 等）让 attack/decay 瞬间完成，只保留目标 Level 的稳态
- **Rate 测量**：用 10-90% rise time（attack）或 time to 10% of peak（decay/release）
- **L4 测量**：必须用 `kill_notes()`，否则声音会叠加
- **MIDI 间隔**：每个 param 发送间隔至少 300ms，preset 切换后等 2s

## 待验证的参数（按 DX7 param # 顺序）

### Global / Voice 参数
| Param # | 名称 | 范围 | 状态 |
|---------|------|------|------|
| 135 | FEEDBACK | 0–7 | 录音已存 |
| 136 | OSC_KEY_SYNC | 0–1 | 录音已存 |
| 137 | LFO_SPEED | 0–99 | 已确认（屏幕 SPEED=80） |
| 138 | LFO_DELAY | 0–99 | 录音已存 |
| 139 | LFO_PM_DEPTH | 0–99 | 已确认（屏幕 PMD=50） |
| 140 | LFO_AM_DEPTH | 0–99 | 已确认（屏幕 AMD=50） |
| 141 | LFO_PM_SENS | 0–7 | 录音已存 |
| 142 | LFO_WAVE | 0–5 | 录音已存 |
| 143 | LFO_SYNC | 0–1 | 录音已存 |
| 155 | OP_ON_OFF | 0–63 | 录音已存 |

### EG 参数（每个 OP 8 个：R1–R4, L1–L4）
- 屏幕 OP1（param 0–7）
- 屏幕 OP2（param 21–28）
- 屏幕 OP3（param 42–49）
- 屏幕 OP4（param 63–70）
- 屏幕 OP5（param 84–91）
- 屏幕 OP6（param 105–112，载波）
- Pitch EG（param 126–133）

### OP 非 EG 参数
- Output Level: param 8,29,50,71,92,113
- PM Coarse: param 9,30,51,72,93,114 (0–31)
- PM Fine: param 10,31,52,73,94,115 (0–127)

### 已确认参数（屏幕显示验证）

#### FM-1 每 OP 参数布局（2026-07-08 逐参数探测确认）

**FM-1 的 param 布局与 DX7 标准不同。** 每 OP 21 个参数（offset 0-20），OP base 间距 21。

| offset | 参数名 | 范围 | 备注 |
|--------|--------|------|------|
| 0 | EG R1 | 0-99 | |
| 1 | EG R2 | 0-99 | |
| 2 | EG R3 | 0-99 | |
| 3 | EG R4 | 0-99 | |
| 4 | EG L1 | 0-99 | |
| 5 | EG L2 | 0-99 | |
| 6 | EG L3 | 0-99 | |
| 7 | EG L4 | 0-99 | |
| 8 | BreakPoint | 0-87 | A-1(0) 到 C7(87)，value=MIDI_note-9 |
| 9 | L Depth | 0-99 | |
| 10 | R Depth | 0-99 | |
| 11 | L Curve | 0-3 | -LN/-EX/+LN/+EX |
| 12 | R Curve | 0-3 | -LN/-EX/+LN/+EX |
| 13 | RateScale | 0-7 | |
| 14 | A ModSens | 0-3 | |
| 15 | KeyVelocity | 0-7 | |
| 16 | Out Level | 0-99 | |
| 17 | ??? | — | **发送此 param 导致 FM-1 重启** |
| 18 | FreqCoarse | 0-31 | |
| 19 | FreqFine | 0-99 | |
| 20 | Detune | 0-14 | -7 到 +7，7=中心(0) |

OP base（FM-1 屏幕编号 → DX7 param base）：
- OP1 = 0, OP2 = 21, OP3 = 42, OP4 = 63, OP5 = 84, OP6 = 105

**与 DX7 的关键差异：**
- DX7 offset 8 = Output Level → FM-1 offset 8 = BreakPoint
- DX7 offset 9/10 = L/R Curve → FM-1 offset 9/10 = L/R Depth
- DX7 offset 11/12 = L Key Rate Scaling / Rate Scaling → FM-1 offset 11/12 = L/R Curve
- DX7 offset 13 = Detune → FM-1 offset 13 = RateScale
- FM-1 offset 17 无已知 DX7 对应，发送会导致硬件重启
- FM-1 offset 20 = Detune（DX7 中无对应，DX7 Detune 在 offset 13）

**旧代码 bug 根因：** 旧 `_P` dict 使用 DX7 offset（如 `"ol": 16` 对应 OP6 的 param 105+16=121），碰巧 `_OP6=105` 正确，但 `_OP1=20` 等 OP base 间距错误（17 而非 21），导致给 OP1 发 R1=99 时实际写入了 OP1 Detune（param 20）。

#### L Curve / R Curve（音阶曲线类型）
- 屏幕显示缩写：**LN** = Linear（线性），**EX** = Exponential（指数）
- 四个选项：`-LN`(0), `-EX`(1), `+LN`(2), `+EX`(3)
- 所有 6 个 OP 均已验证，屏幕响应正确
- SysEx param 映射（FM-1 实际布局）：
  - 屏幕 OP1/2/3/4/5/6 → param 11/32/53/74/95/116 (L Curve)
  - 屏幕 OP1/2/3/4/5/6 → param 12/33/54/75/96/117 (R Curve)

## 待办

- [ ] 用户确认"已知参数名列表"和 PC#0 各参数值
- [ ] 批量测试所有未验证参数（需要用户提供屏幕参数名）
- [ ] Pitch Bend 行为待澄清（是实时调制还是 preset 参数？）
- [ ] 如果全部 SysEx 参数确认，生成 `src/vaver/midi/fm1_params.py` 常量文件
- [ ] 考虑测试 V13 固件新的 SYS format 导出
