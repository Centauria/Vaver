# FM-1 MIDI 控制发现记录

## 设备基本信息

- M-VAVE FM-1，2026年6月发布，低预算 DX7 风格 FM 合成器
- 128 个 preset，32 种算法，6 个 operator
- 引擎基于 Dexed（开源 DX7 模拟器）
- **SysEx 只写不支持读回**（write-only）
- **左右声道输出完全相同**（引擎 mono，DAC 复制到双声道）

## 已确认有效

### Program Change
- `send_pc(program)` — 切换预设，屏幕显示对应编号
- 128 个 preset 均可切换
- **注意**：FM-1 在 preset 切换时不会自动停止当前音符，必须配合 `send_pc(0)` 再切回来才能静音

### DX7 SysEx Parameter Change
- **格式**：`F0 43 1x 01 gg pp vv F7`
  - `gg` = 参数组（0x00 = param 0–127，0x01 = param 128–155）
  - `pp` = 组内参数号
  - `vv` = 值
- Python API：`midi.send_dx7_param(param_number, value)` 或 `midi.send_algo(algorithm)`
- 所有 155 个 voice parameter 均可通过此方式写入
- **可靠发送方式**：先 `send_pc(127)` 加载预设，等待 2s，再逐个发 param（每个间隔 300ms+）

### FM-1 参数布局（与 DX7 不同）

每 OP 21 个参数（offset 0-20），OP base 间距 21。OP base：OP1=0, OP2=21, OP3=42, OP4=63, OP5=84, OP6=105。

| offset | 参数名 | 范围 | 备注 |
|--------|--------|------|------|
| 0-3 | EG R1-R4 | 0-99 | |
| 4-7 | EG L1-L4 | 0-99 | |
| 8 | BreakPoint | 0-87 | DX7 offset 8 = Output Level |
| 9/10 | L/R Depth | 0-99 | DX7 offset 9/10 = L/R Curve |
| 11/12 | L/R Curve | 0-3 | -LN/-EX/+LN/+EX |
| 13 | RateScale | 0-7 | DX7 offset 13 = Detune |
| 16 | Out Level | 0-99 | |
| 17 | ??? | — | **发送此 param 导致 FM-1 重启** |
| 18 | FreqCoarse | 0-31 | |
| 19 | FreqFine | 0-99 | |
| 20 | Detune | 0-14 | -7 到 +7，7=中心(0) |

### AM 来源判别（2026-07-10 最终结论）

**FM-1 的模拟输出（Line Out）本质上是干净的——此前通过 USB 观测到的 AM 几乎全部来自 USB 传输层，不是 FM-1 引擎行为。**

#### 实验方法

对比 FM-1 USB 数字输出（WDM-KS）与 FM-1 模拟 Line Out（经 Realtek 声卡 Line In 采集，WDM-KS），同一 FM-1 音色、同一时刻。

#### 结果（8kHz 载波）

| 指标 | FM-1 USB | FM-1 Line Out |
|------|---------|---------------|
| AM 深度 | **5.34%** | **0.62%** |
| AM 频率依赖 | `f^2.33` 幂律 (R²=0.9992) | 平坦 ~0.6-1.7% |
| 包络谱 20.73Hz | magnitude 463 | **无** (0.5) |
| 包络谱 7.81Hz | magnitude 51 | **无** (0.8) |
| 包络谱 1.65Hz | magnitude 77 | **无** (0.7) |
| 信号谱 ±1.65Hz | 6-10% 载波 | 0.3%（弱30×） |
| 信号谱 ±7.81Hz | 4-5% 载波 | **无** (<0.05%) |
| 信号谱 ±20.73Hz | 0.6-2% 载波 | **无** (<0.02%) |

#### 频率扫描对比（6 频点）

| 频率 | USB AM% | LineOut AM% |
|------|---------|-------------|
| 500 Hz | 0.505% | 1.675% |
| 1 kHz | 0.212% | 1.551% |
| 2 kHz | 0.329% | 1.621% |
| 4 kHz | 1.251% | 0.598% |
| 8 kHz | 5.344% | 0.623% |
| 15 kHz | 23.596% | 0.777% |

- USB: 幂律 `A·f^2.33`, R²=0.9992
- Line Out: 平坦，无幂律（R²=0.72）

#### 结论

1. `f^2.33` 幂律 AM 是 **Windows USB 音频驱动的 artifact**，不是 FM-1 引擎行为
2. 20.73Hz "DSP 块处理" AM 是 **USB 缓冲区处理**（Windows UAC1 驱动）
3. 7.81Hz "sine LUT 量化" AM 是 **USB 传输 artifact**（Dexed 引擎内部确实有 1024-entry LUT，但它在模拟输出中不产生可测的 AM）
4. 1.65Hz "DPLL FM" 主要是 USB，模拟路径有微弱残余（DAC 时钟抖动）
5. FM-1 的实际音频信号（DAC 输出）本质上是干净的

#### 对包络校准的影响

- USB AM 不影响低频包络 shape（attack/decay/sustain/release 是几 Hz 的现象，20.73Hz AM 会被 Hilbert 包络提取滤掉）
- 如需干净的 AM-free 录音，应使用模拟路径（FM-1 Line Out → 声卡 Line In）

#### 实验脚本与数据

- `scripts/lineout_characterize.py` — Phase 0-3 自动化（动态设备检测）
- `scripts/lineout_phase4_analysis.py` — 分析报告
- `results/lineout_am/` — 所有 WAV 和 CSV 数据

### Envelope 校准（2026-07-06 V2）

**校准脚本**：`scripts/calibrate_v2.py`

#### Level 映射（dB-linear，L1-L4 共用）

拟合：`amp = 0.0566 * 10^((L-99) * 0.0376)` (≈0.75 dB/step)

| L | amplitude |
|---|-----------|
| 0 | 0.000010（噪声地板） |
| 50 | 0.000868 |
| 70 | 0.004908 |
| 90 | 0.026726 |
| 99 | 0.053862 |

#### Rate 映射

**R1 Attack**（10-90% rise time, ms）：
| R1 | 0 | 10 | 20 | 25 | 30 | 40 | 50 | 70 | 99 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| rise | 25370 | 8734 | 3209 | 1581 | 905 | 318 | 100 | 12 | 0.6 |

**R2 Decay1**（半衰期 ms）：
| R2 | 10 | 20 | 30 | 40 | 50 | 70 | 90 | 99 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| hl | 5377 | 2230 | 693 | 235 | 66 | 10 | 1.2 | 0.7 |

**R3 Decay2**（半衰期 ms，独立实测，非 R2 的 0.4×）：
| R3 | 10 | 20 | 30 | 40 | 50 | 70 | 90 | 99 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| hl | 5538 | 2264 | 678 | 235 | 64 | 11 | 1.5 | 1.0 |

**R4 Release**（T10, ms）：
| R4 | 0 | 10 | 20 | 30 | 40 | 45 | 50 | 60 | 71 | 99 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| T10 | 50445 | 19809 | 7661 | 2396 | 826 | 462 | 212 | 81 | 29 | 5 |

#### 数据文件
- `results/eg_calibration/r1.csv` — R1 0-99
- `results/eg_calibration/r2.csv` — R2×L2 网格
- `results/eg_calibration/r3.csv` — R3×L3 网格（首次独立测量）
- `results/eg_calibration/r4.csv` — R4 0-99
- `results/eg_calibration/levels.csv` — Level 振幅
- `src/vaver/test/envelope_data.py` — 查表数据

### Envelope 校准 via Line Out（2026-07-10）

**校准脚本**：`scripts/calibrate_lineout.py`

#### 背景

USB 路径有 ~5%@8kHz 的 AM artifact（f^2.33 幂律）。Line Out 实验已确认这是 USB 传输层 artifact，FM-1 模拟输出本质上是干净的。因此需要验证 USB 校准数据是否需要通过 Line Out 重新采集。

#### Level 映射对比（USB vs Line Out）

| L | USB amplitude | Line Out amplitude | Diff% |
|---|---------------|-------------------|-------|
| 0 | 0.000010 | 0.000460 | +4365% |
| 20 | 0.000060 | 0.000515 | +764% |
| 40 | 0.000357 | 0.000647 | +81% |
| 60 | 0.002053 | 0.002432 | +18% |
| 80 | 0.011069 | 0.013532 | +22% |
| 99 | 0.053862 | 0.064080 | +19% |

**结论**：Line Out 底噪更高（~33dB），但高电平信号更准确（无 USB AM artifact）。低电平（L=0-45）差异巨大，表明 USB 校准数据在低电平区域不准确。

#### R1 Attack 对比（USB vs Line Out）

| R1 | USB rise_ms | Line Out rise_ms | Diff% |
|----|-------------|------------------|-------|
| 0 | 25370 | 22111 | -13% |
| 10 | 8734 | 8351 | -4% |
| 20 | 3209 | 2355 | -27% |
| 30 | 905 | 933 | +3% |
| 50 | 100 | 101 | +2% |
| 70 | 12 | 12 | +5% |
| 80 | 3.4 | 21.6 | +535% |
| 90 | 0.6 | 19.0 | +3067% |
| 99 | 0.6 | 18.4 | +2967% |

**结论**：快速攻击（R1=70-99）差异巨大！USB 数据的 0.6ms 是被 USB AM artifact影响的测量结果，Line Out 的 18-21ms 更接近真实值。

#### R4 Release 对比（USB vs Line Out）

| R4 | USB T10_ms | Line Out T10_ms | Diff% |
|----|------------|-----------------|-------|
| 5 | 34047 | 43633 | +28% |
| 10 | 19809 | 25457 | +29% |
| 20 | 7661 | 9598 | +25% |
| 30 | 2396 | 2683 | +12% |
| 40 | 826 | 913 | +11% |
| 50 | 212 | 261 | +23% |
| 60 | 29 | 58 | +100% |

**结论**：Line Out 测量值普遍比 USB 高 10-100%，表明 USB AM artifact 确实影响了 Release 的测量。

#### 最终结论

1. **USB 校准数据需要通过 Line Out 重新采集**，特别是：
   - Level 低电平（L=0-45）：差异 >80%
   - R1 快速攻击（R1=70-99）：差异 >500%
   - R4 中速释放（R4=50-60）：差异 >100%

2. **Line Out 校准数据已更新到 `src/vaver/test/envelope_data.py`**：
   - Level: `amp = 0.044886 * 10^((L-99) * 0.02918)` (0.58 dB/step)
   - R1: `t = 27671.70 * exp(-0.11864 * R) + 15.50`
   - R4: `t = 2672694.50 * exp(-0.20066 * R) + 0.10`

3. **R2/R3 数据仍使用 USB 校准**（差异 <5%，在测量不确定度内）

#### 数据文件
- `results/lineout_calibration/phase0_validate.csv` — Phase 0 验证结果
- `results/lineout_calibration/levels.csv` — Level 振幅（Line Out）
- `results/lineout_calibration/r1.csv` — R1 0-99（Line Out）
- `results/lineout_calibration/r2.csv` — R2×L2 网格（Line Out）
- `results/lineout_calibration/r3.csv` — R3×L3 网格（Line Out）
- `results/lineout_calibration/r4.csv` — R4 0-99（Line Out）
- `results/lineout_calibration/compare_usb_vs_lineout.csv` — USB vs Line Out 对比

### 随机测试暴露的 Attack 模型缺陷（2026-07-10）

#### 测试方法

基于 128 SINE 预置，随机修改 OP6 的 Rate1-4、Level1-4 共 8 个参数，用 Line Out 录制 HW 音频，与 SIM 渲染对比。多尺度 STFT 差异全局最大值作为指标。

**脚本**：`scripts/random_test.py`
**数据**：`results/random_test/`

#### 结果

| 指标 | 结果 |
|------|------|
| 峰值匹配 | <0.1% |
| STFT max diff | -0.2dB 到 -0.6dB（需要 -30dB） |
| 最差 bin 位置 | 100% 在 attack 区域（前 100ms） |
| 最差频率 | OP6 基频 ~2093Hz |

#### 最差 bin 分析（Test 6, R1=36, L1=99）

| 时间 | HW RMS | SIM RMS | 倍率 | 说明 |
|------|--------|---------|------|------|
| 60ms | 0.0005 | 0.0172 | 34x | SIM 已 ramp，HW 几乎静音 |
| 80ms | 0.0004 | 0.0215 | 53x | SIM 到达 24% peak，HW 0.4% |
| 190ms | 0.0014 | 0.0390 | 28x | HW 仍在 1.5% peak |

**根因**：SIM 的 exponential attack 从 t=0 就产信号，HW 有 ~50-150ms 硬件延迟。

#### 已知代码问题

1. `_advance()` 中 R1<55 和 R1>=55 分支完全相同（都是 `tau = rise_10_90 / 2.198`），Gompertz 模式从未被触发
2. R1=0 时 target 被设为 0.0 而非 L2
3. `if True:` 死代码（line 1411）
4. slow attack 分支有重复赋值

#### 底噪数据

Line Out 底噪：RMS = 0.00046（-66.7 dBFS）
静音录音：`results/lineout_am/phase1_silence_lineout.wav`
**结论**：噪声 masking 对当前问题无帮助（错误在 attack 信号区）

### 频率参数模型（2026-07-06 实验验证）

#### FreqCoarse（0-31）：直接整数倍率
- 0 → 0.5×, 1 → 1.0×, 2 → 2.0×, **n → n×**
- 与 DX7 的区别：DX7 在 index 16 处是 15.0×（跳过 16×），FM-1 是真正的 16×

#### FreqFine（0-99）：线性频率偏移
```
ratio = (100 + FreqFine) / 100
```
- 0 = ×1.0, 25 = ×1.25, 50 = ×1.50, 75 = ×1.75, 99 = ×1.99
- 与 DX7 的区别：DX7 FreqFine=50=中心（±50音分），FM-1 是纯线性加法

### L/R Curve（音阶曲线类型）
- LN = Linear, EX = Exponential
- 四个选项：-LN(0), -EX(1), +LN(2), +EX(3)
- 所有 6 个 OP 均已验证

## 已排除

### Standard MIDI CC / NRPN
- 实时 CC（音符中途发送）：128 CC 全部无效
- NRPN（CC#99/98/6/38）：无效

### SysEx 读回
- Voice dump request / Single param request / Universal Device Inquiry：全部无响应
- **结论：FM-1 是 write-only 设备**

### LFO 与 AM 的关系
- LFO Speed/PMD/AMD/Wave 均不影响 AM（AM 始终 ~5.3%@8kHz，与 LFO 参数无关）
- **LFO 假说已排除**

## 测试方法论

### 状态管理
- FM-1 无法读取当前参数值
- 清除残留音符：`send_pc(0)` → 0.2s → `send_pc(127)` → 0.5s
- 每个参数测试：`kill_notes()` → 发参数 → 录音 → `kill_notes()`

### 音频录制
- Sample rate 44100, 2 channels
- MIDI 间隔：每个 param 发送间隔至少 300ms，preset 切换后等 2s

### Envelope 测量最佳实践
- 先测 Level 再测 Rate
- Level 测量：用极端 Rate 配置让 attack/decay 瞬间完成
- Rate 测量：用 10-90% rise time（attack）或 time to 10% of peak（decay/release）

### OP1 参考载波 onset 检测（2026-07-16）

#### 问题
之前的 onset 检测在 OP6 包络上进行，当 OP6 attack 慢（R1 低值）时阈值失准，
导致 segment 切分不准。

#### 方案
在 `128 SINE.yaml` 中将 OP1 固定为 instant attack (R1=99, L1=99,
FreqCoarse=31, OutLevel=60)，作为 onset 参考载波。OP2-OP5 静音。Algorithm 32
保证所有 OP 相加到输出。

- OP1 载波 ~8109 Hz，与 OP6 (~2093 Hz) 远隔，bandpass Hilbert 自然分离
- OP1 永远 instant attack，是干净的阶跃信号
- onset 直接用 `find_hw_onset_idx()` 在 OP1 包络上阈值检测
- 10 次测试 onset 标准差 < ±2ms（vs 旧方法 ±44ms）

#### 验证
`uv run python scripts/random_test.py --seed 42 --num-tests 10`
- onset: 107.3-109.5ms，一致性好
- 9/10 通过 @ 2.0dB 阈值
- T7 残留失败来自模型偏差（R1=36 理论 608ms vs HW 实测 896ms）
