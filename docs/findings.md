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

### Envelope 校准（2026-07-04）
硬件测量方法：每次改参数后 `PC#0 → PC#127` 清除残留音符，再录音。

#### Level 物理意义（标准 DX7 映射）
- **L1**：Attack 峰值振幅（L=0 = 最小，L=99 = 最大）
- **L2**：Decay1 目标振幅
- **L3**：Decay2 目标振幅
- **L4**：Release 目标振幅（L4≠0 时声音永远不停，FM-1 不能通过改 L4 停止已发声的音）

实测振幅（OP6，L1=99 时 peak≈0.059）：
| L1 | Peak | L2 | Sustain(0.5s) | L3 | Sustain(0.5s) | L4 | Release(1.8s) |
|----|------|----|---------------|----|---------------|---|----------------|
| 0 | 0.00003 | 0 | 0.0022 | 0 | 0.0026 | 0 | 0.0077 |
| 20 | 0.00006 | 20 | 0.0029 | 20 | 0.0023 | 20 | 0.0098 |
| 40 | 0.00040 | 40 | 0.0029 | 40 | 0.0025 | 40 | 0.0098 |
| 60 | 0.00211 | 60 | 0.0022 | 60 | 0.0025 | 60 | 0.0068 |
| 80 | 0.01202 | 80 | 0.0110 | 80 | 0.0127 | 80 | 0.0071 |
| 99 | 0.05896 | 99 | 0.0447 | 99 | 0.0613 | 99 | 0.0420 |

#### Rate 物理意义
- **R1**：Attack 0→L1 的速度（10-90% rise time，ms）
- **R2**：Decay1 L1→L2 的速度
- **R3**：Decay2 L2→L3 的速度
- **R4**：Release L3→L4 的速度（note-off 后）

实测时间：
| R1 | Rise(ms) | R2 | Decay1 to 10%(s) | R3 | Decay2 to 10%(s) | R4 | Release to 10%(s) |
|----|----------|----|-------------------|----|------------------|----|-------------------|
| 30 | 347 | 0-30 | ~1.04 | 0-30 | ~1.04 | 0-30 | >1s (hold) |
| 40 | 235 | 40 | 0.96 | 40 | 0.97 | 40 | 0.88 |
| 50 | 97 | 50 | 0.34 | 50 | 0.34 | 50 | 0.33 |
| 60 | 31 | 60 | 0.14 | 60 | 0.14 | 60 | 0.11 |
| 70 | 11 | 70 | 0.08 | 70 | 0.08 | 70 | 0.07 |
| 80 | 3.5 | 80 | 0.06 | 80 | 0.06 | 80 | 0.05 |
| 90 | 1.8 | 90 | 0.05 | 90 | 0.05 | 90 | 0.05 |
| 99 | 1.8 | 99 | 0.05 | 99 | 0.05 | 99 | 0.04 |

关键发现：
- R2/R3 有**低 rate 平台**：0-30 几乎无变化（~1.04s），40+ 才开始加速
- R4 有**hold 阶段**：0-30 长 hold（>1s），40+ 才开始 release
- 旧 R1 表完全错误（hardware 快 26x）

#### 数据文件
- `results/envelope_calibration.csv` — 原始测量数据
- `results/read_calibration.m` — MATLAB 读取+绘图代码

### OP 编号映射
- **FM-1 的 OP 顺序与 DX7 标准相反**
- DX7 param 0–20 (OP6) → FM-1 屏幕显示 OP1
- DX7 param 105–125 (OP1) → FM-1 屏幕显示 OP6
- 规律：FM-1 OP(N) = DX7 param for OP(7-N)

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
| 137 | LFO_SPEED | 0–127 | 录音已存 |
| 138 | LFO_DELAY | 0–127 | 录音已存 |
| 140 | LFO_AM_DEPTH | 0–127 | 录音已存 |
| 141 | LFO_PM_SENS | 0–7 | 录音已存 |
| 142 | LFO_WAVE | 0–5 | 录音已存 |
| 155 | OP_ON_OFF | 0–63 | 录音已存 |

### EG 参数（每个 OP 8 个：R1–R4, L1–L4）
- OP6（DX7 param 0–7，屏幕 OP1）
- OP5（DX7 param 21–28，屏幕 OP2）
- OP4（DX7 param 42–49，屏幕 OP3）
- OP3（DX7 param 63–70，屏幕 OP4）
- OP2（DX7 param 84–91，屏幕 OP5）
- OP1（DX7 param 105–112，屏幕 OP6，载波）
- Pitch EG（DX7 param 126–133）

### OP 非 EG 参数
- Output Level: param 8,29,50,71,92,113
- PM Coarse: param 9,30,51,72,93,114 (0–31)
- PM Fine: param 10,31,52,73,94,115 (0–127)

### 已确认参数（屏幕显示验证）

#### L Curve / R Curve（音阶曲线类型）
- 屏幕显示缩写：**LN** = Linear（线性），**EX** = Exponential（指数）
- 四个选项：`-LN`(0), `-EX`(1), `+LN`(2), `+EX`(3)
- 所有 6 个 OP 均已验证，屏幕响应正确
- SysEx param 映射（与 DX7 标准一致）：
  - 屏幕 OP1/2/3/4/5/6 → DX7 param 11/32/53/74/95/116 (L Curve)
  - 屏幕 OP1/2/3/4/5/6 → DX7 param 12/33/54/75/96/117 (R Curve)

## 待办

- [ ] 用户确认"已知参数名列表"和 PC#0 各参数值
- [ ] 批量测试所有未验证参数（需要用户提供屏幕参数名）
- [ ] Pitch Bend 行为待澄清（是实时调制还是 preset 参数？）
- [ ] 如果全部 SysEx 参数确认，生成 `src/vaver/midi/fm1_params.py` 常量文件
- [ ] 考虑测试 V13 固件新的 SYS format 导出
