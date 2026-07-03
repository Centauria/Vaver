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

### DX7 SysEx Parameter Change
- **格式**：`F0 43 1x 01 gg pp vv F7`
  - `gg` = 参数组（0x00 = param 0–127，0x01 = param 128–155）
  - `pp` = 组内参数号
  - `vv` = 值
- Python API：`midi.send_dx7_param(param_number, value)` 或 `midi.send_algo(algorithm)`
- 所有 155 个 voice parameter 均可通过此方式写入

### 已验证有效的参数

| Param # | 名称 | 范围 | 有效? | 备注 |
|---------|------|------|-------|------|
| 134 | ALGORITHM | 0–31 | ✅ | 确认，32种算法 |
| 139 | LFO_PM_DEPTH | 0–127 | ✅ | max时"很明显的音调抖动" |
| 143 | LFO_SYNC | 0–1 | ✅ | 有明显变化 |
| 144 | TRANSPOSE | 0–48 | ✅ | 有明显变化 |
| 4 | OP6_L1 (屏幕OP1) | 0–127 | ✅ | 用户确认"004有用" |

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
- 每个参数测试流程：`PC#0` → 录 baseline → 发参数值 → 录音 → `PC#0` 重置
- 每次只测一个参数，避免状态污染

### 音频录制
- 完整包络：attack 0.2s + sustain 0.3s + release 0.3s
- 每次录音前发 `CC#64=0, CC#123=0, CC#120=0` 清理残留音符
- Sample rate 44100, 2 channels

### 频谱分析
- librosa STFT，8 频段 cosine distance + RMS ratio
- 阈值 0.08（粗扫）/ 0.15（验证）
- 注意：阈值过低会导致噪声误报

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

## 待办

- [ ] 用户确认"已知参数名列表"和 PC#0 各参数值
- [ ] 批量测试所有未验证参数（需要用户提供屏幕参数名）
- [ ] Pitch Bend 行为待澄清（是实时调制还是 preset 参数？）
- [ ] 如果全部 SysEx 参数确认，生成 `src/vaver/midi/fm1_params.py` 常量文件
- [ ] 考虑测试 V13 固件新的 SYS format 导出
