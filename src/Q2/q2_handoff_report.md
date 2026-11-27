# 2026 APMCM B 题第二问（Q2）半秒校正网格融合版建模交接报告

> 版本与数据口径：本报告完全对应 **Q2 融合版**（`src/Q2/scripts/run_q2.py`），以 Q0 统一半秒校正格号表 [`q0_half_second_row_mapping.csv`](../Q0/results/q0_half_second_row_mapping.csv) 对全部 10 炉（12 个连续吹炼分段，长空窗无支撑阈值 `dt > 2.5 s` 即 `≥ 3.0 s` 已与 Q1 v2.1 严格统一）重跑产出 [`results/`](results/) 为唯一依据（耗时 `47.5 s`，5 组回归与完整性测试全通过）。全部 5 张论文图件均保留完整英文注解与 300-DPI 分辨率，其中六曲线总图采用 **2×3 排布**。

---

## 一、核心结论总览与成果索引

| 任务模块 | 融合版核心定量结论（十炉全部校正） | 关键交付文件 |
|---|---|---|
| **① 离群剔除与连续信号重构** | 10 炉 12 段共 **15,417** 个 0.5 s 网格点（完整保留 **13,589** 条原始观测）；`R1` 在 `O₂ / CO₂ / CO` 三通道配对留出 RMSE 全面优于 `R2`（`1.4833 vs 1.7064`、`0.0578 vs 0.0686`、`0.1241 vs 0.1520 m³/s`）；微积分闭合相对误差 `<= 1.99e-4`；Att 1 `1401\|1402` `+2.94 m³/s` 锐阶跃恢复 **`2.9386 m³/s`**；CO 起升前泄露峰值 `<= 0.0968 m³/s`（0 次早溢）；1–3 拍注入突发 `CO₂` 100% 检出、`CO` 96–100% 检出，回放 RMSE 显著优于 `R2`（3 拍 `CO` 尖峰 `0.1087 vs 2.9937 m³/s`）。 | [curves.csv](results/curves.csv)、[reconstruction_metrics.csv](results/reconstruction_metrics.csv)、[2×3 六曲线总图](figures/fig_q2_01_all10_6curves_2x3.pdf)、[重构诊断图](figures/fig_q2_02_reconstruction_diagnostics.pdf) |
| **② 累计耗氧与烟气机理关系** | **10/10 炉**严格呈现“先 $\text{CO}_2$ 后 $\text{CO}$”达峰顺序（中位耗氧占比 **`0.2447`** vs **`0.6904`**）；10 折 LOHO（`dx=100, dt=20`, `13,107` 实测行）中 `integrated_oxygen_curve` 对 `Q_CO` 达 macro MAE **`934.48 m³`**（`R²=0.9615`），非线性曲线显著优于线性基准 `oxygen_affine`（`q_CO2 R²=-0.0291`）；时延对齐后三阶段表观氧当量比呈现 **`3.597 -> 7.172 -> 7.611`**、`PCR` 中位数 **`0.920 -> 0.250 -> 0.227`** 的清晰冶金演化，微积分恒等式 `99%` 误差 `<= 1.16e-5`、雅可比误差 `<= 1.25e-6`。 | [oxygen_relations.csv](results/oxygen_relations.csv)、[oxygen_relations_peak_increment.csv](results/oxygen_relations_peak_increment.csv)、[oxygen_relations_cross_heat.csv](results/oxygen_relations_cross_heat.csv)、[mechanisms_summary.csv](results/mechanisms_summary.csv)、[关系与机理总图](figures/fig_q2_03_oxygen_relations_and_mechanisms.pdf) |
| **③ 开放边界动态时延 $\tau(q_{\text{O}_2})$** | **彻底取消 `6–65 s` 限制**并采用**抗未校准 `0 s` 塌缩的去耦半参数物理活塞流模型 `D1_plug`**：全 10 炉辨识得 `(tau0=16.03 s, V_eff=97.96 m³, q0≈0.0002 m³/s, T_lag=20.00 s)`，在实测工况带 `2.35 -> 4.74 m³/s` 给出平滑单调下降稳流时延 **`57.71 -> 36.70 s`**（FOPDT `71.58 -> 50.56 s`）；500 次 Bootstrap 中 **`V_eff=0` 退化率为 `0.0%`**、`tau(4.35)-tau(4.74)` 95% CI 严格为正 **`[+0.76, +4.54] s`**；10 折 LOHO 中 `D1_plug` 在 **`8/10` 炉优于 `D0_const`**（RMSE `0.5377 vs 0.5386`，较未对齐 `0.6499` 显著下降 `p=0.0137`，残差相关自 `-0.1595` 跃升至 **`+0.5406`**）。 | [delay_table.csv](results/delay_table.csv)、[delay_models_loho.csv](results/delay_models_loho.csv)、[delay_unconstrained_bins.csv](results/delay_unconstrained_bins.csv)、[动态时延总图](figures/fig_q2_04_dynamic_delay_tau_q.pdf) |
| **④ 双时钟稳健性、合成检验与 Q3 接口** | 输入**未校准名义时间**数据时，`D1_plug` 仍稳定辨识出 **`tau(4.74)=40.87 s`**（`D0_const=39.00 s`），**完全避免了旧版塌缩至 ~0 s 的失效**；20 组开放边界合成检验精确恢复 `0.00 s` 零时滞（均值 `0.03 s`）与 `72.85 s`（`>65 s`）长时滞（均值 `72.80 s`），常值真值假阳性斜率 **`0/8`**；另附直接匹配事件、起吹耗氧对照与 **250/250 零失配 Q2→Q3 因果契约**。 | [delay_events.csv](results/delay_events.csv)、[startup_doses.csv](results/startup_doses.csv)、[q2_validation_summary.json](results/q2_validation_summary.json)、[q2_q3_handoff.json](results/q2_q3_handoff.json)、[验证与稳健性总图](figures/fig_q2_05_delay_validation_and_robustness.pdf) |

---

## 二、融合版关键技术创新：为什么既去除了 `6–65 s` 限制、又避免了未校准 `0 s` 塌缩

1. **旧版在未校准时间轴下塌缩至 `~0 s` 的数学根因**：
   - 旧版采用乘性跨炉共享增益模型 $y_h(t)\approx q_{\text{O}_2,h}(t_{\text{src}})\sum_k \beta_k \phi_k(V_{\text{O}_2,h}(t_{\text{src}}))$。在未校准名义时间轴下，各炉通信丢行率不同（如 Att 5 丢行 50.8%、Att 2 丢行 11.5%），导致两个并发畸变：(a) 名义氧流 $q_{\text{nom}}=dV/dt_{\text{nom}}$ 混入剧烈丢行尖峰；(b) 时移 $t\to t-\tau$ 使各炉 $V(t-\tau)$ 偏移量随丢行率剧烈分化，跨炉共享 $\beta_k$ 的宏观水平误差随 $\tau$ 增大而爆炸，迫使优化器将 $\tau$ 压向 `0 s`。
2. **融合版的去耦半参数物理活塞流建模（[`delay_q2.py`](scripts/delay_q2.py)）**：
   $$y_h(t) = \underbrace{\sum_{k=1}^{12} a_{h,k}\,\phi_k\!\big(\Delta V_{\text{O}_2,h}(t)\big)}_{\text{抗丢行累计耗氧慢背景 } g_h(V)} \;+\; \underbrace{b_h\,\mathcal{F}_{T_{\text{lag}}}\!\Big[\tilde{q}_{\text{O}_2,h}\!\big(t_{\text{src}}(t;\theta)\big)\Big]}_{\text{去尖峰流率动态输运响应 } (b_h\ge 0)} \;+\; \varepsilon_h(t)$$
   - **抗丢行慢背景剥离**：将冶金进度基函数锚定在不受丢行压缩影响的累计耗氧轴 $\Delta V_{\text{O}_2}(t)$ 上并逐炉投影剥离，彻底消除 $\tau$ 变化引起的跨炉 $V$ 错位；
   - **去丢行尖峰流率驱动**：从原始更新区间流率出发，经局部中位/MAD 剔除孤立丢行尖峰并逐炉归一化得到 $\tilde{q}_{\text{O}_2}$，再通过精确物理活塞流积分映射 $\int_{t_{\text{src}}}^{t-\tau_0}(q_{\text{O}_2}(s)+q_0)\,ds=V_{\text{eff}}$ 与一阶混合滤波 $\mathcal{F}_{T_{\text{lag}}}$ 驱动烟气动态调制；
   - **开放边界与全吹程激励**：取消 `6–65 s` 人为护栏，在开放搜索域（$\tau_0\in[0,80]\text{ s},\,V_{\text{eff}}\in[0,360]\text{ m}^3,\,\tau(4.74)\le 120\text{ s}$）与包含起吹爬坡响应的冻结支持（$t\ge 120\text{ s},\,\Delta V\le 3300\text{ m}^3$）上联合辨识。这不仅使模型在 `2.35–4.85 m³/s` 完整实测流率带上自然形成清晰内点极小值（见 [`fig_q2_04_dynamic_delay_tau_q.pdf`](figures/fig_q2_04_dynamic_delay_tau_q.pdf) 中排剖面图），而且使未校准名义时钟同样稳定收敛到 `40.87 s`（无 `0 s` 塌缩）。

---

## 三、核心实测数据表

### 1. 重构精度与抗突发对照（[`reconstruction_metrics.csv`](results/reconstruction_metrics.csv)）

| 检验项 | `R1` 非负样条（主模型） | `R2` 基线（PAVA/Hampel+PCHIP） | 说明 |
|---|---:|---:|---|
| 10 炉主段 `O₂` 连续 12 s 留出均值 RMSE (m³/s) | **1.4833** | 1.7064 | `R1` 降低 13.1% |
| 10 炉主段 `CO₂` 每 7 平台留出均值 RMSE (m³/s) | **0.0578** | 0.0686 | `R1` 降低 15.7% |
| 10 炉主段 `CO` 每 7 平台留出均值 RMSE (m³/s) | **0.1241** | 0.1520 | `R1` 降低 18.4% |
| 3 拍 `CO₂` 尖峰 / 掉线回放 RMSE (m³/s) | **0.0261 / 0.0258** | 0.3403 / 0.1571 | `R1` 100.0% 检出 |
| 3 拍 `CO` 尖峰 / 掉线回放 RMSE (m³/s) | **0.1087 / 0.1009** | 2.9937 / 0.5299 | `R1` 100% 尖峰 / 96% 掉线检出 |
| Att 1 `1401\|1402` `+2.94 m³/s` 锐阶跃恢复 | **2.9386 m³/s** | 0.3742 m³/s（未细化） | 保真度 99.95% |
| 全 12 段微积分闭合最大相对误差 / CO 起升前最大泄露 | **`1.99e-4` / `0.0968 m³/s`** | — | 严守 `<1e-3` 与 `<0.1 m³/s` |

### 2. 耗氧–烟气跨炉 LOHO（`dx=100 m³, dt=20 s`, `13,107` 公共实测行）与三阶段机理

| 预测目标 | `integrated_oxygen_curve` (MAE / $R^2$) | `oxygen_curve` (MAE / $R^2$) | `time_curve` (MAE / $R^2$) | `oxygen_affine` (MAE / $R^2$) | 实测达峰占比中位数 |
|---|---:|---:|---:|---:|---:|
| $q_{\text{CO}_2}$ (m³/s) | **1.5335 / 0.8485** | **1.5335 / 0.8485** | 1.5514 / 0.8466 | 4.2204 / -0.0291 | **0.2447**（`0.1470–0.2864`） |
| $q_{\text{CO}}$ (m³/s) | **3.9153 / 0.9118** | **3.9153 / 0.9118** | 3.9377 / 0.9105 | 8.0583 / 0.7246 | **0.6904**（`0.4073–0.9198`） |
| $Q_{\text{CO}_2}$ (m³) | 367.89 / **0.9720** | **364.63** / 0.9681 | 365.40 / 0.9683 | 487.89 / 0.9656 | — |
| $Q_{\text{CO}}$ (m³) | **934.48 / 0.9615** | 1,021.46 / 0.9554 | 1,032.45 / 0.9550 | 2,444.38 / 0.8234 | — |

时延对齐后全 10 炉三阶段体积比汇总（[`mechanisms_summary.csv`](results/mechanisms_summary.csv)）：
- **Stage I（吹硅造渣，$\Delta V<450\text{ m}^3$）**：表观氧当量比均值 **`3.597`**（`3.084–3.963`），中位 `PCR = 0.920`；
- **Stage II（主脱碳期，$450\text{ m}^3 \le \Delta V < 85\%$）**：表观氧当量比跃升至 **`7.172`**（`6.651–7.888`），中位 `PCR = 0.250`；
- **Stage III（吹炼末期，$\ge 85\%$）**：表观氧当量比 **`7.611`**（`7.117–8.689`），中位 `PCR = 0.227`；
- **微积分与雅可比守恒校验**：$|dQ_C/dV_{\text{O}_2}-q_C\cdot J/q_{\text{O}_2}|$ 全 10 炉 `99%` 分位误差 `<= 1.16e-5`，时间翘曲雅可比 `99%` 误差 `<= 1.25e-6`。

### 3. 开放边界动态时延查表与 10 折 LOHO / 双时钟对照（[`delay_table.csv`](results/delay_table.csv)）

全 10 炉 `D1_plug` 辨识参数：**$\tau_0 = 16.03\text{ s},\; V_{\text{eff}} = 97.96\text{ m}^3,\; q_0 \approx 0.0002\text{ m}^3/\text{s},\; T_{\text{lag}} = 20.00\text{ s}$**（500 次 Bootstrap：`V_eff=0` 比例 **`0.0%`**，$\tau(4.35)-\tau(4.74)$ 95% CI **`[+0.76, +4.54] s`**）：

| 氧枪流量 $q_{\text{O}_2}$ (m³/s) | 流率区间口径 | `D1_plug` 稳流时延 $\tau_{\text{ss}}$ (s) | FOPDT 半步滞后 (s) | 500 次 Bootstrap 95% CI (s) | `D0_const` (s) | `C2_exp` (s) |
|---:|---|---:|---:|---|---:|---:|
| 1.85 | `low_extrapolation` | **68.98** | 82.84 | `[49.62, 129.73]` | 37.41 | 69.25 |
| 2.35 | `observed_operating_band` | **57.71** | 71.58 | `[45.02, 102.13]` | 37.41 | 58.88 |
| 2.80 | `observed_operating_band` | **51.01** | 64.88 | `[42.29, 85.71]` | 37.41 | 51.15 |
| 3.50 | `observed_operating_band` | **44.02** | 57.88 | `[38.96, 68.57]` | 37.41 | 41.59 |
| 4.00 | `observed_operating_band` | **40.52** | 54.38 | `[36.67, 60.00]` | 37.41 | 36.23 |
| 4.35 | `observed_operating_band` | **38.55** | 52.41 | `[34.99, 55.17]` | 37.41 | 33.06 |
| 4.55 | `observed_operating_band` | **37.56** | 51.42 | `[33.98, 52.75]` | 37.41 | 31.44 |
| **4.74** | `observed_operating_band` | **36.70** | **50.56** | **`[33.10, 50.63]`** | 37.41 | 30.02 |
| 4.85 | `observed_operating_band` | **36.23** | 50.09 | `[32.62, 49.48]` | 37.41 | 29.24 |
| 5.00 | `high_extrapolation` | **35.62** | 49.48 | `[32.00, 48.00]` | 37.41 | 28.24 |
| 5.50 | `high_extrapolation` | **33.84** | 47.70 | `[29.09, 45.09]` | 37.41 | 25.30 |

10 折 LOHO 样本外对照（已校准 vs 未校准双时钟）：
- **已校准（Q0 0.5 s 格号）**：`Unaligned` RMSE **`0.6499`**（$r=-0.1595$） $\to$ `D0_const` **`0.5386`**（$r=+0.5397$, $p=0.0137$） $\to$ **`D1_plug` `0.5377`**（$r=+0.5406$, **`8/10` 炉优于 `D0_const`**） / `C2_exp` **`0.5323`**（$r=+0.5504$, `7/10` 炉优于 `D0_const`）。
- **未校准（名义 0.5 s 行序）**：`D1_plug` 给出 **`tau(4.74) = 40.87 s`**（`tau0=32.63 s, V_eff=39.09 m³`）、`D0_const = 39.00 s`，**无 `0 s` 塌缩**；但丢行时间畸变使样本外残差相关由 `0.5406` 降至 `0.1436–0.2015`，从正反两面印证了 Q0 半秒时钟校准的必要性。
- **开放边界合成恢复（4 种子 × 5 真值 = 20 组）**：`0.00 s` 零时滞均值恢复 **`0.03 s`**（最大误差 `0.12 s`）、`18.70 s` 常值恢复 **`18.65 s`**（`0/8` 假阳性斜率）、`32.07 s` 主吹活塞流恢复 **`32.36 s`**、`72.85 s`（`>65 s`）长时滞活塞流恢复 **`72.80 s`**（最大误差 `0.48 s`）。

### 4. 补充实证互证：直接事件匹配、无约束开放滑窗与起吹耗氧锚点
- **起吹耗氧锚点（[`startup_doses.csv`](results/startup_doses.csv)）**：10 炉 `CO₂` 起吹在软吹均流 `2.29–2.38 m³/s` 下中位等待 **`49.75 s`**（累计耗氧中位数 `117.41 m³`），与 `D1_plug` 在 `2.35 m³/s` 给出的 `57.71 s [45.02, 102.13]` 高度衔接；`CO` 起吹耗氧 `397.29 m³`（`120.50 s`）主要反映前期吹硅化学诱导期，论文中须与管输死区严格区分。
- **无约束 `150 s` 开放滑窗（[`delay_unconstrained_bins.csv`](results/delay_unconstrained_bins.csv)，lags `0..120 s`）**：`CO₂` 呈现 `<4.0` 档 `49.75 s` $\to$ `4.5–5.0` 档 `36.00 s` 的下降趋势，且 `5.0–5.5` 与 `>=5.5` 两档严格为空档；`CO` 与 `Combined` 在高流平稳段受脱碳波动影响离散度显著放大，印证引入物理守恒结构 `D1_plug` 的必要性。
- **直接主吹瞬态匹配（[`delay_events.csv`](results/delay_events.csv)）**：12 条唯一匹配事件作为无参数补充证据归档于 [`fig_q2_05_delay_validation_and_robustness.pdf`](figures/fig_q2_05_delay_validation_and_robustness.pdf) 右下子图。

---

## 四、一键复现与校验命令

```powershell
# 1. 重跑十炉全部校正结果（默认读取 Q0 校正格号，输出至 results/ 与 figures/）
python -B src/Q2/scripts/run_q2.py

# 2. 运行回归与完整性校验（5/5 通过）
python -B src/Q2/scripts/verify_q2.py
```
