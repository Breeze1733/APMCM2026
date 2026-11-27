# Problem B, Question 2 | HYX 半秒节拍融合版（重构、机理与开放边界动态时延）

## 设计要点与运行方式

本目录为 **Q2 融合版**：以 Q0 统一半秒校正格号为输入时钟（亦支持省略 `--ticks` 直接运行未校准名义行序），融合了以下核心改进：
1. **去除 `6–65 s` 硬边界**：物理活塞流模型 `D1_plug`、对照模型与无约束滑窗均在开放区间（`0..120 s`、$V_{\text{eff}}\in[0,360]\text{ m}^3$）上仅受分段观测历史约束辨识；合成检验覆盖 `0 s` 零时滞与 `72.85 s`（`>65 s`）长时滞真值。
2. **根治未校准时间轴 `0 s` 时滞塌缩**：采用去耦半参数动态时延目标——在抗丢行不变的累计耗氧轴 $\Delta V_{\text{O}_2}(t)$ 上逐炉投影剥离慢冶金背景，以经中位/MAD 去丢行尖峰并逐炉尺度归一化的氧枪流率 $\tilde{q}_{\text{O}_2}(t_{\text{src}})$ 驱动动态响应。实测在未校准名义时钟下仍稳定辨识出 $\tau(4.74)=40.87\text{ s}$（已校准为 `36.70 s`），彻底避免旧版塌缩至 `0 s` 的缺陷。
3. **保留全部硬核验证与交接资产**：包含 `R1 vs R2` 留出/突发校验、三阶段冶金机理（`PCR` / 表观氧比 / 雅可比微积分恒等式）与 10 折跨炉 LOHO、500 次整炉 Bootstrap（`V_eff=0` 退化率 `0.0%`）、直接匹配事件与起吹耗氧互证、Q2→Q3 零泄漏前缀因果契约，以及 5 张 **300-DPI 英文注解图件**（含 **2×3 六曲线总图**）。

```powershell
# 1. 重跑十炉全部校正结果（默认读取 Q0 校正格号，输出至 results/ 与 figures/）
python -B src/Q2/hyxQ2/scripts/run_q2.py

# 2. 运行融合版回归与完整性检验（5 组测试，含 0 s / >65 s 合成恢复与未校准非塌缩核验）
python -B src/Q2/hyxQ2/scripts/verify_q2.py
```

如需运行未校准名义行序对照，可加 `--nominal --output <目标目录>`；也可通过 `--ticks <CSV>` 传入自定义格号表。

## 十炉全部校正产出索引（[`results/`](results/) & [`figures/`](figures/)）

完整数值解读与论文写作要点见中文交接报告：[q2_handoff_report.md](q2_handoff_report.md)。

| 类别 | 输出文件 | 说明 |
|---|---|---|
| **连续曲线与重构校验** | [curves.csv](results/curves.csv)、[reconstruction_metrics.csv](results/reconstruction_metrics.csv) | 10 炉 12 段 15,417 格连续曲线（含 `q_C_gas`, `q_O_gas`, `PCR` 与留一炉条件时滞界）及 `R1 vs R2` 配对留出、微积分闭合、锐阶跃与 CO 起升前泄露指标。 |
| **关系与三阶段机理** | [oxygen_relations.csv](results/oxygen_relations.csv)、[oxygen_relations_peak_increment.csv](results/oxygen_relations_peak_increment.csv)、[oxygen_relations_cross_heat.csv](results/oxygen_relations_cross_heat.csv)、[mechanisms_summary.csv](results/mechanisms_summary.csv) | 水平与 20 s 增量 Spearman $\rho$、10/10 炉先 $\text{CO}_2$ 后 $\text{CO}$ 达峰顺序、10 折跨炉 LOHO（3 网格 × 4 模型 × 4 目标），以及时延对齐后的 Stage I/II/III 体积比、`PCR`、雅可比与微积分恒等式校验。 |
| **开放边界动态时延** | [delay_table.csv](results/delay_table.csv)、[delay_models_loho.csv](results/delay_models_loho.csv)、[delay_unconstrained_bins.csv](results/delay_unconstrained_bins.csv) | 11 档流量 `D1_plug` 稳流/FOPDT 时延查表与 500 次 Bootstrap 95% 置信区间（无 `6–65 s` 限制）、5 模型 10 折 LOHO 明细、以及 `0..120 s` 无约束滑窗分档表。 |
| **直接事件与起吹耗氧** | [delay_events.csv](results/delay_events.csv)、[delay_by_flow.csv](results/delay_by_flow.csv)、[startup_doses.csv](results/startup_doses.csv)、[conditional_delay_at_flow.csv](results/conditional_delay_at_flow.csv) | 885 条直接可观测起吹/主吹事件明细、分流量汇总、十炉起吹耗氧锚点及恒定流量条件推算对照表。 |
| **验证汇总与 Q3 契约** | [q2_validation_summary.json](results/q2_validation_summary.json)、[q2_q3_handoff.json](results/q2_q3_handoff.json) | 全量校验指标（含双时钟非塌缩对比与 20 组开放边界合成恢复）及 250/250 零比特失配 Q2→Q3 前缀因果契约。 |
| **5 张英文 300-DPI 图件** | [fig_q2_01_all10_6curves_2x3.png](figures/fig_q2_01_all10_6curves_2x3.png)<br>[fig_q2_02_reconstruction_diagnostics.png](figures/fig_q2_02_reconstruction_diagnostics.png)<br>[fig_q2_03_oxygen_relations_and_mechanisms.png](figures/fig_q2_03_oxygen_relations_and_mechanisms.png)<br>[fig_q2_04_dynamic_delay_tau_q.png](figures/fig_q2_04_dynamic_delay_tau_q.png)<br>[fig_q2_05_delay_validation_and_robustness.png](figures/fig_q2_05_delay_validation_and_robustness.png) | ① **2×3** 十炉六曲线总图（含 10 炉中位线与补吹尾段）；② 重构阶跃/突发/留出诊断图；③ 耗氧关系、LOHO 与三阶段机理图；④ 开放边界动态时延 `τ(q)`、剖面与滑窗分档图；⑤ LOHO、双时钟非塌缩、0 s/&gt;65 s 合成恢复与事件对照图。 |

## 目录结构

```text
src/Q2/hyxQ2/
  README.md
  q2_handoff_report.md               队内中文建模交接报告（融合版十炉校正结果）
  q2_data_audit.md                   十炉原始数据审计记录
  requirements.txt
  planning/                          赛题解析与符号表
  scripts/
    run_q2.py                        命令行入口（默认读取 Q0 校正格号）
    data_io_q2.py                 原始工作簿读取、停吹分段与可选半秒格号对齐
    reconstruct_q2.py                非负区间积分样条 R1、PAVA/Hampel 基线 R2 与重构校验
    delay_q2.py                去 6-65 限制、抗 0 s 塌缩的去耦 D1_plug、LOHO、Bootstrap、滑窗与合成恢复
    mechanisms_q2.py           跨炉 LOHO、达峰顺序、20 s 增量与 Stage I/II/III 机理分解
    causal_q3_contract.py             Q2→Q3 在线因果特征契约与前缀零泄漏校验
    events_q2.py                 起吹与主吹直接同向瞬态事件匹配
    startup_dose_q2.py                  起吹耗氧量、留一炉条件时滞界与恒定流量对照
    plotting_q2.py              5 张英文注解 300-DPI 论文图件（含 2×3 六曲线总图）
    pipeline_q2.py                端到端融合版调度与原子导出
    verify_q2.py                5 组单元测试与产出品完整性检验
  results/                           十炉全部校正结果（15 份 CSV/JSON）
  figures/                           5 张英文注解 300-DPI 论文图件
```
