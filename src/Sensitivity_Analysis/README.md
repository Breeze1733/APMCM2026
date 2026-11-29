# 模型灵敏性实验结果

本目录收录 2026 年 11 月 29 日三组补充实验的正式产物。三组实验均使用十份原始附件，逐次留出一炉检验。Q3 在主吹段的 12,538 个实测配对时点计分，先计算各炉 MAE，再对十炉等权平均。

| 实验 | 十炉结果 | 图表与逐炉数据 |
|---|---|---|
| Q2 时延 | 混合时间上限从 20 s 放宽至 80 s 后，7 炉改善，平均 RMSE 从 0.53769 升至 0.53981 m³/s。保留 20 s 上限。供氧流量为 4.74 m³/s 时，稳流时延为 36.70 s，500 次整炉重抽样的 95% 区间为 33.10–50.63 s。 | [时延图](Answer-Q2/results/sensitivity/q2_delay_sensitivity.pdf) · [逐折拟合](Answer-Q2/results/sensitivity/free_fits.csv) · [区间与参数汇总](Answer-Q2/results/sensitivity/summary.json) |
| Q3 光谱消融 | 关闭探头时，完整 B 相对仅耗氧残差对照的 CO₂ 平均 MAE 下降 10.18%，6/10 炉改善。CO 平均 MAE 增加 3.38%。CO₂ 的改善集中在吹炼中段，该段 MAE 下降 17.78%，8/10 炉改善。 | [模型消融表](Answer-Q3/results/sensitivity_ablation/summary.csv) · [分阶段变化与改善炉数](Answer-Q3/results/sensitivity_ablation/effects.csv) · [逐炉 MAE](Answer-Q3/results/sensitivity_ablation/by_heat.csv) |
| Q3 探头周期 | 校准时钟下，相对 0.5 s，15 s 时 CO₂、CO 的平均 MAE 分别增加 6.99%、8.07%，两种气体各有 8/10 炉达标。15 s 为连续达标的最长受测周期，主吹段实际读取次数减少 96.22%。 | [完整 13 档应用表](Answer-Q3/results/sensitivity_probe/expanded_table.csv) · [逐炉 MAE 与读取次数](Answer-Q3/results/sensitivity_probe/expanded_by_heat.csv) · [逐折参数](Answer-Q3/results/sensitivity_probe/expanded_parameters.csv) |

探头应用表包含关闭档。有限周期的读取次数取四个起始相位的平均，十炉合计从 13,438.5 次降至 508.5 次。周期推荐适用于本次十炉和校准时钟下重新选定的反馈参数。
