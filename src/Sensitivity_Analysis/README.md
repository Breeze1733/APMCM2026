# 模型灵敏性实验结果

本目录收录 2026 年 11 月 29 日三组补充实验的正式产物。三组实验均使用十份原始附件，逐次留出一炉检验。Q3 在主吹段的 12,538 个实测配对时点计分，先计算各炉 MAE，再对十炉等权平均。

| 实验 | 十炉结果 | 图表与逐炉数据 |
|---|---|---|
| Q2 时延 | 混合时间上限从 20 s 放宽至 80 s 后，7 炉改善，平均 RMSE 从 0.53769 升至 0.53981 m³/s。保留 20 s 上限。供氧流量为 4.74 m³/s 时，稳流时延为 36.70 s，500 次整炉重抽样的 95% 区间为 33.10–50.63 s。 | [时延图](Answer-Q2/results/sensitivity/q2_delay_sensitivity.pdf) · [逐折拟合](Answer-Q2/results/sensitivity/free_fits.csv) · [区间与参数汇总](Answer-Q2/results/sensitivity/summary.json) |
| Q3 光谱消融 | 关闭探头时，完整 B 相对仅耗氧残差对照的 CO₂ 平均 MAE 下降 10.18%，6/10 炉改善。CO 平均 MAE 增加 3.38%。CO₂ 的改善集中在吹炼中段，该段 MAE 下降 17.78%，8/10 炉改善。 | [模型消融表](Answer-Q3/results/sensitivity_ablation/summary.csv) · [分阶段变化与改善炉数](Answer-Q3/results/sensitivity_ablation/effects.csv) · [逐炉 MAE](Answer-Q3/results/sensitivity_ablation/by_heat.csv) |
| Q3 探头周期 | 校准时钟下，相对 0.5 s，15 s 时 CO₂、CO 的平均 MAE 分别增加 6.99%、8.07%，两种气体各有 8/10 炉达标。15 s 为连续达标的最长受测周期，主吹段实际读取次数减少 96.22%。 | [完整 13 档应用表](Answer-Q3/results/sensitivity_probe/expanded_table.csv) · [逐炉 MAE 与读取次数](Answer-Q3/results/sensitivity_probe/expanded_by_heat.csv) · [逐折参数](Answer-Q3/results/sensitivity_probe/expanded_parameters.csv) |

探头应用表包含关闭档。有限周期的读取次数取四个起始相位的平均，十炉合计从 13,438.5 次降至 508.5 次。周期推荐适用于本次十炉和校准时钟下重新选定的反馈参数。

## 实验源码

| 实验 | 运行入口 | 配套实现 |
|---|---|---|
| Q2 时延 | [时延拟合、逐炉验证与绘图](Answer-Q2/scripts/delay_sensitivity.py) | 同一脚本完成 GPU 网格计算、连续精化和整炉重抽样 |
| Q3 光谱消融 | [耗氧残差对照与评分](Answer-Q3/scripts/sensitivity_ablation/run_ablation.py) | [原始附件与标签准备](Answer-Q3/scripts/sensitivity_ablation/prepare.py) · [完整 B 重拟合](Answer-Q3/scripts/sensitivity_ablation/refit_full_b.py) · [历史分箱规则](Answer-Q3/scripts/sensitivity_oof/hgb_bins.py) |
| Q3 探头周期 | [周期选参与回放](Answer-Q3/scripts/sensitivity_probe/run_probe.py) | [折内软预测重建](Answer-Q3/scripts/sensitivity_oof/build.py) · [GPU 回放接口](Answer-Q3/scripts/sensitivity_probe/gpu_replay.py) · [CUDA 观测器内核](Answer-Q3/scripts/sensitivity_probe/observer.cu) |

从论文项目根目录运行。代码读取项目中的十份 XLSB、Q0 时间映射、Q1–Q3 模型模块和冻结预测。计算使用 Windows 建模环境及 CUDA 版 PyTorch。新运行的结果分别写入 `Answer-Q2/scratch/sensitivity/run/`、`Answer-Q3/scratch/ablation/rerun_results/` 和 `Answer-Q3/scratch/probe/rerun_results/`。

```powershell
$py = if (Test-Path '.venv/Scripts/python.exe') { '.venv/Scripts/python.exe' } else { '../2026APMCM/.venv/Scripts/python.exe' }
$q3 = 'Sensitivity_Analysis/Answer-Q3/scripts'

& $py -B Sensitivity_Analysis/Answer-Q2/scripts/delay_sensitivity.py
& $py -B "$q3/sensitivity_ablation/run_ablation.py"

# 消融步骤已准备输入。单独运行探头实验时，先运行 sensitivity_ablation/prepare.py。
& $py -B "$q3/sensitivity_oof/build.py" outer-project
& $py -B "$q3/sensitivity_oof/build.py" baseline
& $py -B "$q3/sensitivity_oof/build.py" inner-project
& $py -B "$q3/sensitivity_oof/build.py" inner
& $py -B "$q3/sensitivity_probe/run_probe.py" --baseline
& $py -B "$q3/sensitivity_probe/run_probe.py" --stage initial
& $py -B "$q3/sensitivity_probe/run_probe.py" --stage expanded
```
