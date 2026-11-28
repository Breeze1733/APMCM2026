# B 题第三问 · 转炉烟气实时预测

写论文从 [第三问建模交接报告](q3_handoff_report.md) 开始。报告给出最终模型、十炉实测误差、探头采样周期、跨炉组合和独立时滞检验。

| 要查的内容 | 入口 |
|---|---|
| 数据怎样配对、哪些行进入主表、哪些结论需要新炉验证 | [数据审计](q3_data_audit.md) · [符号表](planning/symbol_table.md) |
| 前人方法与本题的联系 | [文献笔记与 DOI](refer_paper/README.md) |
| 最终表格 | [预测误差](results/q3_final_metrics.csv) · [逐炉结果](results/q3_final_by_heat.csv) · [探头周期](results/q3_cadence.csv) · [跨炉组合](results/q3_cross_heat.csv) · [区间覆盖率](results/q3_coverage.csv) |
| 论文图件 | [figures/](figures/) |
| 复现与核验 | [运行入口](scripts/run_q3.py) · [依赖](requirements.txt) · [因果回放记录](results/validation/causal_audit.json) |

在仓库根目录执行下列命令。第一条从保存的最终预测重算论文图表。第二条从训练开始运行整套流程。

```powershell
python -B src/Q3/scripts/run_q3.py --evaluate-only
python -B src/Q3/scripts/run_q3.py --workers 4
```
