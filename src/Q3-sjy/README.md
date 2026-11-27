# 第三问｜提前预测烟气仪读数

在十折留一整炉回放中，用当前光谱和耗氧信息预测时延后的 CO₂、CO 仪表流量。两种气体均由仅耗氧 O 排名第一，十炉等权实测 MAE 分别为 **1.670、4.456 m³/s**。方案 A 的主展示模型 SO（光谱加耗氧）为 1.713、4.598 m³/s。删去任一炉，加入光谱的平均增益仍为负。结论适用于 Q0 重建接收时钟上的 12,497 次可评发出。[第三问实验报告](第三问实验报告.pdf) · [评价指标与可视化方案](第三问评价指标与可视化方案.md)

## 复现

使用队伍提交 `8c826cd` 的 `Data/` 和 `src/Q0`、`src/Q1`、`src/Q2`，将本目录放在队伍仓库根目录或 `src/` 下（如 `src/Q3-sjy`）。其他布局可用 `APMCM_UPSTREAM_ROOT` 指定上游仓库根目录。已验证环境为 Windows x64、Python 3.14.6、CPU。以下命令在本目录执行。

```bash
python -m pip install -r requirements.txt
python src/run_q3.py --step targets
python src/run_q3.py --step evaluate
```

首次评价需要 `targets` 建立时标缓存；以后只需 `evaluate`。从原始数据重跑锁定模型时，在 `targets` 后依次运行同一入口的 `features`、`prefix-check`、`models`、`final`、`plots` 步骤。事后探索另用 `explore`。

| 位置 | 用途 |
|---|---|
| `src/` | 八个正式模块，统一入口为 [run_q3.py](src/run_q3.py) |
| `results/` | [逐次预测](results/q3_predictions_loho.csv)、[逐炉主表](results/q3_table1.csv)、[排名与最差炉](results/q3_eval_summary.csv)、[配对与删炉](results/q3_eval_pairs.csv)、[覆盖与时标](results/q3_eval_coverage_timing.csv)、[同样本标签比较](results/q3_eval_label_comparison.csv)、残差分位数、选定 α 与最终模型 |
| `results/exploratory/` | 报告引用的 [E1–E3 汇总](results/exploratory/explore_summary.json) |
| `figures/` | 报告的五张 PDF 原图，依次为预测时窗、十炉轨迹、配对增益、残差分布、覆盖与时标 |
