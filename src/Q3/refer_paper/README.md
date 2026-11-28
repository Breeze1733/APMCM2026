# 第三问主方法参考文献索引（`src/Q3/refer_paper/`）

本目录按第三问实际落地的技术链路，收录并分类整理了直接支撑当前 `src/Q3/` 主方法体系的 **17 篇同行评审文献**（涵盖转炉炉口火焰光谱传感与物理不变归一化、非线性核岭与梯度提升软测量、跨炉即时学习与专家混合、延迟多速率偏差观测器、以及分组嵌套留炉验证与非交换共形区间）。每篇文献均核验了书目信息与 DOI，并标注其与当前脚本、模型假设及实证边界的对应关系。

## 专题目录与 Q3 模块映射

| 文档 | 主题分类 | 对应 Q3 核心脚本与实证模块 | 收录文献 |
| :--- | :--- | :--- | :--- |
| [01_bof_flame_spectrum_and_invariant_normalization.md](01_bof_flame_spectrum_and_invariant_normalization.md) | 炉口火焰光谱传感、物理不变预处理与因果特征 | `features_q3.py`（74 维单帧无状态归一化与多尺度因果特征）、`spectrum_q3.py`（因果去尖刺/差分与 Q1 折内投影筛查）、独立时滞检验边界 | Han et al. (2020); Zhou, Zhao & Chen (2019); Barnes, Dhanoa & Lister (1989); Davies & Gather (1993) |
| [02_nonlinear_soft_sensors_krr_and_hgb.md](02_nonlinear_soft_sensors_krr_and_hgb.md) | 非线性软测量学习器：RBF 核岭残差与梯度提升树 | `fusion_q3.py`（Mode B 加权 RBF 核岭残差，CO₂ 十折全选）、`spectrum_q3.py`（Mode A 直方图梯度提升树与 L1 鲁棒目标，CO 九折获选） | Saunders, Gammerman & Vovk (1998); Friedman (2001); Ke et al. (2017) |
| [03_jitl_moe_and_cross_heat_combination.md](03_jitl_moe_and_cross_heat_combination.md) | 跨炉组合、即时学习与无时钟专家混合 | `spectrum_q3.py`（无时钟光学包络与因果 PCA 偏离度自适应专家混合 `Clockless MoE`、全局合并与八策略跨炉对比 `q3_cross_heat.csv`） | Fujiwara et al. (2009); Jacobs et al. (1991); Kano & Fujiwara (2013) |
| [04_delayed_multirate_bias_observer_and_maintenance.md](04_delayed_multirate_bias_observer_and_maintenance.md) | 延迟多速率烟气反馈观测器与探头降频维护 | `common_q3.py`、`observer_q3.py`（指数偏差与 OU-Kalman 延迟残差观测器、起吹平滑缩放、`B+C` / `A+C` / `MoE+C` 与 `q3_cadence.csv` 周期权衡） | Kadlec, Gabrys & Strandt (2009); Kadlec, Grbić & Gabrys (2011); Gopalakrishnan, Kaisare & Narasimhan (2011) |
| [05_grouped_nested_cv_and_conformal_intervals.md](05_grouped_nested_cv_and_conformal_intervals.md) | 分组嵌套留炉验证与留炉经验预测区间 | `fusion_q3.py`、`spectrum_q3.py`（外层 10 折整炉留出 + 内层 8 训 1 验选型）、`validation_q3.py`（50 截点在线因果审计与名义 90% 留炉经验区间 `q3_coverage.csv`） | Varma & Simon (2006); Roberts et al. (2017); Lei et al. (2018); Barber et al. (2023) |

> 配合阅读：[第三问建模交接报告](../q3_handoff_report.md) · [数据审计与验证边界](../q3_data_audit.md) · [符号表](../planning/symbol_table.md)
