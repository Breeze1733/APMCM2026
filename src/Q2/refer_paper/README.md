# Q2 主方法参考文献索引（`src/Q2/refer_paper/`）

本目录收录并分类整理了在 `APMCM2026` 调研与建模过程中出现、且**直接支撑当前 Q2 融合版主方法体系**（非负区间积分样条 **`R1`** 与 PAVA+PCHIP 基线 **`R2`**、三阶段冶金机理、以及开放边界去耦物理活塞流动态时延 **`D1_plug`**）的权威文献（已严格排除旧版 `6–65 s` 限制模型、对阶跃过平滑的 Huber IRLS、休眠炉役分组 `D3_fallback_group` 等被淘汰或未晋升路线的参考资料）。

## 与当前 Q2 主方法的对应关系

| 文档 | 主题分类 | 对应 Q2 当前核心方法 / 模型 | 收录文献与物理基础 |
|---|---|---|---|
| [01_monotone_and_nonnegative_spline_reconstruction.md](01_monotone_and_nonnegative_spline_reconstruction.md) | 单调保形与非负区间积分样条 | 主重构模型 **`R1`**（非负三次 B-样条原函数区间积分直接拟合与微积分闭合）及基线 **`R2`**（PAVA + PCHIP） | Ramsay (1988); Fritsch & Carlson (1980) |
| [02_bof_decarburization_and_plugflow_delay.md](02_bof_decarburization_and_plugflow_delay.md) | 转炉脱碳三阶段机理与变流活塞流滞后 | 三阶段 `PCR` / 碳氧比演化、开放边界去耦活塞流 **`D1_plug`**（$\tau_0 + V_{\text{eff}}$ + FOPDT 一阶混合滤波） | Han et al. (2020); 变流量活塞流与 FOPDT 物理守恒模型 |
