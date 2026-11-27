# Q0 主方法参考文献索引（`src/Q0/refer_paper/`）

本目录收录并分类整理了在 `APMCM2026` 调研与建模过程中出现、且**直接支撑当前 Q0 主方法体系**的权威期刊文献（已严格排除迭代验证中被淘汰路线与无关探索文献）。

## 与当前 Q0 主方法的对应关系

| 文档 | 主题分类 | 对应 Q0 当前核心方法 / 边界 | 收录文献 |
|---|---|---|---|
| [01_indicator_variable_synchronization.md](01_indicator_variable_synchronization.md) | 指示变量同步学派（IVS） | 情景 I 运行主时钟 `P0_IVS_Clock`（含混叠/可辨识性审计）与零 DP 对照 `O2_Template_Inv` | Nomikos & MacGregor (1994); Ündey & Çinar (2002); Ündey et al. (2003) |
| [02_dtw_and_cow_elastic_alignment.md](02_dtw_and_cow_elastic_alignment.md) | 批处理/转炉 DTW 与分段线性规整（COW） | 情景 I 弹性对照 `O2_Only_DTW`、非对称大步幅斜率惩罚、情景 II 阶段非均匀采样主选 `P2a_COW` | Kassidas et al. (1998); Gu et al. (2021); Tomasi et al. (2004) |
| [03_multiblock_asynchronism_and_causal_boundary.md](03_multiblock_asynchronism_and_causal_boundary.md) | 多块异步规整与在线/离线因果隔离 | 情景 II 跨模态双块互证 `P2b_Blind` 与 `offline_only: true` Q0→Q3 因果红线 | González-Martínez et al. (2014); González-Martínez et al. (2011) |
