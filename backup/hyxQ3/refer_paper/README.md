# Q3 主方法参考文献索引（`src/Q3/hyxQ3/refer_paper/`）

本目录收录并分类整理了在 `APMCM2026` 调研与建模过程中出现、且**直接支撑当前 Q3 v2 主方法体系**（实时/滞后互补对齐、`Mode A` 74 维物理不变+因果火焰闪烁表征、`Q3-A-Main-HGB` 与按气体分选 `Hierarchical` MoE、`Mode B` 无炉座号立方 B 样条+两阶段热 OOF、`Mode C` 双模态延迟残差观测器与探头降频）的权威期刊文献（已严格排除因超算力预算被休眠淘汰的因果 1D-TCN 及行政硬分组等被否决方案文献）。

## 与当前 Q3 主方法的对应关系

| 文档 | 主题分类 | 对应 Q3 当前核心方法 / 模型 | 收录文献 |
|---|---|---|---|
| [01_bof_flame_spectrum_and_invariant_normalization.md](01_bof_flame_spectrum_and_invariant_normalization.md) | 炉口火焰实时可观性与物理不变光谱归一化 | Q3.1 实时/滞后互补关系、74 维无状态紫外去暗底 + 20 宽波段面积归一化 + 因果闪烁特征（`features_q3.py`） | Han et al. (2020); Barnes, Dhanoa & Lister (1989) |
| [02_jitl_similarity_moe_and_cross_heat_generalization.md](02_jitl_similarity_moe_and_cross_heat_generalization.md) | 即时学习在线相似度专家集成与跨炉域偏移泛化 | *Important note* 跨炉合并主方案：**`Hierarchical` 按气体在线相似度门控专家集成**与专家分歧度置信指标（`models_q3.py`, `training_q3.py`） | Fujiwara et al. (2009) |
| [03_soft_sensor_bias_observer_and_probe_downsampling.md](03_soft_sensor_bias_observer_and_probe_downsampling.md) | 工业软测量延迟偏差观测器与间歇探头降频维护 | **Mode C（`B+C` / `MoE+C` / `A+C`）** 按气体两参数指数延迟残差观测器与 `P = 0.5..120 s` 探头降频延寿仿真 | Kadlec, Gabrys & Strandt (2009) |
