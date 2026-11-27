# Q1 主方法参考文献索引（`src/Q1/refer_paper/`）

本目录收录并分类整理了在 `APMCM2026` 调研与建模过程中出现、且**直接支撑当前 Q1 主方法体系**（主候选 **`Route B: RFLR-BSpline` v2.1** 与可运行基线 **`Route A: Hampel-2DBSpline`**）的权威文献与仪器技术手册（已严格排除等距 DCT-PLS、粗糙降采样 GLAM `M3`、全域 SG 滤波等被淘汰路线的参考资料）。

## 与当前 Q1 主方法的对应关系

| 文档 | 主题分类 | 对应 Q1 当前核心方法 / 约束 | 收录文献 |
|---|---|---|---|
| [01_bof_flame_spectroscopy_and_usb4000.md](01_bof_flame_spectroscopy_and_usb4000.md) | 转炉炉口火焰光谱物理与硬件口径 | 波长标定差异、Na/K 窄谱线保真、`65535` 16 位饱和截断、边缘重复像元与原始计数口径（`A-G2`） | Han et al. (2020); Ocean Optics USB4000 Manual (2016) |
| [02_penalized_bsplines_and_2d_smoothing.md](02_penalized_bsplines_and_2d_smoothing.md) | 非均匀惩罚 B-样条与二维平滑基础 | `Route B` 全分辨率非均匀波长三次 P-样条 $\hat{v}_m(\lambda)$、带权稀疏插补、及 `Route A` 2D 张量积样条基线 | Eilers & Marx (1996); Eilers (2003); Currie et al. (2006) |
| [03_spectral_despiking_and_outlier_detection.md](03_spectral_despiking_and_outlier_detection.md) | 光谱尖峰差分中位检测基线 | Tier-2 孤立尖峰/局部坏块检测与保护性 Hampel 基线思路 | Whitaker & Hayes (2018) |
