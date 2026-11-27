# 非均匀惩罚 B-样条、加权稀疏平滑与二维张量积样条基础

> 对应 Q1 核心组件：[reconstruct.py](../scripts/reconstruct.py) 中的 `SplineAxis` 全分辨率非均匀三次 B-样条、稀疏二阶差分惩罚（P-spline）、带权缺失插补、以及基线 `Route A`（`Hampel-2DBSpline`）二维张量积连续表达。

---

## 1. Eilers, P. H. C., & Marx, B. D. (1996)

- **书目信息**：Eilers, P. H. C., & Marx, B. D. (1996). *Flexible smoothing with B-splines and penalties.* **Statistical Science**, 11(2), 89–121.
- **DOI**：`10.1214/ss/1038425655`
- **核心机制**：
  - 提出经典的 **P-样条（Penalized B-splines）** 理论：使用高密度节点三次 B-样条基 $\mathbf{B}$ 结合相邻样条系数的离散差分粗糙度惩罚 $\lambda \|\mathbf{D}_d \boldsymbol{\alpha}\|_2^2$，在保证 $C^2$ 连续性的同时避免复杂非凸节点位置寻优。
- **在 Q1 主方法中的映射与适配边界**：
  - 直接支撑 `Route B`（`RFLR-BSpline`）的波长空间模态基 $\hat{v}_m(\lambda)$ 与 `Route A` 的双轴平滑惩罚构造：针对 `6B`/`6C` 色散步长 $\Delta\lambda_j \in [0.285, 0.377]\text{ nm}$ 非均匀递增的特点，`SplineAxis` 在真实非均匀 $\lambda_j$ 节点上通过 Greville 横坐标间距对二阶差分算子 $\mathbf{D}_2$ 进行局部尺度加权，并以留出干净点交叉验证优选轻量惩罚系数（$\eta_\lambda=0.03, \lambda_t=0.0001$）。
- **建议 BibTeX**：
```bibtex
@article{eilers1996flexible,
  author  = {Eilers, Paul H. C. and Marx, Brian D.},
  title   = {Flexible smoothing with {B}-splines and penalties},
  journal = {Statistical Science},
  year    = {1996},
  volume  = {11},
  number  = {2},
  pages   = {89--121},
  doi     = {10.1214/ss/1038425655}
}
```

---

## 2. Eilers, P. H. C. (2003)

- **书目信息**：Eilers, P. H. C. (2003). *A Perfect Smoother.* **Analytical Chemistry**, 75(14), 3631–3636.
- **DOI**：`10.1021/ac034173t`
- **核心机制**：
  - 将 Whittaker 稀疏惩罚最小二乘法系统引入分析化学光谱处理：通过加权观测矩阵 $\mathbf{W}$（缺失点/异常点权重置零或降权）与稀疏带状差分惩罚矩阵求解 $(\mathbf{W} + \lambda \mathbf{D}^\top \mathbf{D})\mathbf{z} = \mathbf{W}\mathbf{y}$，实现自动缺失插补、边界保形与高速交叉验证，同时避免 Savitzky–Golay 卷积窗在边界与缺失区失效的固有缺陷。
- **在 Q1 主方法中的映射与适配边界**：
  - 为 `Route B` 掩码加权最小二乘求解（对 `SATURATION`、`HOT_PRIMARY col 118 / 1412`、`PIXEL_OUTLIER` 置零或降权并由 IRLS 迭代更新）及端到端快速留出验证提供核心稀疏数值框架。
- **建议 BibTeX**：
```bibtex
@article{eilers2003perfect,
  author  = {Eilers, Paul H. C.},
  title   = {A Perfect Smoother},
  journal = {Analytical Chemistry},
  year    = {2003},
  volume  = {75},
  number  = {14},
  pages   = {3631--3636},
  doi     = {10.1021/ac034173t}
}
```

---

## 3. Currie, I. D., Durbán, M., & Eilers, P. H. C. (2006)

- **书目信息**：Currie, I. D., Durbán, M., & Eilers, P. H. C. (2006). *Generalized linear array models with applications to multidimensional smoothing.* **Journal of the Royal Statistical Society: Series B (Statistical Methodology)**, 68(2), 259–280.
- **DOI**：`10.1111/j.1467-9868.2006.00543.x`
- **核心机制**：
  - 建立二维及多维网格平滑的广义线性数组模型（GLAM）与**各向异性张量积 P-样条**框架 $\mathbf{Z} = \mathbf{B}_t \mathbf{C}_{2\text{D}} \mathbf{B}_\lambda^\top$，分别对时间轴与波长轴施加独立惩罚参数 $(\eta_t, \eta_\lambda)$，并以 Kronecker 数组代数加速大型二维平滑计算。
- **在 Q1 主方法中的映射与适配边界**：
  - 支撑 Q1 可运行全秩基线 **`Route A`（`Hampel-2DBSpline`）** 的二维张量积三次 B-样条曲面表达与各向异性 $(\eta_t, \eta_\lambda)$ 独立调节；同时在 `Route B`（可分离低秩连续样条）中延续“时间轴与波长轴各向异性正则分离”的设计原则（主交付坚持全 2047 波长分辨率，不使用会削平 K 双峰的粗糙降采样节点）。
- **建议 BibTeX**：
```bibtex
@article{currie2006generalized,
  author  = {Currie, Iain D. and Durb{\'a}n, Mar{\'i}a and Eilers, Paul H. C.},
  title   = {Generalized linear array models with applications to multidimensional smoothing},
  journal = {Journal of the Royal Statistical Society: Series B (Statistical Methodology)},
  year    = {2006},
  volume  = {68},
  number  = {2},
  pages   = {259--280},
  doi     = {10.1111/j.1467-9868.2006.00543.x}
}
```
