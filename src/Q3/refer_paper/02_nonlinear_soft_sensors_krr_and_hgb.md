# 非线性软测量学习器：RBF 核岭残差与直方图梯度提升树

> 对应 Q3 核心组件：[fusion_q3.py](../scripts/fusion_q3.py)（Mode B 两阶段折外残差学习：加权 RBF 核岭回归 vs 浅层强正则 HGB vs 线性岭）与 [spectrum_q3.py](../scripts/spectrum_q3.py)（Mode A 分气体学习器与损失函数选型：直方图梯度提升树 `L2 / L1 / log1p` 与 RBF 核岭）。

---

## 1. Saunders, C., Gammerman, A., & Vovk, V. (1998)

- **书目信息**：Saunders, C., Gammerman, A., & Vovk, V. (1998). *Ridge Regression Learning Algorithm in Dual Variables.* **Proceedings of the Fifteenth International Conference on Machine Learning (ICML 1998)**, 515–521.
- **核心机制**：
  - 将经典岭回归（Tikhonov 正则化）改写为对偶形式并引入核技巧，形成**核岭回归（Kernel Ridge Regression, KRR）**：在再生核希尔伯特空间中给出光滑非线性回归的闭式解析解，兼具强 $L_2$ 正则化抗过拟合能力与精确 Cholesky 求解的数值稳定性。
- **在 Q3 主方法中的映射与适配边界**：
  - 在 [fusion_q3.py](../scripts/fusion_q3.py)（`Kernel` 类）中实现了**每炉等权加权 RBF 核岭**（防止长炉压制稀疏炉附件 5），按中位欧氏距离自适应设带宽基准并在内层留炉上联合筛选核宽倍率、正则项 $\alpha$ 与收缩系数；
  - 实证表明，RBF 核岭是 Mode B **CO₂ 通道的核心突破引擎**：全部 10 个外层折均自动选中 RBF 核岭残差（见 [mode_b_selected.json](../results/models/mode_b_selected.json)），将关闭探头时的十炉 CO₂ MAE 压至 **`1.385 m³/s`**（接入 0.5 s 探头进一步降至 **`1.000 m³/s`**）；同时诚实记录窄核宽 RBF 在 CO 主吹段存在跨炉过拟合风险。
- **BibTeX**：
```bibtex
@inproceedings{saunders1998ridge,
  author    = {Saunders, Craig and Gammerman, Alexander and Vovk, Vladimir},
  title     = {Ridge Regression Learning Algorithm in Dual Variables},
  booktitle = {Proceedings of the Fifteenth International Conference on Machine Learning (ICML 1998)},
  year      = {1998},
  pages     = {515--521}
}
```

---

## 2. Friedman, J. H. (2001)

- **书目信息**：Friedman, J. H. (2001). *Greedy Function Approximation: A Gradient Boosting Machine.* **The Annals of Statistics**, 29(5), 1189–1232.
- **DOI**：[`10.1214/aos/1013203451`](https://doi.org/10.1214/aos/1013203451)
- **核心机制**：
  - 建立梯度提升机（Gradient Boosting Machine, GBM）框架：通过函数空间中的前向分步负梯度拟合，将浅层回归树组合成高精度非线性预测器，并天然支持任意可微或次可微损失函数（包括平方误差 $L_2$ 与抗重尾尖峰的绝对误差 $L_1$ / LAD）。
- **在 Q3 主方法中的映射与适配边界**：
  - 直接支撑 [spectrum_q3.py](../scripts/spectrum_q3.py) 中 Mode A 的分气体损失函数选型与 [fusion_q3.py](../scripts/fusion_q3.py) 中 Mode B 的浅层带符号残差树候选；
  - 在纯光谱 Mode A 下，内层留炉在 CO 通道上于 **9/10 外层折** 自动选择 **`L1`（`absolute_error`）损失** 配合大叶节点与大抽稀步长，直接对齐实测 MAE 评价指标并压制高幅值炉次波动，将纯光谱 CO MAE 降至 **`5.205 m³/s`**（最差 5% 尾部 MAE 降至 `16.472 m³/s`）。
- **BibTeX**：
```bibtex
@article{friedman2001greedy,
  author  = {Friedman, Jerome H.},
  title   = {Greedy Function Approximation: A Gradient Boosting Machine},
  journal = {The Annals of Statistics},
  year    = {2001},
  volume  = {29},
  number  = {5},
  pages   = {1189--1232},
  doi     = {10.1214/aos/1013203451}
}
```

---

## 3. Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017)

- **书目信息**：Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* **Advances in Neural Information Processing Systems 30 (NIPS 2017)**, 3146–3154.
- **核心机制**：
  - 推广基于特征直方图分箱（histogram-based binning）与叶子约束生长的高效梯度提升决策树实现（也是 `scikit-learn` 中 `HistGradientBoostingRegressor` 的核心算法基础），在大幅降低连续高维特征分裂搜索耗时的同时，借助有限分箱数（如 `max_bins=63`）与最小叶样本数形成隐式正则化。
- **在 Q3 主方法中的映射与适配边界**：
  - 支撑 Q3 在 10 个外层折 × 9 个内层折的密集嵌套留炉搜索中高效评估全部因果特征组合与正则超参（`max_bins=63`、`min_samples_leaf`、`l2_regularization`、训练抽稀步长），确保每炉等权加权训练在确定性单线程 CPU 下完整可复现，且在 [validation_q3.py](../scripts/validation_q3.py) 中将已拟合树结构直接导出为 Numba 逐帧前向函数完成 50 截点严格在线因果回放。
- **BibTeX**：
```bibtex
@inproceedings{ke2017lightgbm,
  author    = {Ke, Guolin and Meng, Qi and Finley, Thomas and Wang, Taifeng and Chen, Wei and Ma, Weidong and Ye, Qiwei and Liu, Tie-Yan},
  title     = {{LightGBM}: A Highly Efficient Gradient Boosting Decision Tree},
  booktitle = {Advances in Neural Information Processing Systems 30 (NIPS 2017)},
  year      = {2017},
  pages     = {3146--3154}
}
```
