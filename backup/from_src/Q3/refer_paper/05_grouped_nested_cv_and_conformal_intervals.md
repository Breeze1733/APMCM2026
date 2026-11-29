# 分组嵌套留炉验证与留炉经验预测区间

> 对应 Q3 核心组件：[fusion_q3.py](../scripts/fusion_q3.py) 与 [spectrum_q3.py](../scripts/spectrum_q3.py)（外层 10 折整炉留出 + 内层 8 训 1 验严格防泄漏选型）、[validation_q3.py](../scripts/validation_q3.py)（50 截点在线因果审计与名义 90% 留炉经验预测区间）以及 [q3_data_audit.md](../q3_data_audit.md) 的验证边界陈述。

---

## 1. Varma, S., & Simon, R. (2006)

- **书目信息**：Varma, S., & Simon, R. (2006). *Bias in error estimation when using cross-validation for model selection.* **BMC Bioinformatics**, 7, Article 91.
- **DOI**：[`10.1186/1471-2105-7-91`](https://doi.org/10.1186/1471-2105-7-91)
- **核心机制**：
  - 证明若在同一层交叉验证上同时做超参数/特征/模型选择与泛化误差汇报，会产生严重的乐观选择偏差；提出必须使用**嵌套交叉验证（Nested Cross-Validation）**，将所有选型动作严格封闭在外层训练折内部的内层循环中，使外层留出折仅用于无偏报告。
- **在 Q3 主方法中的映射与适配边界**：
  - 严格贯穿 `src/Q3/` 全套训练流程：每个外层留出炉 $h \in \{1,\dots,10\}$ 的特征筛选、学习器与损失选型、RBF 核宽/正则、收缩与门控权重、观测器家族与参数均只在其 9 个训练炉的 8 训 1 验内层中按实测 MAE 选定（180 个内层切分均经 [parity_check.json](../results/models/parity_check.json) 核验无留出炉混入）；同时在 [q3_data_audit.md](../q3_data_audit.md) 中诚实披露“部分高层设计路线迭代发生在团队审阅十炉结果之后，因此外推保证仍需新炉次前瞻检验”。
- **BibTeX**：
```bibtex
@article{varma2006bias,
  author  = {Varma, Sudhir and Simon, Richard},
  title   = {Bias in error estimation when using cross-validation for model selection},
  journal = {BMC Bioinformatics},
  year    = {2006},
  volume  = {7},
  pages   = {91},
  doi     = {10.1186/1471-2105-7-91}
}
```

---

## 2. Roberts, D. R., Bahn, V., Ciuti, S., Boyce, M. S., Elith, J., Guillera-Arroita, G., Hauenstein, S., Lahoz-Monfort, J. J., Schröder, B., Thuiller, W., Warton, D. I., Wintle, B. A., Hartig, F., & Dormann, C. F. (2017)

- **书目信息**：Roberts, D. R., Bahn, V., Ciuti, S., et al. (2017). *Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure.* **Ecography**, 40(8), 913–929.
- **DOI**：[`10.1111/ecog.02881`](https://doi.org/10.1111/ecog.02881)
- **核心机制**：
  - 指出对存在时间自相关与层级分组结构的数据采用随机切分交叉验证，会让模型通过插值相邻时刻轻易作弊，严重低估对新批次/新群组的真实预测误差；必须采用与依赖结构匹配的**整块/整组留出交叉验证（Block / Leave-Group-Out CV）**。
- **在 Q3 主方法中的映射与适配边界**：
  - 直接支撑第三问的**十折整炉留出（Leave-One-Heat-Out, LOHO）**验证协议与炉次等权汇总：每一折将整炉（所有时刻、光谱、耗氧与烟气）完整留出，连同 Q1 因果投影器与 Q2 输运参数均按该外层留出折冻结，杜绝炉内时间自相关造成的虚高指标。
- **BibTeX**：
```bibtex
@article{roberts2017cross,
  author  = {Roberts, David R. and Bahn, Volker and Ciuti, Simone and Boyce, Mark S. and Elith, Jane and Guillera-Arroita, Gurutzeta and Hauenstein, Severin and Lahoz-Monfort, Jos{\'e} J. and Schr{\"o}der, Boris and Thuiller, Wilfried and Warton, David I. and Wintle, Brendan A. and Hartig, Florian and Dormann, Carsten F.},
  title   = {Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure},
  journal = {Ecography},
  year    = {2017},
  volume  = {40},
  number  = {8},
  pages   = {913--929},
  doi     = {10.1111/ecog.02881}
}
```

---

## 3. Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., & Wasserman, L. (2018)

- **书目信息**：Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., & Wasserman, L. (2018). *Distribution-Free Predictive Inference for Regression.* **Journal of the American Statistical Association**, 113(523), 1094–1111.
- **DOI**：[`10.1080/01621459.2017.1307116`](https://doi.org/10.1080/01621459.2017.1307116)
- **核心机制**：
  - 建立适用于任意回归学习器的无分布共形/折外残差预测区间框架（含分裂共形与留一/折外残差校准）：利用校准样本的绝对残差分位数 $q_{1-\alpha}$ 直接围绕点预测构造区间 $[\hat y - q_{1-\alpha}, \hat y + q_{1-\alpha}]$，无需对误差分布作高斯或线性模型正确性假设。
- **在 Q3 主方法中的映射与适配边界**：
  - 支撑 [validation_q3.py](../scripts/validation_q3.py) 中的 `empirical_q90` 与 `band`：在每个外层折内部使用 9 个训练炉的嵌套留炉 OOF 绝对残差按每炉等权（$1/9$）经验分布计算名义 90% 分位数，并在留出炉上结合非负截断构造 $[\max(0, \hat y - q_{0.90}), \hat y + q_{0.90}]$，得到十炉实测覆盖率 `88.1%–92.3%`（见 [q3_coverage.csv](../results/q3_coverage.csv) 与 [fig_q3_coverage.png](../figures/fig_q3_coverage.png)）。
- **BibTeX**：
```bibtex
@article{lei2018distribution,
  author  = {Lei, Jing and G'Sell, Max and Rinaldo, Alessandro and Tibshirani, Ryan J. and Wasserman, Larry},
  title   = {Distribution-Free Predictive Inference for Regression},
  journal = {Journal of the American Statistical Association},
  year    = {2018},
  volume  = {113},
  number  = {523},
  pages   = {1094--1111},
  doi     = {10.1080/01621459.2017.1307116}
}
```

---

## 4. Barber, R. F., Candès, E. J., Ramdas, A., & Tibshirani, R. J. (2023)

- **书目信息**：Barber, R. F., Candès, E. J., Ramdas, A., & Tibshirani, R. J. (2023). *Conformal Prediction Beyond Exchangeability.* **The Annals of Statistics**, 51(2), 816–845.
- **DOI**：[`10.1214/23-AOS2276`](https://doi.org/10.1214/23-AOS2276)
- **核心机制**：
  - 深入分析时间序列相关与分布漂移破坏标准可交换性（exchangeability）假设时，共形预测覆盖率可能偏离名义水平 $1-\alpha$ 的理论边界，并引入加权分位数以量化和缓解非交换场景下的覆盖缺口。
- **在 Q3 主方法中的映射与适配边界**：
  - 直接解释 Q3 留炉预测带的实证表现与理论边界：由于单炉内 0.5 s 采样高度时间自相关且不同炉次间存在域偏移（尤其是最暗炉附件 1，其各工况实测覆盖率仅 `48.4%–79.7%`），我们的 90% 区间在文中严格称为**“名义 90% 留炉经验预测区间”**而非声称具有逐炉有限样本精确覆盖保证，并与十炉实测覆盖率、最差炉覆盖率一并透明披露。
- **BibTeX**：
```bibtex
@article{barber2023conformal,
  author  = {Barber, Rina Foygel and Cand{\`e}s, Emmanuel J. and Ramdas, Aaditya and Tibshirani, Ryan J.},
  title   = {Conformal Prediction Beyond Exchangeability},
  journal = {The Annals of Statistics},
  year    = {2023},
  volume  = {51},
  number  = {2},
  pages   = {816--845},
  doi     = {10.1214/23-AOS2276}
}
```
