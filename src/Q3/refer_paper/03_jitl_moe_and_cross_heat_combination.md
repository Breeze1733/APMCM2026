# 跨炉组合、即时学习（JITL）与无时钟自适应专家混合

> 对应 Q3 核心组件：[spectrum_q3.py](../scripts/spectrum_q3.py)（无时钟活跃期光学包络原型、因果 PCA 子空间距离与工况偏离度自适应加权 `Clockless MoE`，以及回应赛题 *Important note* 的八策略同口径跨炉对照 [q3_cross_heat.csv](../results/q3_cross_heat.csv)）。

---

## 1. Fujiwara, K., Kano, M., Hasebe, S., & Takinami, A. (2009)

- **书目信息**：Fujiwara, K., Kano, M., Hasebe, S., & Takinami, A. (2009). *Soft-sensor development using correlation-based just-in-time modeling.* **AIChE Journal**, 55(7), 1754–1765.
- **DOI**：[`10.1002/aic.11791`](https://doi.org/10.1002/aic.11791)
- **核心机制**：
  - 针对工业过程的非线性、多工况与慢变漂移，指出固定全局模型或按静态标签硬划分的局部模型难以适配边界批次；提出基于相关性的即时学习（Correlation-based JITL），在在线阶段依据当前样本状态动态度量与历史工况的相似度并赋予连续权重。
- **在 Q3 主方法中的映射与适配边界**：
  - 直接启发 Q3 废弃脆弱的行政炉组硬划分（`6B/6C` 分组在纯光谱下 MAE 高达 `2.301 / 10.125 m³/s`），改用**不依赖在线时钟的活跃期光学包络 + 因果 PCA 子空间距离**实时估计当前炉与各训练炉的相似度权重，将专家组合误差大幅压低至 `1.936 / 5.196 m³/s`（详见 [q3_cross_heat.csv](../results/q3_cross_heat.csv)）。
- **BibTeX**：
```bibtex
@article{fujiwara2009soft,
  author  = {Fujiwara, Koichi and Kano, Manabu and Hasebe, Shinji and Takinami, Akitoshi},
  title   = {Soft-sensor development using correlation-based just-in-time modeling},
  journal = {AIChE Journal},
  year    = {2009},
  volume  = {55},
  number  = {7},
  pages   = {1754--1765},
  doi     = {10.1002/aic.11791}
}
```

---

## 2. Jacobs, R. A., Jordan, M. I., Nowlan, S. J., & Hinton, G. E. (1991)

- **书目信息**：Jacobs, R. A., Jordan, M. I., Nowlan, S. J., & Hinton, G. E. (1991). *Adaptive Mixtures of Local Experts.* **Neural Computation**, 3(1), 79–87.
- **DOI**：[`10.1162/neco.1991.3.1.79`](https://doi.org/10.1162/neco.1991.3.1.79)
- **核心机制**：
  - 奠定专家混合（Mixture of Experts, MoE）架构基础：通过门控网络（gating network）以软最大（softmax）权重动态整合多个局部专家模型的输出，使不同专家专注于各自擅长的输入子空间，避免硬切换带来的不连续与高方差。
- **在 Q3 主方法中的映射与适配边界**：
  - 支撑 [spectrum_q3.py](../scripts/spectrum_q3.py) 中按气体独立门控的 `Clockless MoE`：以训练炉单炉模型为局部专家、以全局合并模型为低方差锚点，经温度缩放的 softmax 门控与混合权重 $\lambda_g$ 在线融合（$\lambda_g=0$ 时可平滑退回全局模型）。十炉留出实证显示，在高质量特征与强正则全局模型下，内层在 15/20 个折-气体组合上自动将 $\lambda_g$ 收缩至 0，从而如实揭示“全局合并（`1.906 / 5.205`）与自适应 MoE（`1.936 / 5.196`）各自占优且均远胜单炉异炉迁移（中位数 `3.252 / 14.791`）”。
- **BibTeX**：
```bibtex
@article{jacobs1991adaptive,
  author  = {Jacobs, Robert A. and Jordan, Michael I. and Nowlan, Steven J. and Hinton, Geoffrey E.},
  title   = {Adaptive Mixtures of Local Experts},
  journal = {Neural Computation},
  year    = {1991},
  volume  = {3},
  number  = {1},
  pages   = {79--87},
  doi     = {10.1162/neco.1991.3.1.79}
}
```

---

## 3. Kano, M., & Fujiwara, K. (2013)

- **书目信息**：Kano, M., & Fujiwara, K. (2013). *Virtual Sensing Technology in Process Industries: Trends and Challenges Revealed by Recent Industrial Applications.* **Journal of Chemical Engineering of Japan**, 46(1), 1–17.
- **DOI**：[`10.1252/jcej.12we167`](https://doi.org/10.1252/jcej.12we167)
- **核心机制**：
  - 基于大量真实工业装置案例（含钢铁与化工过程），系统比较局部建模、即时学习、集成学习与全局模型在面对原料波动、传感器漂移与样本稀疏时的权衡，强调**模型复杂度控制、异常样本屏蔽与持续维护**比单纯追求离线高拟合更决定现场成败。
- **在 Q3 主方法中的映射与适配边界**：
  - 呼应 Q3 对赛题 *Important note* 的实证回答：在仅 10 炉样本的跨炉外推中，折内光学 2 聚类（`2.109 / 6.038`）、行政分组（`2.301 / 10.125`）与等权 9 专家（`2.916 / 13.977`）均因有效训练覆盖变窄而劣于全局合并与带全局锚点的自适应 MoE，验证了“跨炉共享先验 + 低方差正则化”的工业软测量建模原则。
- **BibTeX**：
```bibtex
@article{kano2013virtual,
  author  = {Kano, Manabu and Fujiwara, Koichi},
  title   = {Virtual Sensing Technology in Process Industries: Trends and Challenges Revealed by Recent Industrial Applications},
  journal = {Journal of Chemical Engineering of Japan},
  year    = {2013},
  volume  = {46},
  number  = {1},
  pages   = {1--17},
  doi     = {10.1252/jcej.12we167}
}
```
