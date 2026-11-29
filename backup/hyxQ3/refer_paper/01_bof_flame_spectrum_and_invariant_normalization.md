# 炉口火焰实时可观性与单帧物理不变归一化

> 对应 Q3 核心组件：[complementarity_q3.py](../scripts/complementarity_q3.py) 中的实时/滞后互补对齐分析（Q3.1）与 [features_q3.py](../scripts/features_q3.py) 中的 74 维严格因果物理不变+火焰闪烁光谱表征。

---

## 1. Han, Y., Zhang, C.-J., Wang, L., & Zhang, Y.-C. (2020)

- **书目信息**：Han, Y., Zhang, C.-J., Wang, L., & Zhang, Y.-C. (2020). *Industrial IoT for Intelligent Steelmaking With Converter Mouth Flame Spectrum Information Processed by Deep Learning.* **IEEE Transactions on Industrial Informatics**, 16(4), 2640–2650.
- **DOI**：`10.1109/TII.2019.2948100`
- **核心机制**：
  - 阐明 Ocean Optics **USB4000** 采集的转炉炉口火焰光谱通过宽波段辐射包络、双色辐射分布与多尺度时序特征，能够**近零时延地实时反映炉内熔池脱碳与二次燃烧化学状态**。
  - 确立“炉口火焰光谱反映实时炉内反应 vs 烟道气分析仪存在管道输运滞后”的物理互补机制。
- **在 Q3 主方法中的映射与适配边界**：
  - 直接支撑 Q3.1 互补性论证：经 Q2 折内冻结精确积分逆映射 $j(d)$ 对齐后，火焰能量与烟气 20 s 局部增量相关从未对齐的 `-0.0082 / +0.0170` 跃升至 **`+0.0773 / +0.0345`**、互信息跃升 **`+75.1% / +76.4%`**；
  - 启发在 `features_q3.py` 中构建多尺度因果 EWMA 趋势（`12 / 50 / 160` 帧）及 v2 新增的 **8 维因果火焰闪烁标准差**（`10 / 40` 接收帧半衰期，量化炉口湍流波动与沸腾强度，净增 Mode A `CO₂ R² +0.108`）。
- **建议 BibTeX**：
```bibtex
@article{han2020industrial,
  author  = {Han, Yang and Zhang, Cai-Jun and Wang, Lu and Zhang, Yan-Chao},
  title   = {Industrial {IoT} for Intelligent Steelmaking With Converter Mouth Flame Spectrum Information Processed by Deep Learning},
  journal = {IEEE Transactions on Industrial Informatics},
  year    = {2020},
  volume  = {16},
  number  = {4},
  pages   = {2640--2650},
  doi     = {10.1109/TII.2019.2948100}
}
```

---

## 2. Barnes, R. J., Dhanoa, M. S., & Lister, S. J. (1989)

- **书目信息**：Barnes, R. J., Dhanoa, M. S., & Lister, S. J. (1989). *Standard Normal Variate Transformation and De-Trending of Near-Infrared Diffuse Reflectance Spectra.* **Applied Spectroscopy**, 43(5), 772–777.
- **DOI**：`10.1366/0003702894202201`
- **核心机制**：
  - 提出经典的**标准正态变量变换（Standard Normal Variate, SNV）**与去趋势预处理：完全在**单帧光谱内部无状态执行**，消除跨样本的乘性光强缩放、颗粒散射及加性基线漂移，使不同采集条件下的相对谱形具备直接可比性，且天然避免任何跨样本或未来数据泄漏。
- **在 Q3 主方法中的映射与适配边界**：
  - 针对审计发现的双光谱仪电子暗底跳变（`6B≈508–542` vs `6C≈653–725`）、`6B/6C` 约 `~1 nm` 峰漂、`1.6–2×` 光强量级偏移及最暗炉 **Att 1（`6B03205`）** 域偏移，`features_q3.py` 采纳无状态单帧物理归一化思想：
    1. 以 $345\text{–}395\text{ nm}$ 紫外暗区单帧中位数扣除电子暗底 $I_{\text{dark}}(k)$；
    2. 在公共波长域 $\Omega_{\text{common}}$ 上构造 20 个 `30 nm` 宽波段面积归一化相对谱形 $\tilde{b}_{k,m}$（$\sum_m \tilde{b}_{k,m}=1$）、双色对数比与宽窗 Na/K 突出度，做到**完全无状态、单帧因果零泄漏**并抗丢行/峰漂。
- **建议 BibTeX**：
```bibtex
@article{barnes1989standard,
  author  = {Barnes, R. J. and Dhanoa, M. S. and Lister, S. J.},
  title   = {Standard Normal Variate Transformation and De-Trending of Near-Infrared Diffuse Reflectance Spectra},
  journal = {Applied Spectroscopy},
  year    = {1989},
  volume  = {43},
  number  = {5},
  pages   = {772--777},
  doi     = {10.1366/0003702894202201}
}
```
