# 炉口火焰光谱传感、物理不变预处理与因果特征

> 对应 Q3 核心组件：[features_q3.py](../scripts/features_q3.py)（74 维单帧无状态物理归一化、宽波段相对谱形与因果多尺度/闪烁统计）、[spectrum_q3.py](../scripts/spectrum_q3.py)（因果 7 帧滚动中位数+MAD 去尖刺、向后差分与折内 Q1 投影特征筛查）以及 [q3_handoff_report.md](../q3_handoff_report.md) 中的独立时滞检验边界。

---

## 1. Han, Y., Zhang, C.-J., Wang, L., & Zhang, Y.-C. (2020)

- **书目信息**：Han, Y., Zhang, C.-J., Wang, L., & Zhang, Y.-C. (2020). *Industrial IoT for Intelligent Steelmaking With Converter Mouth Flame Spectrum Information Processed by Deep Learning.* **IEEE Transactions on Industrial Informatics**, 16(4), 2640–2650.
- **DOI**：[`10.1109/TII.2019.2948100`](https://doi.org/10.1109/TII.2019.2948100)
- **核心机制**：
  - 阐明转炉炉口火焰光谱通过宽波段辐射包络、特征发射谱线与多尺度动态特征，能够近实时反映炉内熔池脱碳与二次燃烧状态，是烟道气分析仪的重要无接触互补传感来源。
- **在 Q3 主方法中的映射与适配边界**：
  - 支撑将当前帧与历史炉口光谱作为实时输入（`Mode A` / `Mode B`），并在 [features_q3.py](../scripts/features_q3.py) 中提取宽波段能量、色温比、Na/K 谱线突出度、多尺度因果指数平滑及因果火焰闪烁波动量；
  - 本题同步做了严格边界检验：在 24 组光谱摘要与烟气的独立跨炉错配时滞扫描中，单凭光谱摘要支持稳定领先量的证据较弱，因此到达时刻 $d_h(s)$ 明确由 Q2 的折内冻结输运模型提供（见 [fig_q3_spectral_lag_check.png](../figures/fig_q3_spectral_lag_check.png)）。
- **BibTeX**：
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

## 2. Zhou, M., Zhao, Q., & Chen, Y. (2019)

- **书目信息**：Zhou, M., Zhao, Q., & Chen, Y. (2019). *Endpoint prediction of BOF by flame spectrum and furnace mouth image based on fuzzy support vector machine.* **Optik**, 178, 575–581.
- **DOI**：[`10.1016/j.ijleo.2018.10.041`](https://doi.org/10.1016/j.ijleo.2018.10.041)
- **核心机制**：
  - 针对转炉炼钢现场高温粉尘、炉渣喷溅与多工况波动导致的光谱噪声问题，结合炉口火焰光谱辐射特征与核/间隔类非线性回归方法实现吹炼过程监测与终点预测，强调多源信息融合与抗异常样本加权的重要性。
- **在 Q3 主方法中的映射与适配边界**：
  - 佐证“单一光学特征易受炉口烟尘与工况波动干扰，融合过程耗氧量与非线性核映射可显著提升稳健性”的工程规律；在 Q3 中体现为关闭探头时从纯光谱 `Mode A`（CO₂ / CO MAE `1.906 / 5.205 m³/s`）过渡到光谱+耗氧融合 `Mode B`（`1.385 / 4.559 m³/s`）。
- **BibTeX**：
```bibtex
@article{zhou2019endpoint,
  author  = {Zhou, Muchun and Zhao, Qi and Chen, Yanru},
  title   = {Endpoint prediction of {BOF} by flame spectrum and furnace mouth image based on fuzzy support vector machine},
  journal = {Optik},
  year    = {2019},
  volume  = {178},
  pages   = {575--581},
  doi     = {10.1016/j.ijleo.2018.10.041}
}
```

---

## 3. Barnes, R. J., Dhanoa, M. S., & Lister, S. J. (1989)

- **书目信息**：Barnes, R. J., Dhanoa, M. S., & Lister, S. J. (1989). *Standard Normal Variate Transformation and De-Trending of Near-Infrared Diffuse Reflectance Spectra.* **Applied Spectroscopy**, 43(5), 772–777.
- **DOI**：[`10.1366/0003702894202201`](https://doi.org/10.1366/0003702894202201)
- **核心机制**：
  - 提出经典的标准正态变量变换（SNV）与去趋势预处理：完全在**单条光谱内部无状态执行**，消除跨样品的乘性光强缩放与加性基线漂移，使不同采集条件下的谱形可直接比较，且天然不引入跨样本或未来信息泄漏。
- **在 Q3 主方法中的映射与适配边界**：
  - 针对本题 `6B` 与 `6C` 两套光谱仪在电子暗底、标定波长域（公共域 `340.535–1023.303 nm`）与总辐射量级上的跨炉偏移，[features_q3.py](../scripts/features_q3.py) 借鉴其单帧无状态归一化思想：先扣紫外暗区中位数基线，再以公共波长域宽波段面积归一化提取相对谱形、双色对数比与 Na/K 突出度（注：具体实现为暗区扣底加波段面积归一化，而非直接套用原论文的整谱均值/标准差 SNV）。
- **BibTeX**：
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

---

## 4. Davies, L., & Gather, U. (1993)

- **书目信息**：Davies, L., & Gather, U. (1993). *The Identification of Multiple Outliers.* **Journal of the American Statistical Association**, 88(423), 782–792.
- **DOI**：[`10.1080/01621459.1993.10476339`](https://doi.org/10.1080/01621459.1993.10476339)
- **核心机制**：
  - 系统研究基于中位数与绝对中位差（MAD，正态一致性系数 `1.4826`）的高崩溃点稳健异常识别（Hampel 标识器），在存在连续或成簇尖峰污染时避免均值/标准差被异常值掩蔽（masking）。
- **在 Q3 主方法中的映射与适配边界**：
  - 在 [spectrum_q3.py](../scripts/spectrum_q3.py)（`despike_stream`、`clean_native_batch`）与 [validation_q3.py](../scripts/validation_q3.py) 的在线逐步回放中，将其严格改写为**仅看过去 7 帧的因果中位数 + 5×MAD 去尖刺**并与 `>= 65535` 饱和通道屏蔽联合作为内层留炉候选特征组进行检验，保证异常清洗零未来泄漏且去留完全服从训练折内层实测 MAE 证据。
- **BibTeX**：
```bibtex
@article{davies1993identification,
  author  = {Davies, Laurie and Gather, Ursula},
  title   = {The Identification of Multiple Outliers},
  journal = {Journal of the American Statistical Association},
  year    = {1993},
  volume  = {88},
  number  = {423},
  pages   = {782--792},
  doi     = {10.1080/01621459.1993.10476339}
}
```
