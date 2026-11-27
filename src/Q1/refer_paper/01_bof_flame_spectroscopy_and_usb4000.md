# 转炉炉口火焰光谱物理机制与 USB4000 传感器硬件规范

> 对应 Q1 核心组件：[data_io.py](../scripts/data_io.py) 原始光谱解析与边界确认、[anomalies.py](../scripts/anomalies.py) 传感器级掩码（`SATURATION = 65535`、`DUPLICATE_EDGE`、`HOT_PRIMARY`），以及 [model_assumptions.md](../planning/model_assumptions.md) 中的光强口径 `A-G2` 与窄峰保真门控。

---

## 1. Han, Y., Zhang, C.-J., Wang, L., & Zhang, Y.-C. (2020)

- **书目信息**：Han, Y., Zhang, C.-J., Wang, L., & Zhang, Y.-C. (2020). *Industrial IoT for Intelligent Steelmaking With Converter Mouth Flame Spectrum Information Processed by Deep Learning.* **IEEE Transactions on Industrial Informatics**, 16(4), 2640–2650.
- **DOI**：`10.1109/TII.2019.2948100`
- **核心机制与物理背景**：
  - 针对氧气顶吹转炉（BOF）炼钢过程，使用工业光纤光谱仪 **Ocean Optics USB4000** 实时采集炉口火焰发射光谱（覆盖紫外—可见—近红外波段，2047/2048 通道）。
  - 阐明转炉火焰光谱由**连续热辐射背景**（高温颗粒与烟尘黑体/灰体辐射）与**离散原子/分子特征发射峰**（如 Na ~589 nm、K ~766.5/769.9 nm 等窄线）共同构成，且吹炼阶段（吹硅造渣、主脱碳、末期控碳）及喷溅/塌渣瞬态会引发 3–5 s 真实物理火焰脉动。
- **在 Q1 主方法中的映射与适配边界**：
  - 确立 Q1 模型必须“抑噪不削峰、纠异常不删真物理脉动”的物理边界：
    1. 波长轴必须在全分辨率真实非均匀波长 $\lambda_j$ 上仅施以极轻二阶平滑（$\eta_\lambda=0.03$），严格保护 FWHM 仅 3–9 px 的 Na 589 nm 与 K 766.5/769.9 nm 特征线（突出度保真 `[0.904, 1.060]`、峰位偏移 `≤ 0.70 nm`）；
    2. 帧级骤亮/骤暗（Tier-3 对数亮度 Hampel）仅作质量告警标志（`bit 32` advisory），严禁自动删帧以免误伤喷溅/脱碳物理瞬态。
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

## 2. Ocean Optics (2016) — USB4000 光谱仪安装与操作手册

- **技术文档信息**：Ocean Optics (2016). *USB4000 Fiber Optic Spectrometer Installation and Operation Manual* (Document No. `211-00000-000-02-201604`; Features p. 2, CCD Detector Specifications p. 19).
- **公开来源**：`https://www.oceanoptics.com/wp-content/uploads/2024/12/USB4000-Operating-Instructions.pdf`
- **核心硬件规范**：
  - USB4000 采用 **16 位 A/D 转换器**（满量程整数计数上限为 $2^{16}-1 = 65535$）与 Toshiba TCD1304AP 线性 CCD 阵列，边缘存在盲元/固件复制像元；
  - 绝对辐照度标定（$\text{W/cm}^2$）为可选出厂标定项，未附标定文件时输出为原始 16 位 ADC 数字计数。
- **在 Q1 主方法中的映射与适配边界**：
  - 直接解释并支撑 Q1 审计发现 2、4 与假设 `A-G2`：
    1. 数据中最大读数 `65535` 为 16 位 CCD 饱和平顶截断（右删失观测 $Y^* \ge 65535$），从而确立 `Route B` 采用**精确单边 Tobit 删失对数似然**进行饱和区反演；
    2. `6B`（`[0, 1]`）与 `6C`（`[0, 1, 2046]`）边缘精确重复列为光学/固件边缘复制通道，纳入 Tier-1 `DUPLICATE_EDGE` 位掩膜；
    3. 保持原始 16 位计数域重构（不强行反演未经标定的绝对黑体温度）。
- **建议 BibTeX**：
```bibtex
@manual{oceanoptics2016usb4000,
  author = {{Ocean Optics}},
  title  = {{USB4000} Fiber Optic Spectrometer Installation and Operation Manual},
  number = {211-00000-000-02-201604},
  year   = {2016},
  note   = {Features, p. 2, and CCD Detector Specifications, p. 19. \url{https://www.oceanoptics.com/wp-content/uploads/2024/12/USB4000-Operating-Instructions.pdf}}
}
```
