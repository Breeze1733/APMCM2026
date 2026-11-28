# 即时学习相关性自适应与在线相似度专家集成

> 对应 Q3 核心组件：[models_q3.py](../scripts/models_q3.py) 与 [training_q3.py](../scripts/training_q3.py) 中针对赛题 *Important note*（单炉跨炉迁移失效 vs 整体合并/分组合并）的主解决方案：**`Q3-A-Main-HGB` 全局强正则合并**与按气体独立门控的 **`Hierarchical` 在线相似度加权专家集成（MoE）**。

---

## 1. Fujiwara, K., Kano, M., Hasebe, S., & Takinami, A. (2009)

- **书目信息**：Fujiwara, K., Kano, M., Hasebe, S., & Takinami, A. (2009). *Soft-sensor development using correlation-based just-in-time modeling.* **AIChE Journal**, 55(7), 1754–1765.
- **DOI**：`10.1002/aic.11784`
- **核心机制**：
  - 指出在非平稳工业过程中，当原料性质、设备老化或操作工况发生漂移时，静态单一局部模型或仅按行政标签划分的固定模型极易在边界样本上严重失效。
  - 提出**基于相关性的即时学习（Correlation-based Just-In-Time Learning, CoJIT）**：在在线推理阶段根据当前查询样本的特征/相关性签名，动态度量与历史工况库或局部模型的相似度并赋予连续自适应权重，在保留全局可共享规律的同时实现精准局部工况适配。
- **在 Q3 主方法中的映射与适配边界**：
  - 完美回应赛题 *Important note* 与审计发现的 **Att 6 (`6C02058`) “光学模态—行政炉组错位”**（Att 6 行政属 `6C`，但其去暗底辐射质心 `801.6 nm` 与 `6B` 同簇，导致 `6B/6C` 行政硬分组在 Att 6 上 `CO RMSE` 崩溃至 `32.177 m³/s`）。
  - Q3 据此设计按气体分选的 **`Hierarchical` 在线因果相似度专家集成**：
    1. 仅使用当前炉截止至当前帧的 3 维因果前缀光学签名 `[NIR, CENTROID, COLOR]` 计算与各单炉/全局专家的自适应权重 $w_{k,i}$；
    2. 在内层 8 炉嵌套 LOHO 上对 `CO₂` 与 `CO` 分别择优温度与混合权重 $(T_g, \lambda_g)$，将全 10 炉纯光谱预测压至 **`CO₂ 2.484 (R²=+0.530) / CO 6.872 (R²=+0.818)`**（Att 2–10 九炉小计 `2.243 / 5.840`，Att 6 `CO` 降至 `5.048 m³/s`），并自然导出专家分歧度 $\sigma_{\text{ens}}(k)$ 作为实时置信度指示。
- **建议 BibTeX**：
```bibtex
@article{fujiwara2009soft,
  author  = {Fujiwara, Koichi and Kano, Manabu and Hasebe, Shinji and Takinami, Akitoshi},
  title   = {Soft-sensor development using correlation-based just-in-time modeling},
  journal = {AIChE Journal},
  year    = {2009},
  volume  = {55},
  number  = {7},
  pages   = {1754--1765},
  doi     = {10.1002/aic.11784}
}
```
