# 光谱尖峰检测与 Tier-2 像元异常检测基线

> 对应 Q1 核心组件：[anomalies.py](../scripts/anomalies.py) 中的 Tier-2 孤立尖峰/局部坏块初筛与保护性 Hampel 异常判别思路。

---

## 1. Whitaker, D. A., & Hayes, K. (2018)

- **书目信息**：Whitaker, D. A., & Hayes, K. (2018). *A simple algorithm for despiking Raman spectra.* **Chemometrics and Intelligent Laboratory Systems**, 179, 82–84.
- **DOI**：`10.1016/j.chemolab.2018.06.009`
- **核心机制**：
  - 针对光谱信号中由高能粒子或传感器瞬态干扰引发的窄尖峰（cosmic-ray spikes），提出基于**一阶差分 + 稳健中位绝对偏差（MAD）修正 Z 分数**的轻量去尖峰算法：利用差分剥离平缓连续谱背景，避免尖峰自身污染均值/标准差估计，并对检出异常点进行局部邻域插值替换。
- **在 Q1 主方法中的映射与适配边界**：
  - 为 Q1 提供经典光谱去尖峰参考基线与 Tier-2 差分/邻域稳健尺度判别思路。
  - **工程适配扩展**：由于转炉火焰光谱同时存在真实的 3–7 px 窄发射峰（Na/K）与剧烈整帧亮度脉动，Q1 在 `anomalies.py` 与 `reconstruct.py` 中将其深化为**异方差工作尺度 $\sigma(I)$ 下的 Huber→Tukey IRLS**、**双独立预测协同局部坏块修复（`confirmed_patches`）** 以及 `Route A` 中带相邻波长同步突变保护的 Hampel 滤波器，做到精准去尖峰而不误伤真实原子发射峰。
- **建议 BibTeX**：
```bibtex
@article{whitaker2018simple,
  author  = {Whitaker, Darren A. and Hayes, Kevin},
  title   = {A simple algorithm for despiking {Raman} spectra},
  journal = {Chemometrics and Intelligent Laboratory Systems},
  year    = {2018},
  volume  = {179},
  pages   = {82--84},
  doi     = {10.1016/j.chemolab.2018.06.009}
}
```
