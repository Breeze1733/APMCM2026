# 工业软测量延迟偏差观测器与间歇探头降频维护

> 对应 Q3 核心组件：[models_q3.py](../scripts/models_q3.py) 与 [training_q3.py](../scripts/training_q3.py) 中的 **Mode C 双模态延迟残差偏差观测器（`B+C` / `MoE+C` / `A+C`）** 及呼应赛题第 2 页工业背景的 **探头间歇降频与延寿仿真**。

---

## 1. Kadlec, P., Gabrys, B., & Strandt, S. (2009)

- **书目信息**：Kadlec, P., Gabrys, B., & Strandt, S. (2009). *Data-driven Soft Sensors in the process industry.* **Computers & Chemical Engineering**, 33(4), 795–814.
- **DOI**：`10.1016/j.compchemeng.2008.12.012`
- **核心机制**：
  - 工业软测量（soft sensors）领域的权威综述与维护框架研究。
  - 系统剖析工业过程软测量落地中的五大核心痛点：**硬件分析仪长传输/化验测量滞后**、**跨批次/设备老化引起的慢变域偏移与偏置漂移**、**多工况非平稳性**、**采样丢失/异步频率**以及**在线偏差自适应维护（bias adaptation / intermittent feedback from delayed analyzers）**。
  - 明确提出：当昂贵或易损耗的物理分析仪仅能低频/间歇反馈时，应将高频无延迟辅助传感器的实时软测量预测与低频滞后实测值在对齐的历史源时刻进行残差比对，用以在线平滑更新偏置状态并在无新反馈期间衰减陈旧偏置。
- **在 Q3 主方法中的映射与适配边界**：
  - 直接构成 Q3 **Mode C 因果 Smith 延迟残差观测器**（`B+C`、`MoE+C`、`A+C`）的理论基石：
    1. 在到达时刻 $r_k$ 收到滞后烟气探头读数 $\mathbf{y}_{\text{obs}}(k)$ 时，严格按 Q2 物理顺序因果回溯历史源时刻 $j$（`B+C` 先扣 $\tau_0$ 再反演 $F_{\text{causal}}-V_{\text{eff}}$；`A+C`/`MoE+C` 用折内冻结 $\tau_{\text{ss}}(4.74)$），计算新息 $\mathbf{e}_k = \mathbf{y}_{\text{obs}}(k) - \hat{\mathbf{y}}_{\text{soft}}(j)$；
    2. 按连续时间指数增益 $\alpha = 1 - e^{-\Delta t_{\text{upd}}/T_{\text{obs},g}}$ 更新炉次慢变偏差状态 $\hat{\mathbf{b}}_k$，并在无探头采样间隔按 $e^{-\Delta t_{\text{step}}/T_{\text{decay},g}}$ 平滑衰减陈旧偏差；
    3. 完美支撑探头降频延寿实证：在 `P = 30 / 60 / 120 s`（实测读数占比降至 `1.68% / 0.84% / 0.42%`）下，`B+C` 仍达 **`CO₂ 1.481 / 1.616 / 1.764`**、**`CO 3.899 / 4.380 / 4.916`**，在缩减 99.58% 读数频次后依然全面优于 100% 全采样保持基线（`3.297 / 5.285`）。同时遵循文中工程严谨性提示，严格区分“仿真读数频次缩减比例”与“现场物理探头绝对服役寿命”。
- **建议 BibTeX**：
```bibtex
@article{kadlec2009data,
  author  = {Kadlec, Petr and Gabrys, Bogdan and Strandt, Sibylle},
  title   = {Data-driven Soft Sensors in the process industry},
  journal = {Computers \& Chemical Engineering},
  year    = {2009},
  volume  = {33},
  number  = {4},
  pages   = {795--814},
  doi     = {10.1016/j.compchemeng.2008.12.012}
}
```
