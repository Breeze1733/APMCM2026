# 延迟与多速率烟气反馈观测器及探头降频维护

> 对应 Q3 核心组件：[common_q3.py](../scripts/common_q3.py)（`observe_exp`、`observe_ou` 连续时间指数与 OU-Kalman 延迟残差观测器及起吹平滑缩放）、[observer_q3.py](../scripts/observer_q3.py)（按周期与气体分选的观测器家族与简约晋升规则）以及 [q3_cadence.csv](../results/q3_cadence.csv)（探头采样周期与误差权衡）。

---

## 1. Kadlec, P., Gabrys, B., & Strandt, S. (2009)

- **书目信息**：Kadlec, P., Gabrys, B., & Strandt, S. (2009). *Data-driven Soft Sensors in the process industry.* **Computers & Chemical Engineering**, 33(4), 795–814.
- **DOI**：[`10.1016/j.compchemeng.2008.12.012`](https://doi.org/10.1016/j.compchemeng.2008.12.012)
- **核心机制**：
  - 工业软测量领域的经典综述，系统总结了硬件分析仪长传输/化验滞后、慢变偏置漂移、多速率异步采样与在线维护五大共性难题，指出应利用低频滞后实测值与历史软测量预测的残差持续校正当前软预测偏差。
- **在 Q3 主方法中的映射与适配边界**：
  - 构成 Q3 带探头反馈模式（`B+C`、`A+C`、`MoE+C`）的总体框架：在允许读取探头的时刻将实测烟气与对应气团发出时刻的历史软预测配对更新偏差状态，并在两次读数间隔内衰减陈旧偏差；同时遵循文中工程审慎口径，只定量报告采样周期 $P$ 对应的实测 MAE 与计划读取占比（`0.42%–99.94%`），不将读取占比直接换算为探头绝对物理寿命倍数。
- **BibTeX**：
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

---

## 2. Kadlec, P., Grbić, R., & Gabrys, B. (2011)

- **书目信息**：Kadlec, P., Grbić, R., & Gabrys, B. (2011). *Review of adaptation mechanisms for data-driven soft sensors.* **Computers & Chemical Engineering**, 35(1), 1–24.
- **DOI**：[`10.1016/j.compchemeng.2010.07.034`](https://doi.org/10.1016/j.compchemeng.2010.07.034)
- **核心机制**：
  - 从概念漂移（concept drift）视角系统比较移动窗口、递推参数/偏置更新与集成自适应三类软测量在线维护机制，分析不同过程时间尺度与测量频率下增益衰减、遗忘因子选择及噪声与真实工况演化的权衡。
- **在 Q3 主方法中的映射与适配边界**：
  - 支撑 [observer_q3.py](../scripts/observer_q3.py) 对不同采样周期 $P \in \{0.5, 15, 30, 60, 120\}\text{ s}$ 与不同气体分别在内层选择偏差时间常数 $(T_g, D_g)$ 或 OU 过程参数 $(D_g, q_g)$，并以 1% 相对增益门槛执行由简到繁的家族晋升（避免高频噪声被过度放大或低频陈旧偏差长期滞留）。
- **BibTeX**：
```bibtex
@article{kadlec2011review,
  author  = {Kadlec, Petr and Grbi{\'c}, Ratko and Gabrys, Bogdan},
  title   = {Review of adaptation mechanisms for data-driven soft sensors},
  journal = {Computers \& Chemical Engineering},
  year    = {2011},
  volume  = {35},
  number  = {1},
  pages   = {1--24},
  doi     = {10.1016/j.compchemeng.2010.07.034}
}
```

---

## 3. Gopalakrishnan, A., Kaisare, N. S., & Narasimhan, S. (2011)

- **书目信息**：Gopalakrishnan, A., Kaisare, N. S., & Narasimhan, S. (2011). *Incorporating delayed and infrequent measurements in Extended Kalman Filter based nonlinear state estimation.* **Journal of Process Control**, 21(1), 119–129.
- **DOI**：[`10.1016/j.jprocont.2010.10.013`](https://doi.org/10.1016/j.jprocont.2010.10.013)
- **核心机制**：
  - 研究工业过程中高频过程模型与**存在输运/分析时滞且低频间歇到达的实测信号**如何严格无泄漏地融合进状态估计器，给出在无观测步推进先验均值与方差、在延迟观测到达时以对应历史时刻状态构造新息并按卡尔曼增益更新当前状态的标准数学框架。
- **在 Q3 主方法中的映射与适配边界**：
  - 直接对应 [common_q3.py](../scripts/common_q3.py) 中的 `observer_column`（OU-Kalman 与连续时间指数增益递推）：每 0.5 s 推进一次偏差先验与方差衰减，仅在采样时钟允许且因果回溯源时刻 $0 \le j \le k$ 有效时，以 $\text{gas}[k] - \hat{y}_{\text{soft}}(j)$ 构造新息更新偏差，并经起吹幅值平滑缩放 $s(\hat y)=\hat y/(\hat y+\varepsilon_g)$ 输出非负实时预测；在 `B+C` 下将十炉实测 MAE 从无探头 `1.385 / 4.559` 降至 15 s 读数的 `1.077 / 2.996` 与 0.5 s 的 `1.000 / 2.731 m³/s`。
- **BibTeX**：
```bibtex
@article{gopalakrishnan2011incorporating,
  author  = {Gopalakrishnan, Ajit and Kaisare, Niket S. and Narasimhan, Shankar},
  title   = {Incorporating delayed and infrequent measurements in Extended Kalman Filter based nonlinear state estimation},
  journal = {Journal of Process Control},
  year    = {2011},
  volume  = {21},
  number  = {1},
  pages   = {119--129},
  doi     = {10.1016/j.jprocont.2010.10.013}
}
```
