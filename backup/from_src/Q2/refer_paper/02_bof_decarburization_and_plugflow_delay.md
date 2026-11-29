# 转炉脱碳三阶段机理与变流活塞流动态时延模型

> 对应 Q2 核心组件：[mechanisms_q2.py](../scripts/mechanisms_q2.py) 中的三阶段冶金机理（Stage I/II/III、`PCR`、碳氧平衡与非线性 `integrated_oxygen_curve`）及 [delay_q2.py](../scripts/delay_q2.py) 中的开放边界去耦物理活塞流动态时延主模型 **`D1_plug`**。

---

## 1. Han, Y., Zhang, C.-J., Wang, L., & Zhang, Y.-C. (2020)

- **书目信息**：Han, Y., Zhang, C.-J., Wang, L., & Zhang, Y.-C. (2020). *Industrial IoT for Intelligent Steelmaking With Converter Mouth Flame Spectrum Information Processed by Deep Learning.* **IEEE Transactions on Industrial Informatics**, 16(4), 2640–2650.
- **DOI**：`10.1109/TII.2019.2948100`
- **核心机制与过程物理**：
  - 沿用自 Q1 已核实文献：系统阐明氧气顶吹转炉（BOF）吹炼过程由**吹硅锰氧化期（Stage I）**、**主脱碳峰值期（Stage II）**与**吹炼末期碳受控下降期（Stage III）**主导。
  - 确认烟道分析仪信号相对炉内反应与顶吹氧枪控制存在**管道传输死区（transport dead time）+ 混合一阶惯性（FOPDT）**的双重动态滞后特性。
- **在 Q2 主方法中的映射与适配边界**：
  - 支撑 `mechanisms_q2.py` 将 10 炉吹炼过程按累计耗氧划分三阶段（Stage I `< 450 m³`、Stage II `450 m³..85%`、Stage III `≥ 85%`），刻画二次燃烧比 `PCR = CO₂/(CO₂+CO)` 从 `0.920 → 0.250 → 0.227` 的典型冶金演进与 `10/10` 炉“先 $\text{CO}_2$ 后 $\text{CO}$”达峰顺序；
  - 结合 `D1_plug` 的一阶混合滤波 $\mathcal{F}_{T_{\text{lag}}}$ 构成完整的 FOPDT 半步滞后解释（全 10 炉辨识 $T_{\text{lag}}=20.00\text{ s}$）。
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

## 2. 变流量管流活塞流守恒律与 FOPDT 物理依据（`D1_plug` 数学基础）

- **物理模型出处**：变流速管道活塞流（plug-flow）质量/体积守恒标准控制理论与一阶加纯滞后（First-Order Plus Dead-Time, FOPDT）系统模型（详见 [q2_data_audit.md](../q2_data_audit.md) 第三节与 [delay_q2.py](../scripts/delay_q2.py)）。
- **核心数学表达**：
  1. **变流量积分输运守恒方程**：设炉内源时刻 $t_{\text{src}}(t)$ 产生的烟气经过有效管容 $V_{\text{eff}}$、背景载气/浸润空气基线流率 $q_0$ 及固定采样/仪器死区 $\tau_0$ 到达分析仪时刻 $t$，则严格满足：
     $$\int_{t_{\text{src}}(t)}^{t-\tau_0} \bigl(q_{\text{O}_2}(s) + q_0\bigr)\,ds = V_{\text{eff}}, \qquad \tau_{\text{real}}(t) = t - t_{\text{src}}(t)$$
  2. **稳流退化形式与严格递减性**：当氧枪流量恒为 $q_{\text{O}_2}$ 时，稳流传输死区时延退化为：
     $$\tau_{\text{ss}}(q_{\text{O}_2}) = \tau_0 + \frac{V_{\text{eff}}}{q_{\text{O}_2} + q_0} > 0, \qquad \frac{d\tau_{\text{ss}}}{dq_{\text{O}_2}} = -\frac{V_{\text{eff}}}{(q_{\text{O}_2}+q_0)^2} < 0$$
  3. **叠加一阶混合惯性（FOPDT）**：传输死区后叠加时间常数 $T_{\text{lag}}$ 的一阶指数低通滤波 $\mathcal{F}_{T_{\text{lag}}}$，对应传递函数 $G(s) = \frac{K e^{-\tau_{\text{ss}} s}}{T_{\text{lag}} s + 1}$。
- **在 Q2 主方法中的映射与工程创新**：
  - 与传统直接时移或固定窗互相关不同，Q2 融合版将上述积分守恒映射嵌入**抗丢行慢背景剥离**的半参数目标函数：在累计耗氧轴 $\Delta V_{\text{O}_2}(t)$ 上投影剥离每炉慢冶金基线 $g_h(V)$，再以去丢行尖峰、逐炉尺度归一化的流率 $\tilde{q}_{\text{O}_2}(t_{\text{src}})$ 驱动动态响应；
  - **严格保序防碰包**：采用广义累计通量反演 $t_{\text{src}}(t) = F^{-1}(F(t-\tau_0)-V_{\text{eff}})$（及 Q3 对接前向到达 $d(s)=\tau_0+F^{-1}(F(s)+V_{\text{eff}})$），在流量剧烈波动处彻底避免稳流近似引发的时间倒流现象。
