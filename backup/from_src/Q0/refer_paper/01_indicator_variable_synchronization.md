# 指示变量同步学派（IVS）与情景 I 主运行物理时钟

> 对应 Q0 核心组件：[timebase_q0.py](../scripts/timebase_q0.py) 与 [align_q0.py](../scripts/align_q0.py) 中的 **`P0_IVS_Clock`**（流率定标增强型指示变量时钟 + Q0 混叠/可辨识性审计）及零动态规划强对照 **`O2_Template_Inv`**。

---

## 1. Nomikos, P., & MacGregor, J. F. (1994)

- **书目信息**：Nomikos, P., & MacGregor, J. F. (1994). *Monitoring batch processes using multiway principal component analysis.* **AIChE Journal**, 40(8), 1361–1375.
- **DOI**：`10.1002/aic.690400808`
- **核心机制**：
  - 奠定间歇过程多向主元分析（MPCA）与批处理轨迹同步的基础框架：指出不同批次生产存在不等长与进展速率差异，固定墙钟采样直接展开会导致过程阶段错位。
  - 提出以严格单调递增、覆盖全反应周期的物理进度变量（**指示变量 / Indicator Variable**，如累计加料量、累计反应消耗量）替代绝对墙钟时间来同步不等长批次。
- **在 Q0 主方法中的映射与适配边界**：
  - 直接支撑将原始转炉累计耗氧量 $V_{\text{O}_2}^{\text{raw}}(k)$ 作为情景 I（含可靠耗氧信号）的核心物理指示变量：`O2_Template_Inv` 直接将标准化耗氧 $\tilde{V}_{\text{O}_2}(k)$ 反演插值至留一参考模板以实现零 DP 同步；`P0_IVS_Clock` 进一步结合 1 s PLC 更新量子实现流率定标时间重构。
- **建议 BibTeX**：
```bibtex
@article{nomikos1994monitoring,
  author  = {Nomikos, Paul and MacGregor, John F.},
  title   = {Monitoring batch processes using multiway principal component analysis},
  journal = {AIChE Journal},
  year    = {1994},
  volume  = {40},
  number  = {8},
  pages   = {1361--1375},
  doi     = {10.1002/aic.690400808}
}
```

---

## 2. Ündey, C., & Çinar, A. (2002)

- **书目信息**：Ündey, C., & Çinar, A. (2002). *Statistical monitoring of multistage, multiphase batch processes.* **IEEE Control Systems Magazine**, 22(4), 40–52.
- **DOI**：`10.1109/MCS.2002.1021033`
- **核心机制**：
  - 系统阐述多阶段、多相间歇过程（multistage, multiphase batch processes）的轨迹同步原理，明确对比指示变量同步法（IVS）与曲线规整法在多阶段演化、相变断点及非单调工况下的适用边界。
  - 指出当过程存在多阶段流率切换或非恒定推进速度时，简单全局线性映射或单阶段假设会造成时间轴扭曲。
- **在 Q0 主方法中的映射与适配边界**：
  - 支撑 `P0_IVS_Clock` 采用**局部下包络单节拍流率定标**（而非全局恒流假设），并从学理上界定停吹断点 `seg 0 | seg 1` 必须硬隔离及在 `2-拍` 系统混叠/常数氧量下触发 `unresolved` 审计的必要性。
- **建议 BibTeX**：
```bibtex
@article{undey2002statistical,
  author  = {{\"U}ndey, Cenk and {\c{C}}inar, Ali},
  title   = {Statistical monitoring of multistage, multiphase batch processes},
  journal = {IEEE Control Systems Magazine},
  year    = {2002},
  volume  = {22},
  number  = {4},
  pages   = {40--52},
  doi     = {10.1109/MCS.2002.1021033}
}
```

---

## 3. Ündey, C., Ertunç, S., & Çinar, A. (2003)

- **书目信息**：Ündey, C., Ertunç, S., & Çinar, A. (2003). *Online Batch/Fed-Batch Process Performance Monitoring, Quality Prediction, and Variable-Contribution Analysis for Diagnosis.* **Industrial & Engineering Chemistry Research**, 42(20), 4645–4658.
- **DOI**：`10.1021/ie0208218`
- **核心机制**：
  - 深化基于过程指示变量（maturity / indicator variable）的批次同步与实时/离线阶段对齐体系，并分析当指示变量本身存在测量噪声、采样缺口或阶段漂移时的鲁棒性与诊断边界。
- **在 Q0 主方法中的映射与适配边界**：
  - 为 Q0 将 `timebase_q0.physical_clock()` 定位为“流率定标增强型指示变量同步（Rate-Calibrated IVS）”、并将单变量传感器失效（低单拍留存 / 系统 2-拍混叠）与情景 II 弹性轨迹对齐互为补充提供直接工程方法学依据。
- **建议 BibTeX**：
```bibtex
@article{undey2003online,
  author  = {{\"U}ndey, Cenk and Ertun{\c{c}}, S. and {\c{C}}inar, Ali},
  title   = {Online Batch/Fed-Batch Process Performance Monitoring, Quality Prediction, and Variable-Contribution Analysis for Diagnosis},
  journal = {Industrial \& Engineering Chemistry Research},
  year    = {2003},
  volume  = {42},
  number  = {20},
  pages   = {4645--4658},
  doi     = {10.1021/ie0208218}
}
```
