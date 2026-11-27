# 多块异步规整与离线/在线因果边界

> 对应 Q0 核心组件：[align_q0.py](../scripts/align_q0.py) 中的双块异步跨模态互证 **`P2b_Blind`**（炉源光学块 vs 滞后烟气块），以及 [q0_timebase_handoff.json](../results/q0_timebase_handoff.json) 中强制声明的 **`offline_only: true` / `q3_online_prohibition`** 离线与在线因果红线。

---

## 1. González-Martínez, J. M., de Noord, O. E., & Ferrer, A. (2014)

- **书目信息**：González-Martínez, J. M., de Noord, O. E., & Ferrer, A. (2014). *Multisynchro: A novel approach for batch synchronization in scenarios of multiple asynchronisms.* **Journal of Chemometrics**, 28(5), 462–475.
- **DOI**：`10.1002/cem.2620`
- **核心机制**：
  - 针对工业间歇过程同时存在多类异步（起止偏移、速率差异、分阶段与分变量块异步）及异常批次干扰的问题，提出 **Multisynchro** 框架：按变量块与演化阶段实施差异化对齐与局部信息融合，避免单一全局规整将异质块间的物理异步耦合失真。
- **在 Q0 主方法中的映射与适配边界**：
  - 完美契合转炉双模态“**炉源瞬时块（耗氧 / 炉口 Na, K 光学波段均值比）vs 烟道滞后块（~45 s 输运时延的 `CO2/CO`）**”的物理异步结构。
  - 在 Q0 中，该分块思想直接用于构建盲氧跨模态诊断路线 **`P2b_Blind`**（分别对齐 `Opt_DTW` 与 `Gas_DTW` 后经 `cummax` 保序投影）及留出模态地标互检（验证盲氧模态一致性）；同时，经由分块消融也实证了单块混杂高方差滞后烟气（已淘汰的 `P1_SC_WMDTW`）会出现严重性能劣化。
- **建议 BibTeX**：
```bibtex
@article{gonzalez2014multisynchro,
  author  = {Gonz{\'a}lez-Mart{\'i}nez, Jos{\'e} Mar{\'i}a and de Noord, Onno E. and Ferrer, Alberto},
  title   = {Multisynchro: A novel approach for batch synchronization in scenarios of multiple asynchronisms},
  journal = {Journal of Chemometrics},
  year    = {2014},
  volume  = {28},
  number  = {5},
  pages   = {462--475},
  doi     = {10.1002/cem.2620}
}
```

---

## 2. González-Martínez, J. M., Ferrer, A., & Westerhuis, J. A. (2011)

- **书目信息**：González-Martínez, J. M., Ferrer, A., & Westerhuis, J. A. (2011). *Real-time synchronization of batch trajectories for on-line multivariate statistical process control using Dynamic Time Warping.* **Chemometrics and Intelligent Laboratory Systems**, 105(2), 195–206.
- **DOI**：`10.1016/j.chemolab.2011.01.003`
- **核心机制**：
  - 首次将传统需要全轨轨迹的离线 DTW 严格区分为**离线全批次历史同步**与**在线实时同步（RT-DTW）**——后者在批次尚未结束时仅依赖已观测前缀序列、配合松弛终点约束实现因果同步，防止未来数据泄漏。
- **在 Q0 主方法中的映射与适配边界**：
  - 精确划定 **Q0（离线全轨预处理与时间基准重构）与 Q3（在线因果实时预测）的绝对因果红线**：Q0 允许利用完整主吹段观测、双侧局部流率定标及留一完整模板进行事后缺失审计与离线时间重构，因此在交接契约 `q0_timebase_handoff.json` 中显式标注 `offline_only: true` 与 `q3_online_prohibition`，严禁 Q3 测试炉在线推理消费任何 Q0 离线路径或未来信息。
- **建议 BibTeX**：
```bibtex
@article{gonzalez2011real,
  author  = {Gonz{\'a}lez-Mart{\'i}nez, Jos{\'e} Mar{\'i}a and Ferrer, Alberto and Westerhuis, Johan A.},
  title   = {Real-time synchronization of batch trajectories for on-line multivariate statistical process control using Dynamic Time Warping},
  journal = {Chemometrics and Intelligent Laboratory Systems},
  year    = {2011},
  volume  = {105},
  number  = {2},
  pages   = {195--206},
  doi     = {10.1016/j.chemolab.2011.01.003}
}
```
