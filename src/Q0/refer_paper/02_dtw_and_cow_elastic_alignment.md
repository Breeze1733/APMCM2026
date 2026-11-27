# 批处理加权 DTW、转炉弹性对齐与分段线性规整（COW）

> 对应 Q0 核心组件：[templates_q0.py](../scripts/templates_q0.py) 中的留一参考模板与逆方差加权，以及 [align_q0.py](../scripts/align_q0.py) 中的 **`O2_Only_DTW`**、非对称物理尺度大步幅 DTW 与情景 II 阶段非均匀采样主选 **`P2a_COW_Pure` / `P2a_COW_Anchored`**。

---

## 1. Kassidas, A., MacGregor, J. F., & Taylor, P. A. (1998)

- **书目信息**：Kassidas, A., MacGregor, J. F., & Taylor, P. A. (1998). *Synchronization of batch trajectories using dynamic time warping.* **AIChE Journal**, 44(4), 864–875.
- **DOI**：`10.1002/aic.690440412`
- **核心机制**：
  - 间歇反应过程不等长多变量轨迹 DTW 同步奠基文献。
  - 提出三项核心设计：① 基于历史正常批次的参考轨迹迭代合成（无泄漏模板思想）；② **逆残差方差加权二次距离**（weighted quadratic distance），按通道跨批次稳定性分配权重 $w_d \propto 1/\max(v_d, v_{\min})$；③ 对称与非对称局部斜率/步长约束，以限制局部过度压缩或奇点停滞。
- **在 Q0 主方法中的映射与适配边界**：
  - 沿用其零泄漏留一参考模板与逆残差方差加权思想（`templates_q0.py`）。
  - **适配修正**：原文局部斜率常限 `[0.5, 2]` 无法适配 Att 5 平均压缩比 `2.033×` 且单行跨越 `~10 s` 突发的丢包场景；Q0 据此在 `align_q0.py` 中将其改造为以物理秒数统一标定的非对称大步幅惩罚 DTW（`J_max = 42 s`，“二次中心 + 凹对数尾”步长罚项，不可达终点显式返回 `infeasible:endpoint`）。
- **建议 BibTeX**：
```bibtex
@article{kassidas1998synchronization,
  author  = {Kassidas, Athanassios and MacGregor, John F. and Taylor, P. A.},
  title   = {Synchronization of batch trajectories using dynamic time warping},
  journal = {AIChE Journal},
  year    = {1998},
  volume  = {44},
  number  = {4},
  pages   = {864--875},
  doi     = {10.1002/aic.690440412}
}
```

---

## 2. Gu, M., Xu, A., Yuan, F., He, X., & Cui, Z. (2021)

- **书目信息**：Gu, M., Xu, A., Yuan, F., He, X., & Cui, Z. (2021). *An Improved CBR Model Using Time-series Data for Predicting the End-point of a Converter.* **ISIJ International**, 61(10), 2564–2570.
- **DOI**：`10.2355/isijinternational.ISIJINT-2020-687`
- **核心机制**：
  - 转炉炼钢（BOF）冶金领域直接实证：在改进案例推理终点预测模型（`CBR_TM`）中，针对不同炉次吹炼周期不等长、节奏异步的问题，采用 DTW 度量并对齐顶吹氧枪枪位、供氧流量等时序吹炼轨迹。
- **在 Q0 主方法中的映射与适配边界**：
  - 直接证实 DTW 是转炉冶金工程界广泛认可的吹炼过程时序对齐标准工具；Q0 将其从“已知时间戳历史炉次相似检索”进一步拓展至“无时间戳严重丢包炉次的缺口定位与跨模态盲氧互证”。
- **建议 BibTeX**：
```bibtex
@article{gu2021improved,
  author  = {Gu, Mao-qiang and Xu, An-jun and Yuan, Fei and He, Xiao-meng and Cui, Zhi-feng},
  title   = {An Improved {CBR} Model Using Time-series Data for Predicting the End-point of a Converter},
  journal = {ISIJ International},
  year    = {2021},
  volume  = {61},
  number  = {10},
  pages   = {2564--2570},
  doi     = {10.2355/isijinternational.ISIJINT-2020-687}
}
```

---

## 3. Tomasi, G., van den Berg, F., & Andersson, C. (2004)

- **书目信息**：Tomasi, G., van den Berg, F., & Andersson, C. (2004). *Correlation optimized warping and dynamic time warping as preprocessing methods for chromatographic data.* **Journal of Chemometrics**, 18(5), 231–241.
- **DOI**：`10.1002/cem.859`
- **核心机制**：
  - 提出并系统对比分段线性**相关性优化规整（Correlation Optimized Warping, COW）**与受限 DTW：将信号划分为 $K_{\text{seg}}$ 段，在段长松弛度（slack）约束下通过分段线性插值对齐节点并最大化段内相关系数之和。
  - 揭示无约束逐点 DTW 在平缓或峰区极易产生局部停滞奇点（singularities）与波形畸变，而 COW 凭借段级线性刚性天然保持局部形貌与斜率结构。
- **在 Q0 主方法中的映射与适配边界**：
  - 直接构成情景 II 盲氧首选方法 **`P2a_COW_Pure`（$\alpha=0$）** 与 **`P2a_COW_Anchored`（$r-\alpha\,\text{MSE}$）** 的核心算法依据。
  - 在正向阶段非均匀稀疏压测中，`P2a_COW` 是**唯一全面跨过晋升门控的盲氧弹性对齐方法**（较零假设 `B0_RowLinear` 降低绝对时间 RMSE `32.3%`、`7/9` 炉胜出，同时降低 `20 s` 窗口缺失时长 MAE，且 `10 s` 窗口极端斜率畸变仅 `1.74%`）。同时，Q0 亦如实界定了 COW 段级分辨率无法逐行定位 `4–10 s` 离散丢包的物理边界。
- **建议 BibTeX**：
```bibtex
@article{tomasi2004correlation,
  author  = {Tomasi, Giorgio and van den Berg, Frans W. J. and Andersson, Claus A.},
  title   = {Correlation optimized warping and dynamic time warping as preprocessing methods for chromatographic data},
  journal = {Journal of Chemometrics},
  year    = {2004},
  volume  = {18},
  number  = {5},
  pages   = {231--241},
  doi     = {10.1002/cem.859}
}
```
