# 单调保形与非负区间积分样条连续重构

> 对应 Q2 核心组件：[reconstruct_q2.py](../scripts/reconstruct_q2.py) 中的非负区间积分三次 B-样条主模型 **`R1`**（`fit_oxygen_intervals`, `nnls` / `lsq_linear` 微积分严格闭合）与可运行单调保形基线 **`R2`**（PAVA 保序回归 + Hampel + PCHIP）。

---

## 1. Ramsay, J. O. (1988)

- **书目信息**：Ramsay, J. O. (1988). *Monotone Regression Splines in Action.* **Statistical Science**, 3(4), 425–441.
- **DOI**：`10.1214/ss/1177012761`
- **核心机制**：
  - 奠定单调回归样条的数学基础：引入非负样条基（M-splines）及其定积分基（I-splines），证明只要基底函数非负且样条系数受非负约束（$c_k \ge 0$），则拟合得到的导数/流率曲线恒非负，且其原函数积分曲线必然严格单调非减，同时保持连续光滑与无负值震荡。
- **在 Q2 主方法中的映射与适配边界**：
  - 直接支撑 Q2 主模型 **`R1`**：将瞬时氧枪流量表示为非负系数三次 B-样条叠加 $q_{\text{O}_2}(t) = \sum_k c_k B_k(t)$（$c_k \ge 0$），并以其解析原函数区间积分 $\int_{t_{i-1}}^{t_i} q_{\text{O}_2}(s)\,ds$ 直接拟合原始耗氧更新增量 $\Delta V_i$。该机制从数学上彻底消除了“累计量与差分流率双计误差”，并实现全 12 段微积分闭合相对误差 $\le 1.99\times 10^{-4}$、严格单调非减与 100% 物理非负性。
- **建议 BibTeX**：
```bibtex
@article{ramsay1988monotone,
  author  = {Ramsay, James O.},
  title   = {Monotone Regression Splines in Action},
  journal = {Statistical Science},
  year    = {1988},
  volume  = {3},
  number  = {4},
  pages   = {425--441},
  doi     = {10.1214/ss/1177012761}
}
```

---

## 2. Fritsch, F. N., & Carlson, R. E. (1980)

- **书目信息**：Fritsch, F. N., & Carlson, R. E. (1980). *Monotone Piecewise Cubic Interpolation.* **SIAM Journal on Numerical Analysis**, 17(2), 238–246.
- **DOI**：`10.1137/0717021`
- **核心机制**：
  - 提出经典保形分段三次 Hermite 插值算法（**PCHIP**）：通过对相邻节点一阶导数施加单调性充分必要限制条件，保证单调数据的分段三次插值多项式在区间内部绝不产生非物理过冲或局部反转，一阶导数连续且非负。
- **在 Q2 主方法中的映射与适配边界**：
  - 支撑 Q2 严谨可运行基线 **`R2`**（`PAVA + PCHIP`）：先对原始累计耗氧做保序投影（PAVA）消除潜在微小回退，再以 PCHIP 插值并解析求导得到连续流率，与 `R1` 在统一配对留出与突发注入基准上同台对照（`R1` 在 `O₂ / CO₂ / CO` 留出 RMSE 与突发回放上全面优于 `R2`）。同时指出 PCHIP 二阶导不连续且缺乏抗噪声平滑能力，证明选用 `R1` 作为主模型的合理性。
- **建议 BibTeX**：
```bibtex
@article{fritsch1980monotone,
  author  = {Fritsch, Frederick N. and Carlson, Ralph E.},
  title   = {Monotone Piecewise Cubic Interpolation},
  journal = {SIAM Journal on Numerical Analysis},
  year    = {1980},
  volume  = {17},
  number  = {2},
  pages   = {238--246},
  doi     = {10.1137/0717021}
}
```
