# B 题第一问 · 转炉火焰光谱重建（HYX v2 · 已接入最新 Q0 0.5 s 网格时钟）

| 队友要做什么 | 直接打开 |
|---|---|
| 写论文，查看模型、公式和检验 | [第一问建模交接报告](q1_handoff_report.md) · [数据审计与文献报告](q1_data_audit.md) |
| 选图，查看 Q0 0.5 s 网格物理时间轴下的每炉三维曲面与诊断图 | [十炉 2×5 总览图](figures/q1_3d_all10_overview.png) · [单炉三维图与 4 张诊断图](figures/) |
| 核对 HYX 与 CYN 两套第一问方案差异 | [两套方案逐炉核对报告](q1_crosscheck_cyn.md) · [复核脚本](scripts/compare_cyn_q1.py) |
| 接续第二、三问（含严格因果投影接口与 Q0 血缘） | [Q1→Q3 因果交接契约](results/q1_q3_handoff.json) · [因果投影模块](scripts/causal_q3.py) |
| 查验假设、方法选型、决策日志与独立校验 | [模型假设清单](planning/model_assumptions.md) · [方法卡](methods/Q1/q1_method_card.md) · [独立校验记录](results/q1_independent_verification.json) |

本方案（**Route B: `RFLR-BSpline` v2**）在不改动核心重构算法的前提下，已将离线连续曲面时间轴统一对接最新上游 Q0 离线半秒校准网格（`src/Q0/results/q0_half_second_row_mapping.csv`，与 Q2 共享同一套 0.5 s 格点，全 10 炉 12 段逐位校验 SHA-256；`seg 1` 停吹尾段保持分段独立 0.5 s 局部网格，Att 5 主吹正确展开至 `763.5 s`，连续时钟包络 `[748.58, 774.58] s`），并完整保留 `t_phys_continuous`、`q0_tick`、`t_nominal` 与 `t_o2_clock` 对照字段；同时严格隔离 `offline_only: true` 边界，**Q3 在线因果投影 `causal_q3.py` 零引入 Q0 离线路径或未来信息**。

---

## 核心结果与目录索引

- **全 10 炉次 5 项验收门控 10/10 全部通过（0 回退触发，全局 `lam_t = 0.0001`）**：盲态干净点留出（3%）`RMSE/σ = 1.07–1.27`（`MedRE = 0.86%–1.57%`）；盲态孤立尖峰 `1.24–2.16σ`；原夹具盲态 `3×15` 块 `1.01–1.91σ`；盲态人工宽带饱和平台 `rel_L2 = 1.12%–4.77%`（Route A 为 `19.0%–57.6%`）；真实 `65535` 饱和峰值 `78.5k–156.0k`、均值一致率 **`94.31%`**；Na/K 突出度区间 **`[0.9013, 1.0606]`**（其中 Att 6 Na 突出度为 **`0.9192`**）；`6C col 118` 主热坏点抑制 `90.92%–91.68%`；Att 5 `seg 0` 节点谱在 Q0 `0.5 s` 网格上相对 `t_nominal` 仅差 `0.504%`（相对连续 Q0 `P0_IVS_Clock` 仅差 `0.391%`）。
- **全域连续非负严格认证（与无约束基线 Route A 形成鲜明对照）**：在非均匀 Q0 `0.5 s` 网格 `t_phys` 下，无约束 2D 张量积样条基线 Route A 在 Att 5（`490` 像元）大跨度跳变附近出现吉布斯负值；而 Route B 凸包斜率受限保正 $C^1\times C^2$ 样条（仅 `536/13,589 = 3.94%` 帧触发斜率限制）实测网格 0 负值、Bézier 控制网全局最小值 `0.0000`，独立遍历全部 **`27,778,542`** 个段内连续中点全局最小值 **`+46.35` counts（0 负值）**，20 折 Q3 前缀不变性最大绝对差严格 `0.0`，独立校验 `verify_artifacts.py` **`PASS`（0 失败）**。

| 想查看的内容 | 入口 |
|---|---|
| 全 10 炉 × 207 列定量指标汇总表（Route B vs Route A） | [results/q1_summary_table.csv](results/q1_summary_table.csv) |
| 完整验证详情（全局 `lam_t` 对比、保留第 3 种子、逐帧饱和亏欠与 6 源码指纹） | [results/q1_validation_metrics.json](results/q1_validation_metrics.json) |
| Q1→Q3 离线/在线因果边界契约、组间配准残差与 20 折前缀不变性验证 | [results/q1_q3_handoff.json](results/q1_q3_handoff.json) |
| 完全解耦独立校验报告（`PASS`，0 失败，含 27.78M 中点与源码实盘回放） | [results/q1_independent_verification.json](results/q1_independent_verification.json) |
| 原始问题解析、符号表、假设清单与选法风险探针/决策日志 | [planning/](planning/) · [methods/Q1/](methods/Q1/) |
| 全部 15 张 300-DPI 图形（10 张单炉 3D 图 + 1 张总览 + 4 张诊断图） | [figures/](figures/) |
| 全部 9 个可执行 Python 脚本（解析、异常、重构、因果投影、验证、绘图、校验、双方案对照） | [scripts/](scripts/) |
| 持久化 `.npz` 连续模型与 20 折 Q3 因果投影存档（Git 忽略，运行后自动生成） | 仓库根目录 `.cache/q1-hyx/models/` |

---

## 连续曲面与 Q3 因果接口调用示例

运行 `python scripts/run_q1.py` 生成模型缓存后，在本目录（`src/Q1`）启动 Python 即可在任意连续 `(t, λ)` 坐标求值，或调用无状态单帧 Q3 因果投影器：

```python
import sys
import numpy as np
sys.path.insert(0, "scripts")
from reconstruct import evaluate_routeB
from causal_q3 import CausalSpectralProjector

# 1. Q1 离线连续曲面求值（分段独立求值，严禁跨停吹断点插值）
with np.load("../../.cache/q1-hyx/models/att01_6B03205_routeB.npz", allow_pickle=False) as m:
    val = evaluate_routeB(m, t_query=[100.25], wl_query=[765.5], seg_id=0)
    print("Continuous intensity:", float(val[0, 0]))

# 2. Q3 在线严格因果单帧投影（仅读取训练折冻结基底，返回原生模态得分 z * score_sd 与公共网格谱）
with np.load("../../.cache/q1-hyx/models/q3_causal_demo_folds.npz", allow_pickle=False) as folds:
    pfx = "att01_group_"
    payload = {k[len(pfx):]: folds[k] for k in folds.files if k.startswith(pfx)}
    proj = CausalSpectralProjector.from_payload(payload)
with np.load("../../.cache/q1-hyx/raw/att01_6B03205.npz", allow_pickle=False) as raw:
    scores, common_spec, diag = proj.transform_frame(raw["intensity"][100], raw["wavelengths"], "6B")
    print("Causal scores shape:", scores.shape, "low_confidence:", diag["low_confidence"])
```

---

## 一键复现

原始 10 个 `.xlsb` 附件（含补发更新版附件 1）已随仓库托管于最外层 `Data/`，无需手动解压。在本目录（`src/Q1`）直接执行（运行环境 Python 3.13.2，依赖见 [requirements.txt](requirements.txt)）：

```powershell
# 1. 只读解析 10 个 .xlsb 原始附件，校验 Table 1（含更新版 Att 1 烟气）及分段/氧量时钟（~4.8 s）
python scripts/data_io.py --verify

# 2. 运行全 10 炉次全局 lam_t 对比、保正 C1xC2 重构、配对/保留第3种子验证、消融与 20 折 Q3 验证（~113 s，峰值 ~810 MiB）
python scripts/run_q1.py

# 3. 无截断渲染全部 15 张 300-DPI 图形（~40 s）
python scripts/plotting.py

# 4. 运行完全解耦独立校验（27.78M 连续中点、Bézier 凸包非负、6 源码指纹、Att 5 实盘回放、15 图完整性；~22 s）
python scripts/verify_artifacts.py

# 5. （可选）与队友 CYN 方案在同炉同窗口同隐藏点上逐项核对
python scripts/compare_cyn_q1.py
```

---

## 参考依据与 AI 使用透明说明

- **文献参考**（完整目录见 [q1_data_audit.md](q1_data_audit.md)）：Han et al. (2020, *IEEE TII*, USB4000 转炉炉口光谱背景)、Eilers & Marx (1996, *Stat. Sci.*, 非均匀 B-样条惩罚平滑)、Eilers (2003, *Anal. Chem.*, 带权稀疏平滑与缺失补值)、Currie et al. (2006, *JRSS-B*, 二维张量积样条数组)、Garcia (2010, *CSDA*, IRLS 鲁棒缺失重构)、Whitaker & Hayes (2018, *Chemom. Intell. Lab. Syst.*, 光谱去尖峰基线对照)。
- **AI 协作披露**：本目录建模方案评审、核心求解代码、独立校验与文档整理过程使用了 Antigravity 与 OpenAI Codex（`gpt-6.2-astra` / `gpt-6.2-sol`）协同完成，并经人工节点审批（决策日志见 [methods/Q1/q1_decisions.jsonl](methods/Q1/q1_decisions.jsonl)）。正式提交参赛论文时请按 2026 APMCM 组委会要求如实披露 AI 工具使用情况。
