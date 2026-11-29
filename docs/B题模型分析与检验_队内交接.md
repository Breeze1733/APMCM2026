# B 题模型分析与检验｜队内交接

**正文采用两图一表，先写误差分析，再写灵敏度分析。** 图 1 比较十炉，回答模型换炉后预测得怎样。图 2 追踪图 1 中误差最大的第 1 炉，解释 CO 误差出现的阶段、方向和幅度。表 1 回到十炉，检验两种模型的平均精度排序对烟气到达时刻有多敏感。下文的图 1、图 2、表 1 均为本节暂称，排入论文时使用全文自动编号。

**与全文衔接。** Q2 给出从炉口到分析仪的输运时延，Q3 利用这个时延预测气团到达时的 CO₂ 和 CO 流量。Q3 章先介绍模型、跨炉组合、总体误差与探头降频。随后将模板中的 `Sensitivity Analysis` 改为 *Prediction Error and Sensitivity Analysis*。本节两图一表都比较关闭探头时的两种预测器。A 仅用光谱，B 使用光谱和耗氧。关闭探头使两者都依靠软预测，便于把逐炉误差和评分时刻对应起来。团队在设计模型时已审阅这十炉的部分结果，后续评价章应将泛化结论限定于这批留炉回放。材料对应 Q3 定稿 `635da75` 和论文版本 `33e08ac`。[第三问定稿交接](../src/Q3/q3_handoff_report.md) · [论文现稿](../paper/main.tex)

## 一、误差分析

**英文小节名**　*Prediction Errors across Heats and Blowing Stages*

### 图 1　十炉预测误差

**图前。** 先说明每折用九炉训练、留出一整炉。两模型在相同的发出时点预测同一目标，按同炉、同段到达时刻 ±0.5 s 内最近的实测读数评分，等距取早。十炉主吹段有 12,538 个可评发出时点，对应 11,228 条不同实测读数。每炉先计算平均绝对误差（MAE），十炉等权汇总。引出图时请读者留意误差最高的炉次，并比较同一炉在两种预测器下的误差。[评价口径](../src/Q3/q3_data_audit.md)

**画法。** 从逐炉评分表取 `period=inf`、`shutoff=False`、`condition` 为 `Mode A` 和 `Mode B` 的 `measured_mae`。按 `heat` 和 `gas` 配对。左右面板分别画 CO₂、CO，横轴均为炉号 1–10，纵轴为 MAE（m³/s），两面板可分别定标、均从零开始。每炉用一组相邻点和细连接线表示 A、B，图例用 *Spectrum only*、*Spectrum + oxygen*。两张图沿用同一配色，A 用蓝色，B 用赭红色。建议图题为 *Prediction error by held-out heat*。[逐炉评分](../src/Q3/results/q3_final_by_heat.csv)

**图后。** CO₂ 的 MAE 在十炉中均随模型从 A 换到 B 而下降。CO 则有 7 炉下降，第 3、4、10 炉上升。第 1 炉在两模型下均有最大的 CO 误差，A、B 分别为 **11.832、7.804 m³/s**，均高于各自的十炉平均值 **5.205、4.559 m³/s**。因此选择第 1 炉作困难案例，下一张图追问其最大偏差出现在哪里。这里比较的是两种完整预测器，输入和拟合方式都发生了变化。[总体评分](../src/Q3/results/q3_final_metrics.csv)

### 图 2　第 1 炉中吹阶段的 CO 对照曲线

**图前与图题。** 用全主吹段作背景，以浅色阴影标出中吹阶段。正文可写 *Heat 1 had the largest CO error under both models. Figure~\\ref{fig:heat1-co} compares the predictions with analyzer readings over the main blow and highlights the middle stage.* 建议图题为 *Measured and predicted CO flow in Heat 1*，标签用 `fig:heat1-co`。

**画法与复核。** 附录 A 的 Python 可以直接作图。关键是同一张图上有两种时间，都要落在分析仪时间轴上。

1. **实测曲线。** 打开第 1 炉的参考帧，取 `segment == 0`。黑色实线以分析仪实测时间 `t` 为横轴，以 `gas[:, 1]` 为纵轴。保留整段原始读数和烟气流量的单位 m³/s。[第 1 炉参考帧](../src/Q3/results/reference/frames/heat_01.npz)
2. **两条预测曲线。** 取同炉相同发出行上的 `h01_stage4_mode_a_soft[:, 1]` 和 `h01_stage4_final_b_soft[:, 1]`。只画主吹段且 `match >= 0` 的 1,414 个发出时点，横坐标用每个预测的预计到达时刻 `dest`。A 画蓝色虚线，B 画赭红色实线。保留逐帧起伏，横轴标 *Time at gas analyzer (s)*。每个预测只用一次 Q2 的时间映射。[模型 A 逐帧预测](../src/Q3/results/models/frames_mode_a.npz) · [模型 B 逐帧预测](../src/Q3/results/models/frames_mode_b.npz)
3. **中吹阴影。** 先在发出行上按累计耗氧量 **600 ≤ volume < 2,400 m³** 选出中吹，再将这些行的首末 `dest` 作为阴影边界。第 1 炉中吹的可评发出时刻从 **167.0 至 547.5 s**，对应图上的分析仪时刻为 **204.84 至 584.07 s**。在图前正文或图注中写明浅色区域代表中吹阶段。
4. **图后数字。** 对每个可评发出行 $i$，用「预测 CO − `gas[match[i], 1]`」计算残差。中吹有 **752 个可评预测**，对应 **725 条不同实测读数**。与定稿一致，每个预测计一次。同一实测读数可匹配多个预测，黑线仍按原测量时刻各画一次。[定稿评分实现](../src/Q3/scripts/common_q3.py)

**图后怎么分析。** 先指认曲线差距最清楚的部分，再用 MAE 和有符号偏差解释。中吹前段黑线迅速上升，蓝色虚线一度保持在较低水平，赭红线较早跟随上升。到中吹高流量平台，两条预测都低于实测。以下英文可直接改入正文。

> Early in the shaded interval, the spectrum-only prediction remained low as measured CO flow rose. The spectrum-plus-oxygen model followed the rise more closely, although both models underestimated the high-flow plateau. Over the 752 scored predictions in the middle stage, the CO MAE fell from 17.33 to 12.17 m³/s. The mean signed error also moved toward zero, from −16.59 to −12.17 m³/s. Even so, the second model underpredicted CO at 746 of these times.

这一段最值得保留的判断是**误差幅度缩小，低估仍持续**。若需量化图中的上升段，可引用一个更具体的区间。发出时累计耗氧在 **600 至不足 1,200 m³** 的 252 个预测中，A、B 的 CO MAE 分别为 **30.01、15.39 m³/s**。这是中吹的前一部分。该炉被选中是因为全炉误差最大，这些时段特征只用于解释第 1 炉。

**过渡到灵敏度分析。** 图 2 中，每个预测与哪一条烟气读数比较，取决于 Q2 估计的到达时刻。在进入下一节时把问题转回十炉，建议用 *Both predictions were scored at arrival times estimated by the transport model. We therefore examined whether shifting the scoring time changed their relative accuracy across the ten heats.* 这一过渡提出新的检验问题，不对第 1 炉低估的物理原因作推断。

## 二、Q3 预测误差对烟气到达时刻的敏感性

**建议小节名**　*Sensitivity to Gas Arrival-Time Alignment*

这项检验连接了两问。Q2 在氧枪流量 4.74 m³/s 处，用校准时钟和名义时钟得到的时延分别为 **36.70 s、40.87 s**，相差约 **4.18 s**。Q3 的独立光谱检验也显示，24 种光谱摘要、气体和去趋势组合中，每种至多一炉同时通过相关峰阈值和 Q2 时延区间两项条件。由此选 **±5 s** 作为局部压力测试的量级，增加 **±2.5 s** 观察变化方向。各档均是 0.5 s 采样步长的整数倍。这个范围体现一项已观察到的校时差异，不能解释为时延的 95% 区间。[Q2 双时钟结果](../src/Q2/results/q2_validation_summary.json) · [Q3 独立时滞检验](../src/Q3/q3_handoff_report.md)

**操作口径。** 冻结十折已保存的 A、B 预测、训练时使用的输运参数和每个预测的发出时刻。设原定到达时刻为 $d_i$，把用于评分的时刻改为 $d_i+\delta$。正偏移对应较晚的烟气读数。每档按原规则在同炉主吹段重新匹配实测行。只保留五档都有匹配的同一批发出时点，在各炉内计算 MAE，再对十炉等权。先验证零偏移在原完整样本上逐行复现匹配，并复现 A、B 两模型全部 40 个“炉次 × 气体 × 模型”的 MAE。

**表前。** 表 1 以 0 s 行为参照，比较各列误差变化，并检查同一气体的 A、B 排序是否反转。五档共同保留 **11,813** 个发出时点。表内 0 s 行也在这批共同样本上评分，因此和第一节用完整 12,538 个时点得到的均值略有差异。

**表 1　不同到达时刻偏移下的十炉等权 MAE（m³/s）**　英文表题可用 *Prediction error under shifts in gas arrival time*。

| 评分时刻偏移 δ（s） | A · CO₂ | B · CO₂ | A · CO | B · CO |
|---:|---:|---:|---:|---:|
| −5.0 | 1.914 | 1.395 | 5.035 | 4.545 |
| −2.5 | 1.892 | 1.366 | 5.053 | 4.539 |
| 0 | 1.876 | 1.354 | 5.079 | 4.547 |
| +2.5 | 1.868 | 1.363 | 5.113 | 4.562 |
| +5.0 | 1.870 | 1.393 | 5.160 | 4.595 |

**表后。** 在这五个评分偏移下，B 对两种气体的十炉平均 MAE 均低于 A。相对 0 s，B 的 CO₂、CO 平均 MAE 最大绝对变化分别为 **0.040、0.048 m³/s**。该排序在此次局部扰动下保持一致。逐炉看，B 的 CO 误差低于 A 的炉数随偏移为 **7、7、6、6、6**。在零偏移时，图 1 完整样本上 CO 改善了 7 炉，表 1 共同样本上改善了 6 炉。论文应把稳定的结论落在十炉平均排序上。受缺行影响，第 5 炉由原先的 553 个可评时点降到共同样本中的 234 个，该炉结论限于仍可匹配的时段。[主吹段原始覆盖](../src/Q3/results/q3_data_coverage.csv)

这里改变的是**评价时使用的烟气读数时刻**。它回答固定预测对到期配对误差的敏感程度。若要评估另一套输运时延用于训练和实时反馈后的效果，还要重建训练标签、重训并回放观测器。正文用 *arrival-time alignment* 描述本表，保留“固定预测”和“共同样本”两个条件。

## 三、其他已有检验放在哪里？

下列安排供执笔队友定位已有材料。

- **Q0 数据预处理。** 盲删试验检验已知缺口能否恢复，第 5 炉说明实际记录的覆盖不足。[Q0 交接报告](../src/Q0/q0_handoff_report.md)
- **Q1 光谱重建。** 三档时间平滑惩罚、留出干净像元、注入异常、模拟饱和和钠钾峰保真均已有对应结果，留在光谱重建章。人工饱和试验有参考值，真实顶格后的峰高仍属于估计。[Q1 检验结果](../src/Q1/results/q1_validation_metrics.json)
- **Q2 烟气时延。** 将整炉重抽样得到的区间和留一炉误差保留在时延小节。固定时延加混合、流量相关时延加混合的残差 RMSE 分别为 0.5386、0.5377 m³/s，后者在 8 炉略优。增加流量依赖带来的平均改善较小。[Q2 时延比较](../src/Q2/results/delay_models_loho.csv)
- **Q3 组合与探头降频。** 组合策略比较可以用一句配对结果回应题意。全局合并与光谱相似度专家组合的 CO 平均 MAE 分别为 5.205、5.196 m³/s，差异全部来自第 2 炉，其余九炉持平。探头降频保留在 Q3 的应用结果中。相对 0.5 s，15 s 档的 CO₂、CO 平均 MAE 增幅分别为 7.78%、9.71%，各有 8 炉、6 炉满足增幅至多 10% 的条件。按定稿的“十炉平均增幅至多 10%，且至少八炉各自达标”，两气体共用探头时，已测档位仅 0.5 s 达标。[组合比较](../src/Q3/results/q3_cross_heat.csv) · [周期结果](../src/Q3/results/q3_cadence.csv)

**有额外算力才补的实验。** 若团队还要回答“两种气体共用探头时，能否比每 0.5 s 读取一次更稀”，优先补 **2、5、10 s** 三档。沿用 B+C 的十折划分，在训练折内按定稿规则选观测器参数，分别回放四个起始相位，比较读取占比、十炉等权 MAE 增幅和达标炉数。0.5–15 s 之间目前没有这些档位的实验结果。它们影响降频建议，前两节的成稿可直接使用已有结果。

## 附录 A　生成图 2

在仓库根目录执行，需要 NumPy 和 Matplotlib。脚本导出矢量 PDF，打印的 MAE、平均有符号残差和低估次数用于核对图后文字。

```python
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

root = Path("src/Q3/results")
with np.load(root / "reference/frames/heat_01.npz") as z:
    t, dest, match = (z[k] for k in ("t", "dest", "match"))
    segment, volume = z["segment"], z["volume"]
    observed = z["gas"][:, 1]  # CO; column 0 is CO2

valid = (segment == 0) & (match >= 0)
middle = valid & (volume >= 600) & (volume < 2400)
assert valid.sum() == 1414 and middle.sum() == 752
assert np.all(np.diff(dest[valid]) > 0)
assert np.all(segment[match[valid]] == 0)
assert np.max(np.abs(t[match[valid]] - dest[valid])) <= 0.5

fig, ax = plt.subplots(figsize=(7.0, 3.25), layout="constrained")
ax.axvspan(dest[middle][0], dest[middle][-1], color="#EDEAE0", zorder=0)
main = segment == 0
ax.plot(t[main], observed[main], color="#222222", lw=1.35, label="Measured CO")
series = [
    ("frames_mode_a.npz", "h01_stage4_mode_a_soft", "Spectrum only", "#286489", "--"),
    ("frames_mode_b.npz", "h01_stage4_final_b_soft", "Spectrum + oxygen", "#AD4A29", "-"),
]
for filename, key, label, color, style in series:
    with np.load(root / "models" / filename) as model:
        assert np.array_equal(model["h01_match"], match)
        prediction = model[key][:, 1]
    ax.plot(dest[valid], prediction[valid], color=color, linestyle=style, lw=1.05, label=label)
    error = prediction[middle] - observed[match[middle]]
    print(label, "MAE", np.abs(error).mean(), "bias", error.mean(), "underpredictions", (error < 0).sum())

ax.set(xlabel="Time at gas analyzer (s)", ylabel="CO flow rate (m³/s)", xlim=(0, t[main][-1]))
ax.set_ylim(bottom=0)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False)
fig.savefig("q3_heat1_co_arrival.pdf")
plt.close(fig)
```

## 附录 B　复核逐炉 MAE 与时间偏移表

以下代码在仓库根目录执行，只读取最终预测、参考帧和 CSV。需要 Python 与 NumPy。运行后输出五档共同样本规模、两模型的时间偏移表，以及第 1 炉中吹阶段的平均有符号残差和 MAE。脚本中的气体顺序均为 CO₂、CO。正文取三位小数，逐炉是否改善按未舍入数值判断。

```python
from pathlib import Path
import csv
import numpy as np

root = Path("src/Q3/results")
offsets = [-5., -2.5, 0., 2.5, 5.]
models = {"Mode A": ("a", "stage4_mode_a_soft"), "Mode B": ("b", "stage4_final_b_soft")}
def matched(t, query):
    right = np.searchsorted(t, query).clip(0, len(t)-1)
    left = (right-1).clip(0)
    near = np.where(abs(t[left]-query) <= abs(t[right]-query), left, right)
    valid = np.isfinite(query) & (query >= t[0]) & (query <= t[-1]) & (abs(t[near]-query) <= .5)
    return np.where(valid, near, -1)
with (root/"q3_final_by_heat.csv").open(encoding="utf-8-sig") as f:
    lookup = {(int(r["heat"]), r["condition"], r["gas"]):float(r["measured_mae"]) for r in csv.DictReader(f) if r["condition"] in models}
scores = {name: [] for name in models}
counts = []
for h in range(1,11):
    with np.load(root/"reference"/"frames"/f"heat_{h:02}.npz") as z:
        rows = np.flatnonzero(z["segment"]==0)
        t, dest, gas = (z[k][rows] for k in ("t","dest","gas"))
        assert np.all(np.diff(t)>0)
        matches = np.array([matched(t,dest+d) for d in offsets])
        original = z["match"][rows]
        assert np.array_equal(np.where(matches[2]>=0,rows[matches[2]],-1),original)
        common = (matches>=0).all(axis=0)
        counts.append((len(rows),(original>=0).sum(),common.sum()))
        for name,(kind,field) in models.items():
            with np.load(root/"models"/f"frames_mode_{kind}.npz") as model:
                assert np.array_equal(model[f"h{h:02}_match"][rows],original)
                pred = model[f"h{h:02}_{field}"][rows]
            e0 = pred[original>=0] - gas[matches[2,original>=0]]
            np.testing.assert_allclose(abs(e0).mean(axis=0), [lookup[h,name,g] for g in ("CO2","CO")],rtol=0,atol=1.e-10)
            if h==1:
                vol=z["volume"][rows][original>=0]
                mid=(vol>=600)&(vol<2400)
                print(h,name,"bias",e0.mean(axis=0),"mid_bias",e0[mid].mean(axis=0),"mid_mae",abs(e0[mid]).mean(axis=0),"n",mid.sum())
            diff = pred[None,common,:]-gas[matches[:,common]]
            scores[name].append(abs(diff).mean(axis=1))
print("Counts per heat (issued, reference, common)", counts)
print("Counts across all heats", np.sum(counts, axis=0))
for name, s in scores.items():
    print(name,np.mean(s,axis=0))
    print("peak abs change from zero gas",np.abs(np.mean(s,axis=0)-np.mean(s,axis=0)[2]).max(axis=0))
print("B beats A by heat", (np.array(scores["Mode B"]) < np.array(scores["Mode A"])).sum(axis=0))
```
