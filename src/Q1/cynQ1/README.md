# B 题第一问 · 转炉火焰光谱重建

| 队友要做什么 | 直接打开 |
|---|---|
| 写论文，查看模型、公式和检验 | [建模报告 PDF](第一问建模报告.pdf) · [可编辑 LaTeX](第一问建模报告.tex) |
| 选图，查看每炉光谱 | [十炉图册](十炉连续三维光谱图.pdf) · [单炉插图](figures/) |
| 核查修补了哪些点 | [98 点明细](results/modified_points.csv) · [28 个优先待查点](robustness/Q1/新资料复核/priority_points.csv) |
| 接续第二、三问 | [第 1 炉补正后的过程数据](results/heat01_process_corrected.csv) · [数据更正说明](数据更正说明.md) |

十炉按统一规则修补 98 个疑似孤立尖刺，14,805 个顶格读数另行标记。28 个优先待查点仅用于敏感性分析。第 1 炉采用补发中文附件，光谱与旧版逐点一致，烟气数据已经补齐。

阅读 PDF、查看图表无需安装软件依赖。重算时在本目录执行下方命令，先用 `python -m pip install -r requirements.txt` 安装 Python 依赖，并按 [原始附件说明](data/README.md) 放置两个源文件。原始附件、生成的全量矩阵和编译缓存由本目录的 Git 忽略规则排除。

## 使用结果

本次复核覆盖两批共 54 张参考截图。发布版本对支撑充分的标点采用“局部谱形 + 同炉有界六阶谱估计”各半补值。冻结后的 20 个窗口中，单点 MAE 由 102.55 降至 87.73，小块由 110.13 降至 89.77。另增加连续两帧同通道脉冲筛查、固定突出通道与过程断点标志。十炉原始数据未命中新增成对判据。[七组材料的核验与取舍](参考建议核验.md)

|想查看的内容|入口|
|---|---|
|98 个点的原序号、波长、原值、修补值及四邻读数|[异常点明细](results/modified_points.csv)|
|各炉抽样数量、坐标范围、缺失、重复及数据摘要|[附件审计表](results/audit.csv)|
|每炉修补数与上限数|[处理结果](results/reconstruction.csv)|
|检测、遮挡、时间抽稀和谱峰保护检验|[独立检验记录](robustness/Q1/q1_robustness_report.md)|
|线性插值和顺序保形三次插值在相同坐标的比较|[另外 20 个窗口的对照](results/interpolant_comparison.csv)|
|升级后的有界秩 6 融合与原局部补值的同点误差|[分形状对照](robustness/Q1/notes_review/published_rank_holdout_summary.csv)|
|实际波长和强度节点，可供后续建模|[数据目录](data/) 中的 `surface01.npz` 至 `surface10.npz`|
|可编辑报告及参考文献|[LaTeX 主文件](第一问建模报告.tex)、[补值效果对照表](rank_validation_table.tex) 与 [BibTeX 文献库](ref.bib)|

每份曲面包含 `heat_id`（炉号）、`t`（距本炉首帧的秒数）、`wavelength`（nm）、`intensity`（修补后节点，行对应时间、列对应波长）、`mask`（是否被判为需要修补）、`flags`（0 保留、1 无效观测、2 疑似孤立尖刺）和 `ceiling`（原始读数等于 65,535）。图中强度沿用题面表 1 的 W/cm²，附件未提供独立辐射标定。顶格区域的真实强度仍有不确定性。

同一炉的 [质量标志](robustness/Q1/notes_review/quality_summary.csv) 与曲面坐标完全一致。文件 `robustness/Q1/notes_review/qualityNN.npz` 中，`recurrent_channel` 按波长标出 835.887 nm 或 383.293 nm，`after_process_transition` 按时间标出附件 5 和 7 的过程转折点及其后的记录。它们用于选择分析区间和检查特定波长，不能视为确定失效的观测。复现这些标志可运行 `python robustness/Q1/notes_review/channel_and_phase_quality.py`。

生成 data/surface01.npz 至 surface10.npz 后，在本目录启动 Python 即可查询连续曲面。例如下面这点不在原始网格上，输出约为 3193.67。

```python
import sys
import numpy as np
sys.path.insert(0, "scripts")
from reconstruct import evaluate_surface

with np.load("data/surface01.npz") as heat:
    value = evaluate_surface(heat["t"], heat["wavelength"], heat["intensity"],
                             t_query=100.25, wavelength_query=765.5)
    print(float(value))
```

查询一组时间和波长时，可传入能广播的数组。查询矩形网格时传入 `times[:, None]` 和 `waves[None, :]`。超出本炉采样域会抛出 `ValueError`。跨炉比较时取共同物理波长，附件 1–4 与附件 5–10 的标定不同。实时预测另需处理双侧时间窗口带来的未来信息。

## 复现

在此目录执行。实际运行环境为 Python 3.12.10，NumPy 2.5.1，SciPy 1.18.0，pandas 3.0.5，Matplotlib 3.11.1，pypdf 6.14.2。读取二进制工作簿的程序按本题中实际出现的记录类型实现，独立用 LibreOffice 对照了附件 1 和 5 的全部光强、波长及序号。

```powershell
python scripts/prepare.py --source data/Data.7z
python scripts/probe.py
python scripts/reconstruct.py
python scripts/validate.py
python robustness/Q1/notes_review/validate_published_rank.py
python robustness/Q1/notes_review/validate_published_rank.py --extra
python scripts/compare_interpolants.py
python scripts/inspect_results.py
python scripts/plot_spectra.py
latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir=build 第一问建模报告.tex
Copy-Item -LiteralPath 'build/第一问建模报告.pdf' -Destination '第一问建模报告.pdf'
```

本目录默认读取 `data/Data.7z` 与同目录的补充原簿。如把工程复制到另一台电脑，首个命令改成 `python scripts/prepare.py --source "本机的Data.7z路径"`，也可以传解压后的工作簿目录。解压使用 7z 或可读取 7z 的系统 tar。本 Git 版附报告、图册、完整修补表及源码。首次查询曲面或重跑计算，先用官方 Data.7z 完成数据准备和重建。报告重编译需要 XeLaTeX、ctex、BibTeX、latexmk 及工程内的 figures 和 ref.bib。

## 参考依据

- Zhang 等使用与本题同型号的 USB4000 观测转炉炉口火焰并区分稳定、非稳定光谱特征。这里借鉴的是保留两类结构的考虑。[Ironmaking & Steelmaking, 2021](https://doi.org/10.1080/03019233.2021.1889907)
- An 等在工业转炉上以 0.5 s 间隔同步记录炉口光谱和烟气，论文第 2.2–2.3 节讨论复合光谱的变化来源。本问没有引入其脱碳预测模型。[Applied Sciences, 2026](https://doi.org/10.3390/app16063059)
- Schulze 与 Turner 用光谱向及时空向的一致局部突变识别 Raman 光谱尖刺。本问使用双方向证据这一判别思想，背景、对比度尺度和修补公式均针对本题定义，也未对异常点的成因作物理定名。[Applied Spectroscopy, 2014](https://doi.org/10.1366/13-07216)
- USB4000 制造商手册第 2 页列明绝对辐照度标定可选，第 19 页列出 16 位 A/D，对应附件中 65,535 上限的判断。[Ocean Optics 原版手册](https://www.oceanoptics.com/wp-content/uploads/2024/12/USB4000-Operating-Instructions.pdf)
- 用户提供的 2020A 项目 `src/pipeline.py` 中的 `calibrate` 函数按时段留出检验，2026A 最终支撑材料版 `main.tex` 的“数值误差与收敛性检验”在共同输出位置比较方法。用到的是验证设计。B 题的模型、参数和数值都由本题数据计算。

本件为 AI 生成的队内技术参考，模型选择、代码、检验、图表和报告均由 OpenAI Codex（GPT-6）参与完成。未记录队员独立复核或采纳。正式参赛时应如实说明实际使用情况，遵守组委会关于独立完成核心工作的要求。[2026 APMCM 组委会 AI 工具使用规定](https://m.saikr.com/contest/notice_detail/50212)

从原始数据复现时，把补发的“附件1.炉号-6B03205.xlsb”与英文原包 Data.7z 一同放入 data/。程序将优先使用补充簿，并校验其内容摘要。
