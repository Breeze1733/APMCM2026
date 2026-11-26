# B 题第二问 · 转炉耗氧、排放与烟气时滞（CYN）

[第二问建模报告](第二问建模报告.pdf) · [十炉六曲线图集](results/signals/curves/atlas.pdf) · [分流量答案](参考复核/综合方案/shared_flow_answer.csv)

报告第 5–6 节给出供氧变化后的时滞估计和独立检验，第 7 节分析从记录开始到气体持续上升的时间。依据题设“流量越高、时滞越短”，共同模型在 4.0、4.8、5.5 m³/s 下分别估计为 47.7、39.7、34.7 s。十炉数据无法唯一识别现场输运时间；固定时滞在整炉留出检验中的误差略低。

## 给论文和编程队友的入口

| 要找的内容 | 文件 |
|---|---|
| 第一炉版本、十炉编号和最终排放量 | [输入文件及 SHA-256](results/signals/sources.csv) · [逐炉结果](results/heat_summary.csv) |
| 六类连续曲线和可用于第三问的重建数据 | [半秒序列](results/signals/series.csv) · [连续模型折点](results/signals/knots.csv) · [按炉次导出的图](results/signals/curves/) |
| 累计耗氧与两种烟气流率、两种累计排放的关系 | [四项关系图](results/relations/oxygen_gas_response.pdf) · [十炉响应节点](results/relations/oxygen_response_knots.csv) · [验证结果](results/relations/loho_summary.csv) |
| 各流量档的实际支持和最终模型 | [分档观察](参考复核/综合方案/window_bins.csv) · [分流量答案](参考复核/综合方案/shared_flow_answer.csv) · [留一炉检验](参考复核/综合方案/shared_validation.csv) · [综合结论](参考复核/综合方案/综合结论.md) |
| 方向与误对齐检验 | [错配对照和已知 30 s 延迟的人工测试](参考复核/综合方案/direction_control.csv) |
| 启动响应与离线对齐 | [启动阈值事件](results/lag/onset_markers.csv) · [启动剂量模型](results/lag/flow_delay.csv) · [离线情景表](results/lag/nominal_alignment.csv) |

时间 `t` 以首行起算，单位为秒。氧表 `oxygen` 和两种累计排放 `e_co2`、`e_co` 的单位为 m³；氧枪流量 `q` 和两种气体流率 `co2`、`co` 的单位为 m³/s。第 5、7 炉有记录段界，插值和时间对齐均按相同的 `heat` 和 `segment` 进行。第三问做留一炉评估时，时滞参数仅用训练炉估计。

## 从仓库数据复算

在本目录执行下列命令。默认输入是[仓库根目录的 Data](../../../Data/)。其中 `Attachment 1. Heat No. 6B03205.xlsb` 就是组委会补发的第一炉，SHA-256 为 `8c73aaefadb9c8d8c3f83b193d9b4583dcfdfb239446c69b7eacd4120820783c`。程序同时核对题面表 1 的四行烟气值。其余九炉也记录在输入清单中。

```powershell
python -m pip install -r requirements.txt
python reproduce.py
```

实测环境为 Windows、Python 3.12.10。该命令从共享的十份工作簿重算序列、排放、关系曲线和时滞，运行独立检验并重新作图。可用 `--data "数据目录"` 指定原始附件位置。第一次抽取后，`--from-raw` 可复用在本地生成的三通道摘录。

附加的炉口光谱对照使用随包的[亮度序列](results/optical/brightness.csv)及其[输入清单](results/optical/source.csv)。如需重新提取该列，可在 [cynQ1](../../Q1/cynQ1/) 生成十个 `data/surfaceNN.npz` 后，从本目录执行 `python scripts/optical_check.py --refresh`。

## 重新编译报告

[建模稿](第二问技术报告.md)生成[LaTeX 源码](第二问建模报告.tex)，图表沿用当前包内路径。已附编译好的 PDF。重排需要 Pandoc、XeLaTeX、latexmk、BibTeX、ctex 和报告模板指定的字体。

```powershell
python reproduce.py --report-only
```

用 `python reproduce.py --with-report` 可顺序完成数值重算、作图和排版。
