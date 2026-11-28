# 第三问 · 优化 2

**[优化 2 实验报告](优化2实验报告.md)** 给出五档实测误差、光谱边际贡献、两路气体的周期判定与 GPU 核验。本目录接续 [v2 优化 1 报告](../Q3-hyx-v2/第三问优化1结果与影响说明.docx)，沿用 HYX 留一整炉和 Q2 积分输运到期定义。实验阈值、模型输入与评分边界见[运行前约定](stage2_protocol.md)。

## 复现顺序

在项目根目录运行。输入为十份原始 XLSB、队伍版本 aba3b7c 的 Q0–Q2 源码与冻结交接数据，以及 v1 的原实验脚本和校对表。重建的上游工作区、模型和计算日志均存放在本目录的 `scratch/`。

```powershell
.venv/Scripts/python.exe -B "Q3-最终优化/Q3-hyx-v3/scripts/reproduce_stage2.py"
.venv/Scripts/python.exe -B "Q3-最终优化/Q3-hyx-v3/scripts/run_stage2.py"
```

第一步用 `uv` 准备存档 Python 环境、重建上游输入、重放原程序并核对逐炉选参与旧结果。第二步在存档 CPU 环境生成对照，在项目环境用 CUDA 版 PyTorch 重算耗氧岭回归、观测器和 AR 选参与回放，以及 HGB 树推理。逐项核对通过后合并正式帧、评分、绘图。复跑需要 CUDA 设备和项目的 CUDA 版 PyTorch。仅需从归档预测重算汇总时，可直接以项目 Python 运行 [stage2_tables.py](scripts/stage2_tables.py) 和 [stage2_plot.py](scripts/stage2_plot.py)。

## 逐帧数据格式

[逐炉预测](results/stage2/frames/)以每炉一个压缩 NPZ 保存。每个发出行由文件对应的炉号、`segment` 和原始 `sequence` 标识，`t` 和 `dest` 为该段 Q0 时轴的发出和到期秒数。`match` 为命中的本炉原始读数下标（从 0 开始，−1 表示无匹配），`gas` 为该炉原始烟气读数。`curve` 和 `hyx_ok` 用于 HYX 插值口径。两列气体依次为 CO₂、CO，单位 m³/s。

`configs` 是 JSON 字符串，逐项给出配置标识、模型、名义读取周期、起始相位、末期关停及基础软模型。用配置标识加 `_pred`、`_read`、`_age` 读取该配置逐帧的输出、读取掩码与读数时效（名义秒）。观测器的时效从最近有效更新算起，烟气历史基线从最近读数算起。观测器的软预测可由同炉软模型配置取得。单炉单段的累计氧量见 `volume`，吹炼阶段编码 0、1、2 对应 <600、600–2400、≥2400 m³。
