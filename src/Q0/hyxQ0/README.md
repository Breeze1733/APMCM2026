# Problem B, Module Q0 | HYX 无时间戳未知缺口定位、多变量弹性轨迹对齐与时间基准重构

> **定位说明**：Q0 是面向 2026 APMCM Problem B 的**数据预处理与时间基准重构专项模块**（官方赛题含 Q1–Q3，本模块专为解决以附件 5 `6C02057` 为代表的“无绝对时间戳、未知样本缺失位置”预处理难题，并为论文“数据预处理”章节与 Q1/Q2/Q3 时间基准提供权威期刊方法学支撑与非循环验证闭环）。Q0 使用 Q1 的工作簿读取器解析原始附件，由 Q0 负责分段与校时。

| 队友任务 | 入口文件 |
|---|---|
| 阅读最终中文建模交接报告（可直接改编为论文“数据预处理”章节） | [q0_handoff_report.md](q0_handoff_report.md)、[q0_data_audit.md](q0_data_audit.md)、[q0_independent_verification.json](results/q0_independent_verification.json) |
| 查阅四套件 272 案例盲删压测、门控判定与传感退化结果 | [q0_blind_deletion_benchmark.csv](results/q0_blind_deletion_benchmark.csv)、[q0_benchmark_summary.json](results/q0_benchmark_summary.json)、[q0_endpoint_loss.csv](results/q0_endpoint_loss.csv) |
| 查阅附件 5（15 处大跨度突发）与全 10 炉双索引缺口清单 | [q0_att5_gap_inventory.csv](results/q0_att5_gap_inventory.csv)、[q0_all10_gap_inventory.csv](results/q0_all10_gap_inventory.csv) |
| 查阅跨模态地标互证、训练轴因子灵敏度与 $O_{\text{ratio}}$ 检查 | [q0_cross_modal_corroboration.json](results/q0_cross_modal_corroboration.json) |
| 对接 Q1/Q2 离线时间基准并核查 Q3 在线因果红线 | [q0_timebase_handoff.json](results/q0_timebase_handoff.json) |
| 查看全部 6 张 300-DPI 论文级诊断图件 | [总览与模板](figures/fig_q0_01_all10_missingness_and_templates.png)、[Att 5 规整路径与缺口热图](figures/fig_q0_02_att5_warping_paths_and_gap_heatmap.png)、[四套件盲删压测](figures/fig_q0_03_blind_deletion_4mode_benchmark.png)、[窗口畸变与 P0 失效边界](figures/fig_q0_04_slope_distortion_and_p0_failure_boundary.png)、[跨模态地标与 O_ratio 互证](figures/fig_q0_05_cross_modal_corroboration_and_landmarks.png)、[Att 5/6 局部突发双索引精诊](figures/fig_q0_06_att5_att6_zoomed_burst_diagnostics.png) |
| 核对假设、方法卡与人工审批决策记录 | [model_assumptions.md](planning/model_assumptions.md)、[q0_method_card.md](methods/Q0/q0_method_card.md)、[q0_decisions.jsonl](methods/Q0/q0_decisions.jsonl)、[symbol_table.md](planning/symbol_table.md) |

Q2 直接读取 [预处理数据包](results/q0_preprocessed_segments.npz)。它保存十炉全部 12 个记录段的行号、耗氧和烟气观测、段内时间轴、节拍上下界和缺口掩码。运行完整 Q0 流程会导出此包，也可在仓库根目录单独运行 `python -B src/Q0/hyxQ0/scripts/timebase_q0.py` 从原始附件重建。

## 0.5 s 网格校准结果

运行 `python -B src/Q0/hyxQ0/scripts/report_half_second.py` 从原始附件重建 Q0 连续时钟，再把每段的全部观测按原顺序放到半秒网格。在固定起点和取整后的终点之间，每格最多一条记录，并使相对连续时钟的逐行时间位移平方和最小。第 5、7 炉的断点后记录各自成段，段内从 0 s 计时。

- [校准汇总](results/q0_half_second_calibration_summary.csv) 每段一行，列出名义时长、连续校准时长、半秒网格时长、推断空格占比和平均供氧流量。主吹段对应 `segment_id=0`。
- [逐行映射](results/q0_half_second_row_mapping.csv) 通过附件号和原始序号 `sequence` 回查观测。时间列 `grid_seconds` 等于 `tick × 0.5`，`empty_slots_before` 记录与上一条观测之间的空格数。空格位置由模型推断。
- 三张配图展示[十炉时长与逐行位移](figures/half_second/01_duration_and_shift.png)、[主吹段供氧流量](figures/half_second/02_main_blow_oxygen_flow.png)和[第 5 炉空格分布](figures/half_second/03_heat05_empty_slots.png)。

## 从仓库根目录一键复现

使用 Python 3.13.2 及 [requirements.txt](requirements.txt) 中的现有科学计算栈（零新增依赖），从仓库根目录 `e:\00 Code\APMCM2026` 依次执行：

```powershell
# 1. 运行全 10 炉对齐、四套件 272 案例盲删/退化/已知真值基准、跨模态互证与结果导出（冷启 ~40 s，热启 ~37 s，峰值内存 < 500 MB）
python -B src/Q0/hyxQ0/scripts/run_q0.py

# 2. 渲染全部 6 张 300-DPI 论文级诊断图件（约 8.5 s）
python -B src/Q0/hyxQ0/scripts/plotting_q0.py

# 3. 运行完全解耦的独立校验脚本（不导入生产评分器，执行 68 项独立审计并刷新 q0_independent_verification.json）
python -B src/Q0/hyxQ0/scripts/verify_q0.py
```

> **关于 `verify_q0.py` 退出码说明**：`verify_q0.py` 严格执行零掩饰审计。68 项检查中全部数据指纹、零泄漏、删氧/删行扰动 `0.0 s` 不变性、一对一事件复算、127,116 项物理窗口畸变核对、Att 5/6 物理核查、已知真值反例及 6 张 300-DPI 图件均 **`PASS`（63 项）**；另有 **4 项诚实标示为 `FAIL`**（导致脚本返回退出码 `1` 以防静默忽略）：① `1.0 s` vs `0.5 s` 网格不变性在部分多变量/F1 离散边界组上超容差（377 组中 245 通过、127 未过、5 不可评）；② 常数氧量压力反例中 5 个含氧方法按设计返回显式 `unresolved` NaN 占位（全部 8,946 条可行输出路径零 NaN）；③ 加权融合在单调投影前的诊断中间曲线含局部回退（投影后全部 8,946 条最终路径严格单调非减）。详见 [q0_handoff_report.md](q0_handoff_report.md) 与 [q0_independent_verification.json](results/q0_independent_verification.json)。

## 目录结构索引

```text
src/Q0/hyxQ0/
├── README.md                              本总入口索引
├── requirements.txt                       Python 依赖清单（沿用现有环境）
├── q0_data_audit.md                       全 10 炉缺失形态审计与 6+3 篇权威文献核验报告
├── q0_handoff_report.md                   Q0 队内建模交接报告（paper-out 口径）
├── planning/
│   ├── session_config.json                会话配置、只读边界与算力预算
│   ├── symbol_table.md                    Q0 统一符号表（继承 Q1/Q2 口径）
│   ├── model_assumptions.md               8 项经阶段 B 审批锁定的模型假设清单
│   └── parse/problem_parse.json           Q0 工程任务定义、硬约束与 Q1/Q2/Q3 接口
├── methods/Q0/
│   ├── q0_method_card.md                  双情景角色化方法筛选卡（采纳 Codex Astra 审查）
│   ├── q0_decisions.jsonl                 阶段 B 人工审批决策日志（D-Q0-001..003）
│   └── probes/risk_probe_summary.json     选法前全 9 炉 LOO 风险探针摘要
├── scripts/
│   ├── io_q0.py                           原始工作簿读取、SHA-256 与光学波段比
│   ├── benchmark_q0.py                    四套件盲删/黑窗/非均匀稀疏/传感退化与合成真值引擎
│   ├── features_q0.py                     严格先掩码后仅保留行变换 + 排氧独立输入契约
│   ├── templates_q0.py                    零泄漏留一模板 + 训练轴/炉役池/双网格构建器
│   ├── align_q0.py                        P0(+混叠审计)/O2-Inv/O2-DTW/P1/COW/B0/Multisynchro
│   ├── score_q0.py                        一对一事件匹配、5/10/20s 物理窗口畸变与留出地标互检
│   ├── run_q0.py                          端到端复现与冷热耗时/峰值内存监控入口
│   ├── plotting_q0.py                     6 张 300-DPI 论文级诊断图件生成器
│   └── verify_q0.py                       完全解耦独立校验脚本（不导入 score_q0.py）
├── results/
│   ├── q0_blind_deletion_benchmark.csv    272 案例（6,188 行）全量评测结果表
│   ├── q0_benchmark_summary.json          门控判定、网格不变性、训练轴/炉役敏感性与算力记录
│   ├── q0_endpoint_loss.csv               端点缺失专项测试子表（494 行）
│   ├── q0_att5_gap_inventory.csv          附件 5 双索引缺口清单（247 行边 / 15 处大突发）
│   ├── q0_all10_gap_inventory.csv         全 10 炉双索引缺口清单（1,430 行边 / 754 更新区间）
│   ├── q0_cross_modal_corroboration.json  留出模态地标互检、阶段置乱与 O_ratio 核查
│   ├── q0_timebase_handoff.json           10 炉离线时间基准交接契约（含 Q3 在线禁用红线）
│   └── q0_independent_verification.json   68 项独立解耦审计明细报告
└── figures/
    ├── fig_q0_01_all10_missingness_and_templates.png
    ├── fig_q0_02_att5_warping_paths_and_gap_heatmap.png
    ├── fig_q0_03_blind_deletion_4mode_benchmark.png
    ├── fig_q0_04_slope_distortion_and_p0_failure_boundary.png
    ├── fig_q0_05_cross_modal_corroboration_and_landmarks.png
    └── fig_q0_06_att5_att6_zoomed_burst_diagnostics.png
```
