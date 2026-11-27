# Q0–Q1 建模动机与选型依据

## Q0 · 用累计耗氧恢复离线时间轴

原表只有采集行序。把相邻行都当成相隔 0.5 s，会把缺行集中的工段压缩。借鉴指示变量同步，Q0 使用同一炉的累计耗氧作为进度参照。先从可辨识的 PLC 更新增量估计局部供氧流率，再用耗氧增量除以该流率，估计两次更新之间经过的时间。这样可以利用炉内供氧变化，同时避免把其他炉次的总时长当作本炉终点。连续时钟在各记录段内单独转为 0.5 s 网格，供 Q1、Q2 离线使用。 [IVS 文献笔记](../Q0/refer_paper/01_indicator_variable_synchronization.md) · [连续时钟实现](../Q0/scripts/timebase_q0.py) · [半秒网格实现](../Q0/scripts/half_second_grid.py)

留一单调耗氧模板反演提供了一个无需动态规划的含氧对照。含氧 DTW 和两块异步融合检验了弹性规整及跨模态信息的额外收益。时变氧量增益退化试验中，两块融合相对模板反演降误差 9.05%，低于 15% 门槛，洁净氧量下的额外误差也超过 0.50 s 门槛。现行基准因此保留这些固定方法分别比较。混叠条件下的时间尺度辨识由单独的压力测试检验。 [对照实现](../Q0/scripts/align_q0.py) · [留一基准与门控结果](../Q0/results/q0_benchmark_summary.json)

排除耗氧后，用行序和训练炉次的中位总时长构造线性基线，可以衡量形态对齐究竟增加了多少信息。分段线性 COW 在正向分阶段非均匀抽稀中将绝对时间 RMSE 从 48.861 s 降至 33.077 s，9 炉中胜出 7 炉，且 20 s 窗口缺失时长 MAE 同步下降。反向抽稀中的窗口误差反而上升。COW 的证据适用于特定抽稀情景下的阶段级对齐，平直平台上的单个缺口和炉次终点仍缺少独立辨识依据。排氧 DTW 与跨模态融合用于对照和地标互证。 [DTW 与 COW 文献笔记](../Q0/refer_paper/02_dtw_and_cow_elastic_alignment.md) · [Q0 完整结果与适用边界](../Q0/q0_handoff_report.md)

## Q1 · 用保正低秩样条重构连续光谱

光谱同时存在孤立尖峰、连续坏块和 16 位饱和截顶，Na/K 窄峰又携带物理信息。低秩分解利用跨帧重复出现的谱形，为坏块和截顶区提供邻近帧、未饱和翼区的约束。Route B 将饱和值作为删失观测，并在全分辨率波长网格拟合样条以保留窄峰。针对帧间插值可能产生的负光强，模型按记录段限制时间方向的 Hermite–Bézier 斜率，用非负控制网保证连续域非负，同时保持拟合后的节点谱。 [样条文献笔记](refer_paper/02_penalized_bsplines_and_2d_smoothing.md) · [异常与重构实现](scripts/reconstruct.py)

Route A 用 Hampel 异常处理和二维张量积样条给出同一重构任务的可运行基线。两条路线使用相同的留出点和人工异常夹具，比较干净点、孤立尖峰、连续坏块、人工宽带饱和和 Na/K 峰形保真。十炉人工宽带饱和试验中，Route A 的相对 L2 误差为 19.0%–57.6%，Route B 为 1.13%–4.77%。现行十炉结果均选 Route B，回退触发次数为 0。独立校验通过，并遍历了 27,778,542 个段内连续中点。正式论文可结合配对指标和非负性证明解释为何选择 Route B，再用末段 Na 翼区的消融说明其局限。 [配对验证实现](scripts/validate.py) · [配对指标](results/q1_validation_metrics.json) · [十炉汇总](results/q1_summary_table.csv) · [独立校验](results/q1_independent_verification.json) · [消融与局限](q1_handoff_report.md)

当前求解器在验收失败时可配对试验秩 28 的 Route B 和采用 IRLS 的 Route A。本轮十炉结果没有进入这一回退分支。早期粗波长网格 M3 已从候选中撤下，阶段探针和原始选型记录可查阅归档。 [求解与回退逻辑](scripts/run_q1.py) · [Q0 原方法卡](../backup/hyxQ0/methods/Q0/q0_method_card.md) · [Q1 原方法卡](../backup/hyxQ1/methods/Q1/q1_method_card.md)
