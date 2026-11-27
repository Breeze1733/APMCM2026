# 符号表（Q0 无时间戳未知缺口定位、多变量弹性轨迹对齐与时间基准重构）

> 口径说明：严格继承并对齐 [Q1 符号表](../../Q1/hyxQ1/planning/symbol_table.md) 与 [Q2 符号表](../../Q2/hyxQ2/planning/symbol_table.md) 的炉次、分段与物理时钟记号，新增 Q0 多变量弹性轨迹对齐（DTW / COW / Multisynchro）、无泄漏参考模板、规整路径与缺口定位诊断符号。

| 符号 | 含义 | 单位 / 量纲 | 索引 / 取值范围 | 备注 |
|---|---|---|---|---|
| $h \in \{1,\dots,10\}$ | 炉次编号（Attachment 1–10） | 无量纲 | `6B`: $h\in\{1..4\}$；`6C`: $h\in\{5..10\}$ | 严格只读复用 `data_io_q2.load_heats()`（含更新版 Att 1 与 SHA-256 校验） |
| $s \in \{0, 1\}$ | 连续吹炼分段编号 | 无量纲 | Att 5 (`751\|752`) 与 Att 7 (`1434\|1435`) 含停吹尾段 $s=1$；其余仅 $s=0$ | Q0 弹性对齐严格限制在主吹段 $s=0$ 内，严禁跨停吹断层桥接 |
| $k \in \{0,\dots,N_h-1\}$ | 主吹段内原始观测行序号（零起） | 无量纲 | 正常 9 炉 $N_h\in[1311,1479]$；Att 5 仅 $N_5=752$ | 原始附件无绝对时钟列，仅有顺序行号 |
| $t_k^{\text{nom}}, t_k^{\text{O}_2}, t_k^{\text{phys}}$ | 名义时间、Q1 氧量时钟、Q0 单变量 PLC 物理时钟 | $\text{s}$ | $t_k^{\text{nom}}=0.5k$；$t_k^{\text{phys}}$ 由 `timebase_q0.physical_clock()` 推出 | $t_k^{\text{phys}}$ 为单变量物理指示基准（路线 P0），同时提供大跳变上下界 $[t_k^{\text{lo}}, t_k^{\text{hi}}]$ |
| $\mathcal{T}_{-h},\; T_{\text{ref}}$ | 留一炉无泄漏参考炉集合及参考模板总时长 | 无量纲、$\text{s}$ | 全 9 密炉留一 $\mathcal{T}_{-h}=\{1..10\}\setminus\{5,h\}$ 或同组 `6C` 留一；$T_{\text{ref}}=\text{median}_{r\in\mathcal{T}_{-h}} T_r^{\text{phys}}$ | 严防测试炉自身进入模板造成信息泄漏 |
| $\tau_m \in [0, T_{\text{ref}}]$ | 参考模板均匀物理时间网格 | $\text{s}$ | $m=0,\dots,M-1$，步长 $\Delta\tau = 1.0\text{ s}$（或 $0.5\text{ s}$ 细网格） | 参考模板在归一化进度 $u=\tau/T_{\text{ref}}\in[0,1]$ 上按训练炉中位数合成 |
| $\mathbf{X}_h(k)\in\mathbb{R}^D$ | 第 $h$ 炉第 $k$ 行的标准化多变量特征向量 | 无量纲 | 全特征含 $[\tilde{V}_{\text{O}_2}, \tilde{q}_{\text{CO}_2}, \tilde{q}_{\text{CO}}, \tilde{q}_{\text{C,gas}}, \text{PCR}]$；盲氧模式剔除 $\tilde{V}_{\text{O}_2}$ | 各通道仅用单炉自身鲁棒分位数（如 $P_{95}$）缩放，避免引入测试炉外先验 |
| $\mathbf{R}_{-h}(\tau_m)\in\mathbb{R}^D$ | 留一参考模板特征轨迹 | 无量纲 | $m=0,\dots,M-1$ | 由 $\mathcal{T}_{-h}$ 各炉在物理时间进度 $u\in[0,1]$ 插值后逐点取中位数 |
| $\mathbf{w}=(w_1,\dots,w_D)$ | 多变量对齐通道权重向量 | 无量纲 | $w_d\ge 0,\;\sum_d w_d = 1$ | 显式区分含氧全通道权重与盲氧跨模态权重 |
| $j(k)\in\{0,\dots,M-1\},\;\hat{t}_k$ | 规整路径映射索引与弹性重构时间轴 | 无量纲、$\text{s}$ | 严格单调非减 $0\le j(0)\le j(1)\le \dots \le j(N_h-1)\le M-1$，$\hat{t}_k = \tau_{j(k)}$ | 满足保序性（无时间倒流），反映观测行在参考吹炼进程中的物理位置 |
| $\Delta \hat{t}_k = \hat{t}_{k+1}-\hat{t}_k$ | 规整路径诱导的相邻行估计时间步长（局部斜率） | $\text{s/row}$ | $\Delta \hat{t}_k \ge 0$ | 局部 $\Delta\hat{t}_k$ 异常抬升或窗口均值远高于标称 $0.5\text{ s/row}$ 即指示样本缺失/突发丢包 |
| $S_{\max},\;\lambda_{\text{step}}$ | 非对称带斜率惩罚 DTW 的最大单步物理跳幅与步长正则强度 | $\text{s}$、无量纲 | 按物理秒数定义步幅与带宽，采用“二次中心 + 凹对数尾”局部步长罚项（非线性尾 Huber） | 兼顾平直段停滞抑制与突发大缺口跨越，不可达终点严禁静默替换 |
| $K_{\text{seg}},\;\sigma_{\text{slack}},\;\alpha_{\text{L2}}$ | COW（Correlation Optimized Warping）分段数、松弛度与幅值锚定权重 | 无量纲 | 段目标 $r - \alpha_{\text{L2}}\,\text{MSE}$；阶段 C 同步对比纯相关（$\alpha_{\text{L2}}=0$）与锚定变体 | Tomasi et al. (2004) 扩展：结构性保证零局部停滞，同步汇报窗口缺失时长误差 |
| $s_{ab}=(\hat t_b-\hat t_a)/(t_b-t_a)$ | 物理窗口斜率畸变比（替代易受网格影响的连续停滞行占比） | 无量纲 | 在真值 `5 / 10 / 20 s` 窗口上计算 $s<0.25$、$s>4$ 时长占比、$|\log s|$ 分位数及最长塌缩真值时长 | 网格无关且跨方法（P0/DTW/COW/Multisynchro）完全可比；同步验证 `1.0 s` vs `0.5 s` 网格不变性 |
| `row_edge_id` / `plc_update_id` | 双层缺口区间索引（行边索引与 PLC 更新区间索引） | 无量纲 | 区分相邻两行 $(k, k+1)$ 与完整 PLC 正更新区间 $(u_m, u_{m+1})$ | 解决保持行（如 Att 6 `191->193` 跨越 `192` 保持行）跨方法区间口径错位问题 |
| $\hat{t}_k^{\text{O}_2\text{-blind}}$ | 完全不使用 `cum_o2` 的盲氧跨模态弹性时间轴 | $\text{s}$ | 仅由烟气 $[\tilde{q}_{\text{CO}_2},\tilde{q}_{\text{CO}},\tilde{q}_{\text{C,gas}},\text{PCR}]$（及可选光谱特征）反演 | 与纯靠 `cum_o2` 的 $t_k^{\text{phys}}$ 零共享观测通道，构成严格非循环独立互证 |
| $O_{\text{ratio}}(\hat{t})$ | 在时间轴 $\hat{t}$ 下积分烟气表观带走氧与累计耗氧之比 | 无量纲（题面口径） | $O_{\text{ratio}} = \dfrac{\int (\hat{q}_{\text{CO}_2}+0.5\,\hat{q}_{\text{CO}})\,d\hat{t}}{\Delta V_{\text{O}_2}}$ | 正常 9 炉为 `6.06–7.01`；Att 5 在 $t^{\text{nom}}$ 下崩塌至 `3.05`，在有效校正轴下应恢复至 `~6.0` |
| $\text{RMSE}_{\text{abs}},\;\text{RMSE}_{\text{rel}}$ | 绝对时间映射 RMSE 与尺度归一化进度 RMSE | $\text{s}$ | $\text{RMSE}_{\text{rel}}$ 将 $\hat{t}$ 缩放到真值总长后再比对 | 剥离跨炉天然时长差异（$\sigma_T\approx 14\text{ s}$），纯粹度量局部缺口规整精度 |
| $r_{\text{dens}},\;\text{F1}_{\text{gap}}$ | 局部缺失密度滑窗相关系数与大跨度缺口检出 F1 | 无量纲 | 对比滑窗均值 $\overline{\Delta\hat{t}}_k$ 与真值 $\overline{\Delta t}_k$，以及 $\Delta t\ge\theta_{\text{gap}}$ 缺口事件命中率 | 联合评价分布型抽稀定位与突发通信断流块定位能力 |
