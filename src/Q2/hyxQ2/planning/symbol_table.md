# 符号表（Q2 耗氧/烟气连续重构、关系分析与动态时延建模）

> 口径说明：继承并严格对齐 [Q1 符号表](../../Q1/hyxQ1/planning/symbol_table.md) 的炉次、分段与时间坐标记号，新增 Q2 耗氧流率、烟气流量/累计量及动态管输时延符号（已根据独立技术审查意见修正碳气总量与表观氧通量代数口径）。

| 符号 | 含义 | 单位 / 量纲 | 索引 / 取值范围 | 备注 |
|---|---|---|---|---|
| $h \in \{1,\dots,10\}$ | 炉次编号（Attachment 1–10） | 无量纲 | `6B`: $h\in\{1..4\}$；`6C`: $h\in\{5..10\}$ | 继承自 Q1；含官方更新版 Att 1 |
| $s \in \{0, 1\}$ | 连续吹炼分段编号 | 无量纲 | Att 5 (`751\|752`) 与 Att 7 (`1434\|1435`) 含 $s=1$ 尾段；其余仅 $s=0$ | 停吹断点处严格分段，严禁跨断层桥接 |
| $k, t_k^{\text{nom}}, t_k^{\text{O}_2}, t_k^{\text{phys}}$ | 行序号、名义时间、Q1 氧量时钟、Q2 非循环单量子估计物理时间 | 无量纲、$\text{s}$ | $t_k^{\text{nom}}=0.5(k-1)$；$t_k^{\text{phys}}$ 限离线重算，保留前两者作敏感性对照 | 多量子丢行跨度使用邻近 12 个 `1 s` 单节拍中位流率定标 |
| $V_{\text{O}_2}^{\text{raw}}(k)$ | 原始离散累计耗氧量观测 | $\text{m}^3$ | $[0.00, 3601.39]$（部分炉次起始非零，保持绝对仪表读数） | 含 ~1 s PLC 阶梯保持与丢行多倍跳变（Att 6 `192\|193` $\Delta V=23.55\text{ m}^3$；Att 5 `47\|48` $\Delta V=34.02\text{ m}^3$） |
| $\tilde{q}_{m}$ | 清洁单 1 s PLC 节拍直接流率观测 | $\text{m}^3/\text{s}$ | $\tilde{q}_m = \Delta V_m / 1.0\text{ s}$，典型值 $1.85\text{–}4.85$ | 不依赖先验 $t^{\text{O}_2}$ 反演，杜绝循环论证 |
| $\hat{V}_{\text{O}_2}(t), \hat{q}_{\text{O}_2}(t)$ | 连续累计耗氧量、连续氧枪流量 | $\text{m}^3$、$\text{m}^3/\text{s}$ | $\hat{V}_{\text{O}_2}$ 单调非减，$\hat{q}_{\text{O}_2}(t)=d\hat{V}_{\text{O}_2}/dt \ge 0$ | 主候选区间积分型 I/M-样条严格满足微积分闭合 |
| $q_{\text{CO}_2}^{\text{raw}}(k), q_{\text{CO}}^{\text{raw}}(k)$ | 原始离散 $\text{CO}_2$、$\text{CO}$ 瞬时流量观测 | $\text{m}^3/\text{s}$（题面 p.3） | $\text{CO}_2\in[0,24.55]$；$\text{CO}\in[0,63.79]$ | 存在台阶保持平台；Att 1 与 O₂ 同步率仅 `49.0%/48.9%` |
| $\hat{q}_{\text{CO}_2}(t), \hat{q}_{\text{CO}}(t)$ | 连续重构 $\text{CO}_2$、$\text{CO}$ 瞬时流量 | $\text{m}^3/\text{s}$ | $\hat{q}_{\text{CO}_2}(t)\ge 0,\;\hat{q}_{\text{CO}}(t)\ge 0$ | 双向保阶跃异常过滤 + 非负三次 B-样条（分通道独立更新中点） |
| $\hat{Q}_{\text{CO}_2}(t), \hat{Q}_{\text{CO}}(t)$ | 连续累计 $\text{CO}_2$、$\text{CO}$ 排放量 | $\text{m}^3$ | $\hat{Q}_g(t)=\int_{t_0}^t \hat{q}_g(s)\,ds$，单调非减 | 由 $\hat{q}_g$ 在检测器时间解析原函数严格积分，段间归零重计 |
| $\hat{q}_{\text{C,gas}}(t)$ | 碳氧化物总体积流率 | $\text{m}^3/\text{s}$ | $\hat{q}_{\text{C,gas}} = \hat{q}_{\text{CO}_2} + \hat{q}_{\text{CO}}$ | 在同体积口径下严格消去纯 $\text{CO}\leftrightarrow\text{CO}_2$ 二次燃烧分配迁移 |
| $\text{PCR}(t)$ | 炉内二次燃烧比（Post-Combustion Ratio） | 无量纲 | $\text{PCR}(t)=\hat{q}_{\text{CO}_2}/\hat{q}_{\text{C,gas}}$（低总量接近噪底时掩码） | 区分吹硅造渣（Stage I）、主脱碳（Stage II）与末期（Stage III） |
| $\hat{q}_{\text{O,gas}}(t)$ | 烟气表观带走氧通量 | $\text{m}^3/\text{s}$ | $\hat{q}_{\text{O,gas}}=\hat{q}_{\text{CO}_2}+0.5\,\hat{q}_{\text{CO}}=\tfrac{1}{2}\hat{q}_{\text{C,gas}}(1+\text{PCR})$ | **注：固定总碳通量时仍随 $\text{PCR}$ 线性变化**；反映表观碳氧当量通量 |
| $\eta_{\text{O}}(V)$ | 阶段表观氧量转换增益 $K(V_{\text{norm}})$ | 无量纲（题面口径） | 实测分段体积比 $\text{I}:2.775\text{–}3.851$；$\text{II}:6.542\text{–}7.726$；$\text{III}:6.914\text{–}8.371$ | 区分瞬时拟合增益与分段累计体积比两种定义 |
| $\tau_{\text{ss}}(q_{\text{O}_2}),\;\tau_{\text{real}}(t)$ | 稳流管输死区时延、变流量真实滞后 $t-t_{\text{src}}(t)$ | $\text{s}$ | $\tau_{\text{ss}}(q_{\text{O}_2})=\tau_0+\dfrac{V_{\text{eff}}}{q_{\text{O}_2}+q_0}>0$，$d\tau_{\text{ss}}/dq_{\text{O}_2}<0$ | 区分死区时延、积分映射真实滞后与叠加一阶混合 $T_{\text{lag}}$ 后响应滞后 |
| $t_{\text{src}}(t_{\text{det}}),\;t_{\text{det}}^{\text{fwd}}(s)$ | 后向源时刻映射、前向到达时刻 | $\text{s}$ | $t_{\text{src}}=F^{-1}(F(t_{\text{det}}-\tau_0)-V_{\text{eff}})$；$t_{\text{det}}^{\text{fwd}}(s)=\tau_0+F^{-1}(F(s)+V_{\text{eff}})$ | **前向真实到达时刻依赖未来流量**，Q3 在线推理必须仅用条件因果时程 |
