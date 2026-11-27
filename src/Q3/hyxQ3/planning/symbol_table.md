# 符号表（Q3 双模态时序信息融合与实时烟气预测）

> 口径说明：严格继承并统一对齐 [Q1 符号表](../../../Q1/planning/symbol_table.md) 与 [Q2 符号表](../../../Q2/planning/symbol_table.md) 的炉次、分段、时间轴、光谱与耗氧/烟气记号，新增 Q3 物理不变光谱表征、跨模态时延对齐目标、在线因果融合观测器及合并/分组集成符号。

| 符号 | 含义 | 单位 / 量纲 | 索引 / 取值范围 | 备注 |
|---|---|---|---|---|
| $h \in \{1,\dots,10\}$ | 炉次编号（Attachment 1–10） | 无量纲 | `6B`: $h\in\{1..4\}$；`6C`: $h\in\{5..10\}$ | 全 10 炉均含有效 `CO₂/CO` 监督目标（含更新版 Att 1） |
| $g(h)\in\{\text{6B},\text{6C}\}$ | 炉组 / 光谱仪行政标识 | 分类 | `6B` (4 炉)、`6C` (6 炉) | 注意 Att 6 (`6C02058`) 虽属 `6C` 炉组，其光学包络接近 `6B` 模态 |
| $s \in \{0, 1\}$ | 连续吹炼分段编号 | 无量纲 | `seg 0` 主吹（10 炉）；`seg 1` 停吹尾段（Att 5, Att 7） | 严禁跨停吹断点插值或滤波 |
| $k,\; t_k^{\text{nom}},\; t_k^{\text{Q0}}$ | 观测行序、在线名义接收时间、Q0 离线半秒校准物理时间 | 无量纲、$\text{s}$、$\text{s}$ | $t_k^{\text{nom}}=0.5k$（段内局部） | **$t_k^{\text{Q0}}$ 仅限训练折对齐与离线评测，严禁进入在线测试推理** |
| $\Omega_{\text{common}}$ | 跨炉组公共重叠波长区间 | $\text{nm}$ | $[340.535, 1023.303]\text{ nm}$ | 继承自 Q1；剔除热坏道（`6B col 1412`, `6C col 118`） |
| $I_{\text{dark}}(k)$ | 帧级 UV 暗底估计 | 计数（标称 $\text{W/cm}^2$） | $I_{\text{dark}}(k)=\operatorname{median}_{\lambda\in[345,395]\text{ nm}} I_{k,\lambda}$ | 无状态单帧物理去暗底（`6B≈508–542`, `6C≈653–725`） |
| $E_{k,\lambda}$ | 去暗底真实火焰辐射光强 | 同 $I$ | $E_{k,\lambda}=\max(I_{k,\lambda}-I_{\text{dark}}(k),0)$ | 消除双光谱仪电子暗底漂移 |
| $\tilde{b}_{k,m}$ | 20 宽波段（30 nm/带）归一化相对谱形 | 无量纲 | $m\in\{1..20\}$，覆盖 $[400,1000]\text{ nm}$，$\sum_m \tilde{b}_{k,m}=1$ | 抗 `6B/6C` ~1 nm 峰漂、抗 `1.6–2×` 光强量级漂移 |
| $r_{\text{RB}}, r_{\text{NR}}, r_{\text{Na}}, r_{\text{K}}, \bar{\lambda}_k$ | 物理色温波段比、宽窗 Na/K 谱线突出度、辐射质心波长 | 无量纲、$\text{nm}$ | 全部严格单帧因果计算 | 宽窗覆盖 Na `586–592.5 nm`、K `763.5–772.5 nm` 免疫峰漂 |
| $\mathbf{z}_{k}^{(f)}$ | Q1 折内冻结 `CausalSpectralProjector` 单帧模态得分 | 原生模态尺度 | 16 维，仅用当前训练折冻结空间基底 | 严禁读取 Q1 离线双边重构曲面 |
| $\mathbf{x}_k^{\text{A}},\; \mathbf{x}_k^{\text{B}},\; \mathbf{x}_k^{\text{C}}$ | 模式 A（纯光谱）、模式 B（光谱+因果耗氧）、模式 C（双模态融合）在线因果特征向量 | 混合（标准化） | 仅依赖 $0\le j\le k$ 历史帧与训练折冻结参数 | 满足前缀截断与未来帧篡改最大绝对差 $=0.0$ |
| $\tau_k^{(f)}$ | 第 $f$ 折留一炉冻结 Q2 物理活塞流时延 `fold_D1_plug` | $\text{s}$ | $\tau_k^{(f)}=\tau_0^{(f)}+\dfrac{V_{\text{eff}}^{(f)}}{\max(q_{\text{O}_2}(t_k)+q_0^{(f)}, q_{\min})}$ | 离线训练/评测目标对齐使用折内冻结 `fold_D1_plug` 防泄漏 |
| $y_{\text{CO}_2}(t_k+\tau_k^{(f)}),\; y_{\text{CO}}(t_k+\tau_k^{(f)})$ | 时刻 $t_k$ 炉内真实反应对应的未来到达烟气瞬时流量真值 | $\text{m}^3/\text{s}$ | 仅在 $t_k^{\text{Q0}}+\tau_k^{(f)} \le t_{\text{end}}^{\text{Q0}}$ 有效支撑内评分 | 吹炼末期超出观测窗的点透明标注覆盖率，不做外推伪造 |
| $\hat{\mathbf{y}}_{\text{soft}}(k)$ | 无探头实时软测量预测（Mode A 或 Mode B） | $\text{m}^3/\text{s}$ | $\hat{\mathbf{y}}_{\text{soft}}(k)\in\mathbb{R}_{\ge 0}^2$ | 独立实时输出，不依赖滞后烟气输入 |
| $\hat{\mathbf{b}}_k,\; P$ | 因果 Smith 观测器偏差状态、烟气探头间歇采样周期 | $\text{m}^3/\text{s}$、$\text{s}$ | $P\in\{0.5, 30, 60, 120\}\text{ s}$ 及末期关停情景 | 当探头在 $t_k$ 采样时用 $y_{\text{obs}}(k)-\hat{\mathbf{y}}_{\text{soft}}(k-\Delta k_\tau)$ 因果更新 $\hat{\mathbf{b}}_k$ |
| $w_{k,i},\; \sigma_{\text{ens}}(k)$ | 在线因果相似度专家权重、专家加权标准差分歧度 | 无量纲、$\text{m}^3/\text{s}$ | $\sum_{i\neq h} w_{k,i}=1,\; w_{k,i}\ge 0$ | $w_{k,i}$ 仅由当前炉因果光学前缀签名决定；$\sigma_{\text{ens}}$ 作为实时置信度指标 |
