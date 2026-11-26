# 符号表（Q1 火焰光谱异常剔除与连续重构，v2）

| 符号 | 含义 | 单位 / 量纲 | 索引 / 取值范围 | 备注 |
|---|---|---|---|---|
| $h \in \{1,\dots,10\}$ | 炉次编号（Attachment 1–10） | 无量纲 | `6B`: $h\in\{1..4\}$；`6C`: $h\in\{5..10\}$ | 双光谱仪波长标定不同 |
| $N_t^{(h)}, N_\lambda$ | 时间帧数、单帧波长通道数 | 帧、个 | $N_t^{(h)}\in[775, 1555]$，$N_\lambda = 2047$ | 全部 10 炉次 $N_\lambda=2047$ |
| $k, t_k^{\text{nom}}, t_k^{\text{O}_2}$ | 行序号、名义时间、局部氧量时钟物理时间 | 无量纲、$\text{s}$、$\text{s}$ | $t_k^{\text{nom}}=0.5(k-1)$；Att 5/7 含尾部停吹断点 $k_{\text{bp}}$ | Q1 坐标口径待阶段 B 确认 |
| $\lambda_j^{(g)}$ | 炉组 $g\in\{\text{6B},\text{6C}\}$ 第 $j$ 通道标定波长 | $\text{nm}$ | `6B`: $[340.535,1027.963]$；`6C`: $[339.390,1023.303]$ | 非均匀 $\Delta\lambda_j\in[0.285,0.377]\text{ nm}$，最大列偏移 $4.712\text{ nm}$ |
| $\Omega_{\text{common}}$ | 跨炉组公共物理波长重采样区间 | $\text{nm}$ | $[340.535, 1023.303]\text{ nm}$ | 供 Q1→Q3 对齐重采样使用 |
| $I_{k,j}^{(h)}$ | 原始离散光强观测值（16 位整型 ADC 计数） | 计数（题面 Table 1 标称 $\text{W/cm}^2$） | $I_{k,j}^{(h)} \in [93, 65535]$ | $c=65535$ 为 16 位饱和截断上限 |
| $\hat{I}^{(h)}(t,\lambda)$ | 连续重构二维火焰光谱均值曲面 | 同 $I$ | $C^2$ 分段连续（停吹断点处允许分段/断层） | 显式三次 B-样条/可分离低秩样条表达 |
| $\mathcal{F}^{(h)} \in \{0..255\}^{N_t\times N_\lambda}$ | 独立位掩膜（允许异常重叠，不互相覆盖） | uint8 bitmask | `bit0`: 饱和 `65535`；`bit1`: 精确重复边缘列；`bit2`: 主热坏点(`6C` col 118)；`bit3`: 次级固定模式(`6C` col 1150)；`bit4`: Tier-2 像元级异常；`bit5`: Tier-3 帧级告警(advisory) | 显式落盘，保留事件精确坐标 |
| $\sigma(I)$ | 经验异方差工作离散尺度 | 同 $I$ | $\sigma(I)=\sqrt{\sigma_0^2+g\max(I,0)}$ | 统一评价无量纲指标 `RMSE/σ` 与 IRLS 尺度 |
| $r$ | 路线 B 可分离低秩连续样条的模态秩 | 无量纲 | 留出 CV 优选（探针 `Att 4: 12`, `Att 6: 20`） | $\hat{I}(t,\lambda)=\sum_{m=1}^r \hat{c}_m(t)\hat{v}_m(\lambda)$ |
| $\hat{c}_m(t), \hat{v}_m(\lambda)$ | 第 $m$ 阶连续时间系数样条、连续波长模态样条 | $\hat{c}_m\hat{v}_m$ 同 $I$ | 三次 B-样条（$\hat{c}_m$ 兼容非均匀时间轴，$\hat{v}_m$ 轻惩罚保护窄峰） | 对应惩罚系数 $\eta_t, \eta_\lambda$ |
| $\mathbf{\Lambda}$ | 饱和/大块缺失帧的方差先验贝叶斯岭矩阵 | 无量纲 | $\mathbf{\Lambda}=\operatorname{diag}(\bar{\sigma}^2/\operatorname{Var}(\tilde{c}_m))$ | 抑制宽带饱和外推时高阶模态过冲 |
| $V_{\text{train}}(\lambda)$ | Q3 因果接口专用的训练折共享空间基底 | 无量纲 | 仅在训练炉次上拟合冻结，严禁混入测试炉次 | 实时单帧因果投影 $\tilde{c}_t=(V^T W_t V+\mathbf{\Lambda})^{-1}V^T W_t I_t$ |
