# 第三问文献笔记

- **炉口光谱作为过程输入**。Han 等用转炉炉口火焰光谱研究智能炼钢。第三问沿用这一传感思路，以当前帧和历史帧构建输入。烟气到达时刻另由 Q2 的输运模型给出，领先时间的证据见[第三问报告的时滞检验](../q3_handoff_report.md)。[Han et al., IEEE Transactions on Industrial Informatics, 2020](https://doi.org/10.1109/TII.2019.2948100)
- **跨炉谱形比较**。Barnes 等研究了单条近红外光谱的尺度和基线校正。Q3 借鉴单帧校正思路，以暗区扣底和相对波段特征减轻强度差异。原文的标准正态变量变换与本题采用的波段归一化有不同的定义。[Barnes et al., Applied Spectroscopy, 1989](https://doi.org/10.1366/0003702894202201)
- **按工况选择局部模型**。Fujiwara 等用相关性驱动的即时建模构造工业软测量。Q3 将“按当前工况寻找相关历史信息”的思路用于跨炉组合，以已到达的光谱估计相似度，并用留炉结果比较专家组合与全局模型。[Fujiwara et al., AIChE Journal, 2009](https://doi.org/10.1002/aic.11791)
- **用实测反馈维护软测量**。Kadlec 等综述了过程工业软测量的开发与维护。第三问针对烟气探头的延迟和间歇读取，将到达的实测值与对应气团的历史预测配对，以残差递推修正偏差。探头周期结论来自本题的回放试验。[Kadlec et al., Computers & Chemical Engineering, 2009](https://doi.org/10.1016/j.compchemeng.2008.12.012)
