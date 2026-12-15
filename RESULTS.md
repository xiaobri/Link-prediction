# 实验结果

**[当前报告 · 第十二轮实验矩阵、无标签标准化、GraphMixer 与推理耗时](ROUND12.md)**

[论文正文](paper/cicai/paper.pdf) · [逐种子结果与区间](paper/cicai/supplement.pdf) · [复现步骤](round12/README.md)

等步数迁移的 Base、Pooled、Paths、Wide 和 Rank 宏平均 MRR 为 0.613250、0.657714、0.663190、0.650689 和 0.647792。在线标准化后，冻结 Rank 的重复边 MRR 在 Coin 上超过 Recency，在 Flight 上接近，在 Review 上差距扩大。YouTube 的 GraphMixer 对照中，Pooled 相对 Paths 增加 0.002198。

## 历史实验

| 报告 | 主要比较 |
|---|---|
| [第十一轮](ROUND11.md) | 独立单图和等步数迁移的原始比较 |
| [第十轮](ROUND10.md) | 联合训练中扩大记录池和学习权重的贡献，附旧版三种子迁移 |
| [第九轮](ROUND9.md) | 四条候选记录与早池化、逐条编码 |
| [第八轮](ROUND8.md) | 三图共享模型与时间特征 |
| [第七轮](ROUND7.md) | TGB v2 的按图训练与外部对照 |
| [第六轮](ROUND6.md) | 时间与历史特征 |
| [第五轮](ROUND5.md) | tgbl-wiki-v2 |
| [第四轮](ROUND4.md) | 多图与未知负采样比例 |
