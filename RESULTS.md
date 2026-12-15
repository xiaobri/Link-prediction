# 实验结果

**[当前报告 · 第十一轮单图训练与等步数迁移](ROUND11.md)**

[论文正文](paper/cicai/paper.pdf) · [逐种子结果与区间](paper/cicai/supplement.pdf) · [复现步骤](round11/README.md)

五张图各自独立训练 Base、Pooled 和 Paths。Paths 在 Flickr 和 YouTube 上相对 Base 的 MRR 增益为 +0.026089 和 +0.015677。原三图留一图实验已按五个种子和 9,216 次更新重训，Paths、Wide、Rank 的迁移宏平均 MRR 分别为 0.663190、0.650689、0.647792。

## 历史实验

| 报告 | 主要比较 |
|---|---|
| [第十轮](ROUND10.md) | 联合训练中扩大记录池和学习权重的贡献，附旧版三种子迁移 |
| [第九轮](ROUND9.md) | 四条候选记录与早池化、逐条编码 |
| [第八轮](ROUND8.md) | 三图共享模型与时间特征 |
| [第七轮](ROUND7.md) | TGB v2 的按图训练与外部对照 |
| [第六轮](ROUND6.md) | 时间与历史特征 |
| [第五轮](ROUND5.md) | tgbl-wiki-v2 |
| [第四轮](ROUND4.md) | 多图与未知负采样比例 |
