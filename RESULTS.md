# 实验结果

**[当前报告 · 第十三轮路径压缩、跨图迁移与全局扩散](ROUND13.md)**

[论文正文](paper/cicai/paper.pdf) · [逐种子结果与区间](paper/cicai/supplement.pdf) · [复现步骤](round13/README.md)

本轮新增 235 个轻量模型。六张 TGB-Seq 图全量比较单图模型和 Smoothed-Count，另对固定候选列表比较 PPR 和等权融合。Flickr、YouTube 和 GoogleLocal 上的融合 MRR 分别为 0.753352、0.723549 和 0.682968。三图迁移实验同时报告纯源图与无标签在线标准化。详见[完整报告](ROUND13.md)。

## 历史实验

| 报告 | 主要比较 |
|---|---|
| [第十二轮](ROUND12.md) | 补充实验矩阵、无标签标准化、GraphMixer 与推理耗时 |
| [第十一轮](ROUND11.md) | 独立单图和等步数迁移的原始比较 |
| [第十轮](ROUND10.md) | 联合训练中扩大记录池和学习权重的贡献，附旧版三种子迁移 |
| [第九轮](ROUND9.md) | 四条候选记录与早池化、逐条编码 |
| [第八轮](ROUND8.md) | 三图共享模型与时间特征 |
| [第七轮](ROUND7.md) | TGB v2 的按图训练与外部对照 |
| [第六轮](ROUND6.md) | 时间与历史特征 |
| [第五轮](ROUND5.md) | tgbl-wiki-v2 |
| [第四轮](ROUND4.md) | 多图与未知负采样比例 |
