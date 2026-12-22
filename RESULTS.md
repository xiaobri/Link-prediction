# 实验结果

## 论文复现 · Revisiting Temporal Link Prediction through Structural Proximity

[第十六轮 · 14 图全量结果](ROUND16.md) · [统一负采样、历史协议与复现命令](round16/README.md) · [下载全部结果 ZIP](https://github.com/xiaobri/Link-prediction/releases/download/round16-full/round16-results.zip) · [逐图 CSV 与离线交互图](https://github.com/xiaobri/Link-prediction/releases/tag/round16-full)

原先抽样的 11 张图现已完成全量测评，14 张图合计 22,190,087 条测试事件。按[论文](https://arxiv.org/pdf/2610.38385#page=6)的图类型与刷新设置复算，时间衰减 PPR 在 13 张图上与原文四位小数一致。UCI 复算为 0.788105，原文为 0.7880。

在严格历史和统一 100 个负例下，14 张图等权平均 MRR 为 0.757355（PPR）和 0.790363（加入历史计数与末跳贡献的融合模型）。[完整报告](ROUND16.md)另列按事件等权的结果，并分开比较历史刷新、抽样方式与负例数量的影响。

第十五轮保留[三图全量与十一图抽样对照](round15/REPRODUCTION.md)、[实验报告](ROUND15.md)、[复现命令](round15/README.md)及[当时的 CSV 与交互图](https://github.com/xiaobri/Link-prediction/releases/tag/round15-ppr)。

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
