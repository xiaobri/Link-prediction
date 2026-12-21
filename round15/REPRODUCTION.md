# Revisiting Temporal Link Prediction through Structural Proximity 复现结果

[原论文与版本记录](https://arxiv.org/abs/2610.38385) · [复现对照 CSV](https://github.com/xiaobri/Link-prediction/releases/download/round15-ppr/ppr-comparison.csv) · [代码与运行步骤](README.md) · [本项目的扩展实验](../ROUND15.md) · [全部汇总文件](https://github.com/xiaobri/Link-prediction/releases/tag/round15-ppr)

本页复现 Fei 等人的 **Time-decay PPR**。原文数值来自[表 1 和表 2](https://arxiv.org/pdf/2610.38385#page=6)，按原表的 MRR × 100 除以 100。扩散步数、重启概率、半衰期、重复边聚合规则和历史刷新方式见[表 5 与其下方说明](https://arxiv.org/pdf/2610.38385#page=15)。我们固定论文给出的参数，独立实现评分，未重跑超参数搜索。

## 三张图使用完整官方测试候选

| 数据集 | 测试查询 | 原文 MRR | 按原文刷新方式复算 | 逐时间戳复算 |
|---|---:|---:|---:|---:|
| Flickr | 609,679 | 0.7193 | 0.719278 | 0.719278 |
| YouTube | 232,865 | 0.7056 | 0.705594 | 0.705594 |
| GoogleLocal | 43,546 | 0.6589 | 0.658857 | 0.678964 |

三项复算结果取四位小数均与原文一致。GoogleLocal 的批次从第一条测试事件起，先取 256 条事件，再扩展到最后一个时间戳结束。批内统一使用批次开始时的历史。这个实现保留了原文所述的时间戳边界，具体切批细节见[独立核查](../round13/PPR.md)。

GoogleLocal 仅改变历史刷新频率，就有 3,183 条查询的正例排名发生变化。后续扩展实验中各方法均采用逐时间戳刷新，比较基线为 0.678964。两个刷新方式的差异不能算作模型改进。

## 另 11 张图只做抽样核查

每图无放回抽取 4,096 条测试事件评分，保留所有更早的历史。原文一列来自完整测试，抽样结果仅用于检查数量级和分析协议差异。表中不计算相对原文的提升率。

| 数据集 | 原文 MRR | 本地抽样 MRR | 本地候选 | 原文刷新方式 |
|---|---:|---:|---|---|
| Yelp | 0.7228 | 0.725452 | 发布文件 | 约 2,048 条事件 |
| Taobao | 0.7181 | 0.725343 | 发布文件 | 约 2,048 条事件 |
| WikiLink | 0.8616 | 0.861480 | 发布文件 | 逐时间戳 |
| tgbl-review | 0.3703 | 0.378253 | 发布文件 | 逐时间戳 |
| tgbl-coin | 0.8129 | 0.828931 | 发布文件 | 约 2,048 条事件 |
| tgbl-flight | 0.8945 | 0.901782 | 发布文件 | 逐时间戳 |
| Wikipedia | 0.8917 | 0.896193 | 本地重建 | 逐时间戳 |
| Reddit | 0.8961 | 0.894756 | 本地重建 | 逐时间戳 |
| LastFM | 0.4666 | 0.462206 | 本地重建 | 逐时间戳 |
| UCI | 0.7880 | 0.787096 | 本地重建 | 逐时间戳 |
| Flights | 0.8615 | 0.859381 | 本地重建 | 逐时间戳 |

- 本地抽样统一逐时间戳刷新。Yelp、Taobao 和 tgbl-coin 与原文的刷新频率不同。抽样行号、候选重复和多重事件的处理见[六图输入说明](EXTRA_INPUTS.md)。
- 后五图在本地按 CRAFT 生成候选，验证与测试的负例位置均与 CRAFT 采样器逐一核对。没有取得 Fei 等人的原始候选文件。Flights 和 tgbl-flight 是两套独立数据。详见[采样与文件来源](SMALL.md)。
- 主图与附加图均采用正例并列平均名次的倒数，保留候选的原始顺序和重复位置。实现见 [CPU 扩散](flow.cpp)、[长步数 CUDA 扩散](LONG.md)和[独立快照检查](extra_audit.py)。

## 如何取得同一张表

仅复算前三图的 PPR 分数可以按[第十三轮步骤](../round13/PPR.md)生成完整面板，并运行文末的 GoogleLocal 批次检查。该步骤不需要训练 Sum8。重建全部 14 图对照表需要[第十五轮步骤](README.md)生成的两个汇总文件和上述批次检查。

```bash
python -m round15.paper_results
```

结果写入 `$LP_ROOT/runs/round15/ppr-comparison.csv`。文件中 `local_strict_mrr` 表示逐时间戳更新，`local_batch256_mrr` 只记录 GoogleLocal 的批次核查。空值表示未进行该项核查。

本次公布的复现范围限于时间衰减 PPR。窗口 PPR、原文的所有神经网络基线和附录实验均未作完整复现。Sum8、校准和邻居贡献分析属于本项目的[独立扩展](../ROUND15.md)。
