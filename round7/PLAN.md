# 第七轮实验方案 · Review、Coin、Flight

## 测试前固定的比较

在 TGB 三个正式榜单任务上，分别训练一个以有向历史为输入的基础模型 base 和一个加入多时间尺度统计及图特定特征的主模型 temporal。按图单独报告五个种子的平均测试 MRR 与样本标准差，不集成模型。训练和测试同一秒的观测一律等到所有查询都打分后再写入历史。任一图的测试结果均不用于调节该图或其他图的超参数。

| TGB 数据版本 | 训练事件 | 验证事件 | 测试事件 | 训练查询预算 | 每条负例数 |
|---|---:|---:|---:|---:|---:|
| tgbl-review-v2 | 3,413,837 | 730,784 | 728,919 | 131,072 | 100 |
| tgbl-coin-v2 | 15,966,659 | 3,421,416 | 3,421,411 | 262,144 | 20 |
| tgbl-flight-v2 | 47,043,612 | 10,099,015 | 10,026,943 | 262,144 | 20 |

- SHA-256 校验官方压缩包。按照 [TGB 源码](https://github.com/shenyangHuang/TGB/blob/0e12151485e3a61427a783d4f39f4a19d7735f4b/tgb/utils/pre_process.py)，在共享 ID 空间中逐行先源后目标按首次出现分配索引。节点编号的数值、候选列位置、当前评分或金额、当前航班属性均不用于评分。Review 和 Coin 只读取历史边权，0 按 1 处理后取 log2。
- 以时间的 70% 与 85% 分位点切分，边界时刻整体放入较早部分。只在训练期内抽取监督查询，保留所有历史事件更新记忆。训练期约前 60% 作为固定历史邻居池，其余部分按种子 1207 无放回抽样。按 [TGB 生成器](https://github.com/shenyangHuang/TGB/blob/0e12151485e3a61427a783d4f39f4a19d7735f4b/tgb/linkproppred/negative_generator.py) 的思路优先从该池无放回抽至多一半负例，按公开目标 ID 范围从池外均匀补足，排除同源同秒的所有正例。固定种子 914。
- 正式验证和测试使用官方预生成文件及 NegativeEdgeSampler，历史池特征以完整训练期为界。核对每一行候选的长度、ID、唯一性以及与同源同秒正例的互斥性。完全相同的源、目标、时间三元组共享一次预测，计算 [TGB Evaluator](https://github.com/shenyangHuang/TGB/blob/0e12151485e3a61427a783d4f39f4a19d7735f4b/tgb/linkproppred/evaluate.py) 指标前按行数还原。并列时先取平均排名再求倒数。
- 所有模型均为 64 维输入、隐藏层 96 和 48 的 SiLU 网络，第一层后 dropout 0.1。基本组把第 33 至 64 维标准化后置零。每个候选单独打分，在训练列表上用交叉熵优化。AdamW 前 9 轮学习率 0.003，后 3 轮 0.0006。Review 批量 512，另外两图批量 1,024。固定最后一轮，模型种子 0 到 4，特征缓存 float16，计算使用 float32 并允许 TF32。
- 次要指标为 Hits@1/3/10、首次和重复访问 MRR。本地差值先跨种子平均，再按事件数加权。以 Review 和 Flight 的日块及 Coin 的六小时块做 10,000 次配对重采样，报告描述性 95% 区间，不进行多重校正。外部论文的逐事件预测不可用，不做与外部方法的显著性检验。

## 时间特征

基础组含节点入度、出度、不同邻居数、正反向交互频次、历史前缀交互次数、最近及首次交互的时距等。主模型在此基础上加入以下两组信息。

1. 对目标节点流入、流出及节点对正反向访问共四种计数计算指数衰减。Review 的时间常数为 1、7、30、365 天，Coin 为 5 分钟、2 小时、1 天、30 天，Flight 为 1、3、14、90 天。
2. Review 根据用户最近 8 个不同目标计算历史商品共现和热度变化，并加入历史评分均值。Coin 汇总经最近目标连接的两跳交互、历史交易权重以及方向切换。Flight 统计前 1、2、3、6、7、14、21、28 日正反向航班次数，按自然日对齐以容纳小时偏移。两组一起消融，只解释整组增益。

## 复现

需要 Linux、支持 AVX2 和 F16C 的 x86-64 CPU、C++17 与 OpenMP、Python 3.10、PyTorch 2.4 和一张支持 CUDA 的显卡。实验时以 RTX A6000 单卡运行。建议至少预留 128 GiB 主机内存与 130 GiB 磁盘，内存紧张时按图依次执行。不需要前六轮的数据和权重。第三方源码、数据、缓存和模型放在单独的 LP_ROOT 目录。

```bash
set -euo pipefail
python -m pip install -r requirements.txt scikit-learn==1.7.2
export LP_ROOT="$(mktemp -d)"
git clone https://github.com/shenyangHuang/TGB.git "$LP_ROOT/TGB"
git -C "$LP_ROOT/TGB" checkout 0e12151485e3a61427a783d4f39f4a19d7735f4b
export PYTHONPATH="$LP_ROOT/TGB${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7
mkdir -p "$LP_ROOT/data/tgb"
./build.sh
./run_tests.sh
for NAME in review coin flight; do
    curl -fLsS --retry 3 "https://object-arbutus.alliancecan.ca/swift/v1/14c95234f6cd4a21a47deafe20cce2a7/tgb/tgbl-${NAME}-v2.zip" -o "$LP_ROOT/data/tgb/tgbl-${NAME}-v2.zip"
    python -m round7.data "$NAME" stream val
    python -m round7.prepare "$NAME" train val
    python -m round7.audit "$NAME" train val
    python -m round7.run "$NAME" smoke
    python -m round7.run "$NAME" train
    python -m round7.run "$NAME" val
    python -m round7.report "$NAME" val
done
```

冻结设置后执行全量测试。独立审计在每个面板上抽取 2,048 条查询，核查正例和一个轮换负例的 9 个历史特征。

```bash
for NAME in review coin flight; do
    python -m round7.data "$NAME" test
    python -m round7.prepare "$NAME" test
    python -m round7.audit "$NAME" test
    python -m round7.run "$NAME" test
    python -m round7.report "$NAME" val test
done
```

## 仅在验证集补充的对照

运行 `python -m round7.run review diagnose` 可在单独的五个模型中启用前 48 维输入，即基础特征与四个时间尺度的衰减计数，屏蔽各任务专用的最后 16 维。其他两图将 review 换为 coin 或 flight。该命令只在验证集计分，不参与主模型选择。主表沿用测试前锁定的 base 与 temporal。
