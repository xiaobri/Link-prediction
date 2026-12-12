# 第六轮 · 从 Wiki 到 LastFM 和 Subreddit

## 测试前约定

目标是在两个额外的 TGB 数据集上检验同一套时序特征能否迁移，以及历史间隔和访问顺序能否进一步提升排序。固定以下三种模型，按图分别报告五次独立运行的结果。**唯一主模型是 patterns**。不按测试成绩选择变体、种子或轮次。

| 方案 | 训练来源 | 特征 |
|---|---|---|
| transfer | 第五轮 Wiki full 的五个冻结模型 | 原始 88 维及原归一化参数，在目标图上只更新历史 |
| base | 目标图 | 同样的 88 维，重新训练并计算归一化参数 |
| patterns | 目标图 | 88 维加 40 维历史转移和时间间隔统计 |

前两者用于区分直接迁移与目标图训练。后两者训练条件一致，可以比较新增整组特征的贡献。扩展模型的第一层参数随输入宽度增加。此设计不能分离每个特征的作用。两图在第四轮已有各 3,000 条自定义全目录评测查询落入本轮测试区间，均有历史接触。本轮首次对这两张图使用 TGB 官方完整评测，不能把它们称为完全独立的未见数据。

## 时间与候选

使用 [TGB 固定版本](https://github.com/shenyangHuang/TGB/tree/0e12151485e3a61427a783d4f39f4a19d7735f4b) 的 tgbl-lastfm 和 tgbl-subreddit，均为 v1。复用官方 ID 偏移和整秒截断，按时间 70% 和 85% 分位点切分。验证和测试使用默认的全量负例文件，LastFM 压缩包里的额外 100 负例版本不参与本实验。按 CSV 事件行加权，重复三元组保留。每条查询都排除同源同秒的其他正例。所有候选完成打分后才把同一秒的事件加入历史。

| 数据集 | 训练事件 | 验证查询 | 测试查询 | 目标数 |
|---|---:|---:|---:|---:|
| tgbl-lastfm | 905,172 | 193,965 | 193,966 | 1,000 |
| tgbl-subreddit | 470,713 | 100,867 | 100,867 | 984 |

训练时每图用固定种子 914 无放回选取 110,232 条查询，其余事件仍更新历史。每条训练查询取 128 个候选，包括正例、个人最近目标、全局近期目标和随机补足项。其他同时正例在损失中屏蔽，随机部分按剩余有效目录及实际有效随机数校正。模型为两层 96/48 隐藏单元的 SiLU 网络，dropout 0.1，AdamW 学习率 0.003，批大小 512，训练 20 轮，种子 0 到 4。训练和评测使用同一张 GPU。各目标图独立拟合，验证和测试均无梯度更新。

## 间隔与顺序

对于用户在时刻 t 的查询，取其上一次访问的目标和距今的间隔。考察所有用户从这个目标出发的最近 4,096 次转移，以及该用户自己最近 1,024 次转移。对每个候选统计历史间隔精确相同、相差不超过两秒、相对误差不超过 5% 或绝对误差不超过五秒的次数。结合前两个或三个目标的后缀匹配、历史相邻两段间隔、个人日内访问时间等信息。转移只连接不同时间戳，过去同秒的多个目标都以前一时刻最后一行为前驱。所有统计均仅使用严格早于 t 的历史，候选位置不作为输入。

主指标为 TGB Evaluator 的 MRR，按真实列表长度分别计算并按行加权，另列 Hits@1/3/10。报告五种子均值和样本标准差。配对差值先在种子间平均，再按连续时间块重采样 10,000 次。LastFM 用 24 小时块，Subreddit 用 6 小时块，另按用户重采样作为敏感性检查。区间均为描述性 95% 区间，未作多重校正。另分组报告是否存在从上一目标出发、间隔相差不超过两秒的历史转移，以及正例是否为用户历史目标。

## 复现

按[第五轮说明](../round5/PLAN.md)安装环境并训练五个 Wiki full 模型，保持 LP_ROOT、PYTHONPATH 和 CUDA_VISIBLE_DEVICES 的设置。两图全部缓存与第五轮缓存合计建议预留 230 GiB。默认八个 CPU 工作进程，各自从头重放所负责区间之前的历史。主机内存较小时可将 prepare 的 --workers 调低。显存分配上限为 9 GiB。

```bash
set -euo pipefail
./build.sh
./run_tests.sh
for DATASET in lastfm subreddit; do
    curl -fLsS "https://object-arbutus.alliancecan.ca/swift/v1/14c95234f6cd4a21a47deafe20cce2a7/tgb/tgbl-${DATASET}.zip" -o "$LP_ROOT/data/tgb/tgbl-${DATASET}.zip"
    python -m round6.data "$DATASET"
    python -m round6.prepare "$DATASET" base train val
    python -m round6.prepare "$DATASET" patterns train val
    python -m round6.audit "$DATASET" train val
    python -m round6.run "$DATASET" smoke
    python -m round6.run "$DATASET" train
    python -m round6.run "$DATASET" val
    python -m round6.report "$DATASET" val
done
```

冻结全部配置后再执行以下操作。评测器按数据集名称实例化，每个模型单独打分，同一批特征在显卡上复用。每批使用真实长度计算 TGB MRR 并与逐事件倒数排名的均值核对。

```bash
for DATASET in lastfm subreddit; do
    python -m round6.data "$DATASET" --test
    python -m round6.prepare "$DATASET" base test
    python -m round6.prepare "$DATASET" patterns test
    python -m round6.audit "$DATASET" test
    python -m round6.run "$DATASET" test
    python -m round6.report "$DATASET" val test
done
```

## 附加审计

可运行 `python -m round6.check_patterns lastfm train val test`，将 lastfm 换成 subreddit 即可核对另一图。该审计按用户稳定排序，从各时间桶的最后一行独立构造历史，再为每个面板等距抽取 512 条查询，对照全部 40 个新特征。为检验第四轮查询重叠的影响，额外提供 `python -m round6.overlap lastfm`，可替换成 subreddit 或 wiki。此检查需要本地已有第四轮各评测面板，只从汇总分母和分子中移除对应事件行，历史更新保持原样。此项分析不参与模型选择，也不能替代官方全测试集指标。
