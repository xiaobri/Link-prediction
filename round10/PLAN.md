# 第十轮 · 路径重排与留一图迁移

本轮延续[第九轮](../round9/PLAN.md)的 TGB v2 数据、候选、历史时序和训练配置。研究问题有两个。第一，扩大可见路径池与学习路径之间的相对权重，各能带来多少增益？第二，当一张图完全不参与本次拟合与选择时，路径信息还有效吗？此前多轮已看过这三个基准的测试结果。留图实验检验拟合时的迁移，无法消除研究设计对基准的熟悉程度。

## 三组配对模型

对每个候选，从源最近访问过的 16 个不同目标中，按最近访问次序筛选与候选有直接交互或同源访问转移的中间节点。沿用严格早于当前时刻的历史、16 字节字段和第九轮量化单位。比较三种设置。

| 组别 | 最多保留 | 聚合方式 |
| --- | ---: | --- |
| paths | 4 | 第九轮逐条编码后求和 |
| fixed | 8 | 同一编码器，全部有效记录等权求和 |
| rerank | 8 | 对有效记录学习相对优先级，保持权重总量 |

设有效记录数为 $m$，缩放后的记录为 $z_i$，两层无偏置编码器的输出为 $h_i=f(z_i)$。三组均保留全部入选记录的原始残差 $\sum_i z_i$。fixed 的非线性分量为 $\sum_i h_i$。rerank 用 $s_i=h_{i1}$ 作为分数，取 $w_i=m\exp(s_i)/\sum_j\exp(s_j)$，非线性分量为 $\sum_i w_i h_i$。补零项不参与竞争，空集合返回零。这里的重排是同一候选内部的连续加权，不做硬截断或跨候选归一化。学习到的权重无法召回第 9 条及之后的记录。

路径评分复用编码通道。三组均有 24,417 个参数，相同种子初始化逐位一致。相较四条，八条记录使额外路径输入从 64 增至 128 字节，每个候选的路径编码从 4,096 增至 8,192 次乘加。fixed 和 rerank 的稠密乘加相同，rerank 另有掩码、softmax 和加权开销。

## 可检验的机制

固定**同一套参数**，记 $Z=\sum_i\exp(s_i)$。对于 $m>0$，重排相对等权的聚合差满足

$$
R-F=\frac{1}{Z}\sum_{i<j}(e^{s_i}-e^{s_j})(h_i-h_j).
$$

将每对的两项展开后，$h_i$ 的总系数是 $(m e^{s_i}-Z)/Z$，恰为 $w_i-1$。因此首坐标的差非负，只要有两个不同分数就严格为正。所有优先分相等或只有一条路径时整个向量不变，空集合也不变。后续打分网络不保证单调，此式不能推出 MRR 必然提升。分别训练的两个模型也不满足固定权重的前提。

仅在联合训练验证集上，取从第 0 行起每隔 8 行的一条去重查询，按原始事件次数加权。冻结 rerank 并把权重还原为 1，记录 MRR 差值、最大优先级是否选中最近的有效记录、是否选中第 5 至 8 条。按一个查询内候选有效记录数的最大值分为 0–1、2–4、5–8 三组。该干预不用于选模型。

## 两个协议

1. **三图联合训练**。复用第九轮 paths 已有的五种子联合训练结果。对 fixed 和 rerank 各训练种子 0 至 4。每种方法先对每个图取验证 MRR 的种子均值，再等权平均三张图。在 paths、fixed、rerank 中选验证宏平均最高者，完全相同时按以上顺序取前者。在本轮新模型测试前记录选择，三图使用同一方法，报告所有设置。
2. **留一图迁移**。依次留出 Review、Coin、Flight。每个目标图的 paths、fixed 和 rerank 从头训练各三个种子 0 至 2，共 27 个模型。每折只读取其余两张图的训练特征，标准化、优化和保存的训练元数据均限于这两图。三种方法固定报告，不使用任何目标验证指标、联合训练权重或联合选模结果决定迁移方案。主要检验 rerank 减 fixed，另报 fixed 减 paths、rerank 减 paths。附加免训练基线 Recency，按同一有向对最近一次真实事件的时间排序，所有未发生的对并列最低。

留图时允许从目标图严格早于当前查询的事件建立历史，使用官方划分、候选和历史邻居池。每一时刻所有查询打分完毕才写入该时刻的交互。权重和标准化在推理时冻结。这里的目标图有历史可读，不能解释为无历史的冷启动，也不能解释为跨域统一日历上的未来预测。

## 训练和统计

沿用[第八轮](../round8/PLAN.md)标准化、AdamW、批量、学习率和 12 轮末尾权重。每图每轮 256 步，Review 每批 512，其余两图每批 1,024。联合每轮 768 步，每个留图模型每轮 512 步。无按图挑选模型、无集成。GPU 单卡。测试均使用所有官方候选、保留重复事件并逐批核对官方评测器。

主指标为事件加权 MRR 与等权宏平均。报告种子样本标准差、Hits@1/3/10 和成对胜出次数。补充首次、重复、Flight 双向均无历史、正例有无第 5 条证据、任意候选有无第 5 条证据等分组。不同训练模型即使在无竞争的分组上也可能不同。先在同一查询上平均种子差值，在图内按时间块有放回重采样 10,000 次，Coin 六小时，其他图一天。三个图分别使用 717、718、719 三个随机流，宏平均在每次抽样内等权汇总三张图。95% 分位区间仅描述给定模型在观察到的时间块上的变化，不覆盖训练种子、图抽样、模型选择及多重比较。

## 复现步骤

按[第九轮](../round9/PLAN.md#复现)准备环境与缓存，保留第七至九轮的完整历史、官方候选及第九轮 paths 的联合训练预测。另需约 61 GiB 路径缓存和约 2 GiB 预测文件。

```bash
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 OMP_THREAD_LIMIT=3
./build.sh
./run_tests.sh
for NAME in review coin flight; do
    python -m round10.prepare "$NAME" train val test
    python -m round10.audit "$NAME" train val test
done
python -m round10.run joint smoke
python -m round10.run joint train
python -m round10.run joint val
python -m round10.report joint val --overall-only
python -m round10.diagnose
```

记录联合训练的验证选择。留图训练独立于联合选择。训练和评测之间可以分进程运行。

```bash
python -m round10.run transfer smoke
python -m round10.run transfer train
python -m round10.run joint test
python -m round10.run transfer test
python -m round10.recency
python -m round10.report joint test
python -m round10.report transfer test
```

## 补充复核

以下检查在联合模型训练期间额外设计，均不改变预定比较和选择。对每个协议运行 `python -m round10.verify joint` 或 `python -m round10.verify transfer`，用 NumPy 双精度从相应源图的训练行独立重建均值和缩放，并逐份检查训练来源、参数以及已保存的标准化向量。

另运行 `python -m round10.stability joint test` 和 `python -m round10.stability transfer test`。每次从已观测种子中有放回抽原来数量的配对种子，同图所有方法和种子共用一次时间块抽样。联合训练跨三图共享种子抽样，留图的三折分别抽种子。共 10,000 次，按事件次数加权，图间等权。仅有五个或三个种子，交叉重采样区间用于检查对训练随机性的敏感程度，无法覆盖新图、模型选择和全新训练环境的不确定性。

## 测试后的分组复核

保留原方案和原始总指标。以下分析在看到测试分数后添加。对预定的首次和双向均无历史分组，补算同时重抽种子和时间块的区间。另外对联合与留图条件均取种子 0 至 2，核对相同查询的训练条件差值，检查首次与重复的加权贡献之和是否还原总差值。这个对比同时改变了训练图、均值方差和总更新步数。

```bash
python -m round10.stability joint test --group first
python -m round10.stability joint test --group neither
python -m round10.shift --verify-history
```
