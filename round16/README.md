# Time-decay PPR 与冻结模型的全量评测

[实验报告](../ROUND16.md) · [论文表 1、2](https://arxiv.org/pdf/2610.38385#page=6) · [表 5 和历史刷新说明](https://arxiv.org/pdf/2610.38385#page=15) · [上一轮原始抽样对照](../round15/REPRODUCTION.md)

[下载全部结果 ZIP](https://github.com/xiaobri/Link-prediction/releases/download/round16-full/round16-results.zip) · [论文对照 CSV](https://github.com/xiaobri/Link-prediction/releases/download/round16-full/ppr-comparison.csv) · [逐图 CSV 与离线交互图](https://github.com/xiaobri/Link-prediction/releases/tag/round16-full)

本轮沿用原论文给出的 14 组时间衰减 PPR 参数，保留原数据切分。三图复用已完成的全量结果，其余 11 图从每图 4,096 个事件扩大到完整测试集。三张 TGB v2 图的测试输入将完全相同的三元组合并，按出现次数恢复事件权重。其余图每行权重为 1。Flights 与 tgbl-flight 是不同的图。

## 论文对照与三种比较

`paper_comparison_mrr` 按论文的图类型与刷新说明计算。`matches_at_4dp` 检查四位小数是否一致。在 tgbl-review 上，论文对照使用分区编号的 `role_original`，其余图与 `replay_mrr` 相同。下面三列始终使用项目原有编号，因而可以分离历史、抽样和负例数量的影响。

| 结果列 | 候选列表 | 历史 |
|---|---|---|
| replay_mrr | 9 图发布文件，5 图本地 CRAFT | 论文刷新设置 |
| original_strict | 与上一列逐位置相同 | 每个时间戳刷新 |
| uniform_strict | 历史目标均匀抽样，100 个负例 | 每个时间戳刷新 |

- 论文批次从测试集首行开始。GoogleLocal 每批先取 256 个事件，Yelp、Taobao 和 tgbl-coin 先取 2,048 个，再扩展到末个时间戳结束。批内只使用早于批首时间戳的边，后续计算衰减仍使用每条边原来的时间。其他图按时间戳更新。批次末端扩展是对原文边界说明的具体实现。
- 严格模式只看时间戳小于查询时刻的全部历史。相同时间戳内先预测，之后才加入这一时刻的所有交互。Reddit 保留毫秒边界。计分状态完全由正交互更新。
- 9 图的原始评测保持官方负例位置和重复。Wikipedia、Reddit、LastFM、UCI 和 Flights 按 [CRAFT 协议](../round15/SMALL.md)在本地重放，测试种子 2。未获得论文作者的逐行候选。五图全量列表逐一核对原先抽取的 20,480 个事件。
- [统一抽样器](sampling.cpp)使用固定的 C++ mt19937_64 种子 1601。每图从同一种子独立启动，目标按首次出现顺序加入池。对每个列表从严格历史中当过目标的节点等概率、无放回地抽 100 个，排除同一源在同一时刻的全部正目标。当前标签只用于排除冲突和评测。TGB 重复三元组沿用同一份负例。所有分支和训练种子共用同一份列表。这是本地统一协议，区别于论文附录 G.2 按活跃度加权的实验。
- tgbl-coin 与 tgbl-flight 原有 20 个负例。另报统一列表前 20 个负例的 PPR，作为同数量对照。统一组的正例和预测事件始终不变。
- tgbl-review 另按来源与目标分区编号，测量图构造对 PPR 的影响。[编号、批次、并行与审计](LONG.md)列出具体差异。项目原有的共享编号用于第十五轮模型与 PPR 的配对比较。分区编号只用于诊断。
- 每个列表的倒数排名为 `1 / (1 + 更高的负例数 + 0.5 × 同分负例数)`。跨图结果先按事件权重取图内均值，再对图等权平均。不得把两个协议下的差值解释为更换模型带来的收益。

## 复现环境

从代码仓库根目录运行。使用 [Round 12 环境](../round12/README.md)及 [Round 15 数据与训练步骤](../round15/README.md)准备好完整输入。设置外部绝对路径 `LP_ROOT`，按需指定 `PYTHON` 或激活 Python 3.10 环境。需要 NumPy、SciPy、pandas、PyTorch、固定提交的 TGB 和 TGB-Seq、带 OpenMP 的 g++、CUDA Toolkit 和 nvcc。原生 CPU 模块需 AVX2/F16C。CUDA 模块以 RTX A6000 的 sm_86 编译。本次环境为 Python 3.10.20、PyTorch 2.4.0+cu121、NumPy 2.2.6、SciPy 1.15.3 和 Ubuntu g++ 9.4.0。标准库版本可能影响 `uniform_int_distribution` 的具体序列，请对照候选指纹。切换硬件、数据、抽样器或实现时使用独立的第十六轮输出目录，避免混用中间结果。

准备输入时请保留以下数据。

| 目录，均相对 LP_ROOT/runs | 所需内容 |
|---|---|
| round7、round8、round10 | 9 图完整事件、权重、测试位置、官方候选、重复次数、128 维特征和八槽路径 |
| round13 | 切分核验、单图 Sum8 权重与全量排名、GoogleLocal 的 batch256_test_scores.npy |
| round15 | 三图完整测试分数、末跳统计、校准参数、各方法排名 |
| round15-extra | 11 图验证拟合参数和旧测试样本，五张小图的完整事件与训练权重 |
| data/seq，位于 LP_ROOT 下 | Flickr 与 YouTube 的原始 CSV，读取固定训练边界 |

运行步骤如下。按阶段执行可以分开调度不同设备。完整回放和检查点会写入较大的中间数组，请为第十六轮额外预留约 1 TiB 空间。运行脚本不会改写前几轮的结果。

```bash
set -euo pipefail
: "${LP_ROOT:?Set LP_ROOT to the prepared external experiment root}"
export LP_ROOT
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export OMP_WAIT_POLICY=passive OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$LP_ROOT/vendor/TGB:$LP_ROOT/vendor/TGB-Seq${PYTHONPATH:+:$PYTHONPATH}"
./build.sh
LP_TEST_CUDA=1 ./run_tests.sh
./round16/run.sh candidates
THREADS=48 ./round16/run.sh ppr
THREADS=8 ./round16/run.sh models
```

单卡脚本按顺序运行。多卡并行调度可参照 [review 和 coin](LONG.md) 与 [Yelp 和 WikiLink](medium.md)。分片运行与单卡运行共用事件顺序和结果布局。Taobao 的双路 CPU 作业分别按编号处理奇偶分片。两路全部成功后用同一分片大小合并。

```bash
python -m round16.taobao --worker 0 --workers 2 --chunk 100 --threads 72 &
pid_a=$!
python -m round16.taobao --worker 1 --workers 2 --chunk 100 --threads 72 &
pid_b=$!
wait "$pid_a"
wait "$pid_b"
python -m round16.taobao --chunk 100
```

## 计算与检查

- [候选审计](audit_candidates.py)独立恢复原始事件，核对 SHA-256、同源同时正例、首次成为目标的时间和重复负例。清单文件保存事件、行、原候选及统一候选的摘要。
- [小图与原三图评分](cpu.py)共用第十五轮稀疏实现。[tgbl-flight](flight.py)对一步传播直接累计。Taobao 的[双历史实现](taobao.cpp)利用二分图的奇偶性，共享两个历史截止时间下的五步传播计算。跨越 100 个半衰期的尾部从整批起使用 [long double](taobao_tail.cpp) 保留极端日期。
- [快照核查](snapshots.py)及各专用审计程序从原始事件单独重建首、中、末位置的图，比较 PPR、最大末跳贡献和贡献平方和。[全量汇总](ppr.py)使用 TGB 或 TGB-Seq 的排名计算，检查旧样本的候选、分数和每条正例排名。原三图复查完整面板。
- [统一组特征回放](replay.py)复用原生历史与路径编码，输出 128 个基础特征和 16 个路径逐列和。核对与旧组重叠的正例特征。[原九图](neural.py)与[其余五图](small_model.py)只做冻结推理。原九图的旧分支沿用此前全量结果或逐行复查重载排名。
- [校准与排名](rank.py)复用第十五轮按图、按种子拟合的全部权重。统一组只改变测试候选，保留原验证集上的拟合。这一设计测量候选分布变化对冻结预测器的影响。没有对新负例重训、重新校准或以测试集挑选模型。原候选组逐行复核先前可用的 13 种排名。排名缓存按两倍并列平均名次写成 uint8，最大值 202。
- [交叉复核](crosscheck.py)每图取含首尾的 256 份等距列表，对比两组共享候选的历史计数和每个种子的原始 Sum8 分数。用第十五轮 PyTorch 计分器独立复算统一组的 13 种方法，逐个检查名次。两张发生列表宽度变化的图再[全量检查共享候选](precision.py)，核对所有分数不同位置的原始模型输入，替换对应的单精度分数后重新排名，记录排名变化。
- [统计汇总](report.py)按图独立做 10,000 次配对重采样。每次有放回抽 5 个种子及相同数量的时间块，所有方法共享抽样索引。沿用原实验相对首条测试时间取最近整日的分块规则，tgbl-coin 按 6 小时向下取整。置信区间用 2.5% 与 97.5% 分位数，仅反映给定图、候选和拟合下的变动，不包含候选重新采样或新图的不确定性，也未做多重比较校正。

## 结果文件

所有文件均在 `$LP_ROOT/runs/round16` 下。候选、分数和每条事件排名只在本地保留。

| 文件 | 内容 |
|---|---|
| ppr-comparison.csv | 论文值、本地复算、两种严格历史、同数量控制、分区诊断、旧分数核验 |
| ppr-effects.csv | 逐步变更刷新、同宽抽样、负例数量及三步合计的 MRR 差、时间块配对区间和名次变化计数 |
| candidates.csv | 各图两套候选的事件数、负例数量、历史支持与冲突统计 |
| full.csv | 原候选和统一组的 13 个方法，逐图、原三图、其余 11 图、14 图等权及去掉 Taobao 的敏感性分析 |
| seeds.csv | 各图各模型 5 个种子的 MRR 和样本标准差 |
| contrasts.csv | 配对差、95% 区间、胜出图数与种子数 |
| fingerprints.csv | 每图的事件历史、评测行号、两组候选的 SHA-256，基于数组原始字节 |
| comparison.html | 可离线切换原文复算、三步协议变化和两组方法的配对区间 |
| round16-results.zip | 上述七份 CSV、交互图及 SHA256SUMS，解压后可用 `sha256sum -c SHA256SUMS` 核对 |

只重新汇总已有评分及排名可运行 `./round16/run.sh report`。仅核对表格并重新打包可运行 `python -m round16.package`。[协议差值](effects.py)在同一批正例上逐步计算，先改变刷新，再改变同数量负例的抽样，最后补至 100 个负例。表中每一步的事件数按原始重复次数计，跨图均值按图等权。PPR 没有训练种子，此表只重采时间块。

`calibration` 为 13 项基础校准，`margin` 加入保护分差，`flow` 再加入末跳贡献组成。`counts` 为基础校准加历史计数，`flow_counts` 同时使用计数与末跳信息。后两者相差 6 个参数。所有校准均使用原有标签进行过训练或验证拟合。完整方法见 [Round 15](../ROUND15.md)。
