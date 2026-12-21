# 第十三轮新增 TGB-Seq 数据

[GoogleLocal](https://huggingface.co/datasets/TGB-Seq/GoogleLocal)、[Yelp](https://huggingface.co/datasets/TGB-Seq/Yelp)、[Taobao](https://huggingface.co/datasets/TGB-Seq/Taobao) 和 [WikiLink](https://huggingface.co/datasets/TGB-Seq/WikiLink) 各取官方 CSV 与 `_test_ns.npy`。按 [data.py](data.py) 中的 SHA-256 校验八份文件，保留 CSV 行序、同时间戳事件次序和 split 标签。使用 [TGB-Seq 官方实现](https://github.com/TGB-Seq/TGB-Seq/tree/c1ee801ea4301c2f944f5b3da10cbc5310fa4f68) 的评测器。早期 DTGB 实验也有名为 Yelp 的数据，本轮使用 TGB-Seq 的划分与候选。

| 图 | 训练事件 | 验证事件 | 测试事件 | 训练前缀事件 | 缓存约 GiB |
|---|---:|---:|---:|---:|---:|
| GoogleLocal | 1,802,833 | 67,588 | 43,546 | 1,081,700 | 9.56 |
| Yelp | 17,025,551 | 1,702,388 | 1,032,354 | 10,215,331 | 63.78 |
| Taobao | 13,981,096 | 2,466,625 | 2,406,071 | 8,388,785 | 138.73 |
| WikiLink | 27,635,253 | 3,455,476 | 3,073,045 | 16,610,842 | 175.35 |

## 从仓库根目录复现

使用[第十一轮环境](../round11/README.md)，包含编译好的 round7、round8、round9 扩展与指定的 TGB-Seq 源码。四图面板约 387.4 GiB，原始数据另约 6.7 GiB，模型和测试排名需要额外空间。可按图分开执行。下例依次处理各图。仅构建数据与独立审计时无需 CUDA。

```bash
set -euo pipefail
: "${LP_ROOT:?请指定实验根目录}"
export PYTHONPATH="$LP_ROOT/vendor/TGB:$LP_ROOT/vendor/TGB-Seq${PYTHONPATH:+:$PYTHONPATH}"
export OMP_THREAD_LIMIT=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
./round13/fetch.sh
for GRAPH in GoogleLocal Yelp Taobao WikiLink; do
    "${PYTHON:-python3}" -m round13.data "$GRAPH" train --workers 3
    "${PYTHON:-python3}" -m round13.data "$GRAPH" test --workers 4
done
```

- `--workers 1` 为默认串行模式，可用 `python -m round13.data Yelp train test`。训练时 `--workers 3` 同时计算 Base、四条和八条记录。测试时 Linux 下 `--workers 4` 同时启动四个原生回放。第八轮原生实现只从第七轮复制前 32 列，并独立计算 32–127 列。并行模式先计算后 96 列，等两个回放都完成后分块复制并核对前 32 列。GoogleLocal 的完整测试面板与原始串行实现逐文件、逐字节核对一致。
- 发布审计标记前，候选、特征及路径分别存到 `$LP_ROOT/runs/round{7,8,9,10}/<图名>/`。四槽与八槽分别重放并逐字节比较全部候选的前四槽。标记 `$LP_ROOT/runs/round13/<图名>/data_{train,test}.json` 对应已通过审计的分区。重新核验可执行 `python -m round13.data Yelp train test --audit-only`。
- 对已存在审计标记的面板只做核验。更换输入时另设 LP_ROOT。对中断且无标记的分区可以重新构建，避免同时写入相同分区。

## 时间边界与候选

1. 四图都通过官方切分边界的严格时间戳检查。每条边权重设为 1。以查询时间为上界，当前时间戳内的所有事件均排除在特征与路径历史之外。训练只对采样行计算损失，未采样的早期事件仍可进入历史。验证与先前测试事件在时间推进后进入回放。
2. GoogleLocal、Yelp 和 Taobao 的目的节点编号分别为 1–267,336、1–405,081 和 1–863,016。来源编号紧随其后。保留原始编号，不再平移。WikiLink 的来源、目的共享节点空间。训练期目的编号范围为 1–1,300,997，范围内 32,877 个节点在训练中只作过来源。按第十一轮代码从训练目的编号的最小至最大值区间抽取均匀负例。这一区间包含上述节点。
3. 第十一轮的训练前缀延伸到训练流 60% 所在时间戳的末尾。以 NumPy 生成器种子 1207 在剩余训练行无放回抽取 131,072 行。每行 100 个互异负例，至多 50 个取自该来源的前缀邻居，其余来自前述均匀区间且排除所有前缀邻居。用 [round7/sparse.cpp](../round7/sparse.cpp) 固定的种子 914。所有训练负例均排除同来源、同时间戳的正例，包括未采样的事件。
4. 测试共计 6,555,016 行，每行使用官方原序的 100 个负例。出现重复编号时保留全部位置。核查每个正例没有出现在本行负例中。另统计其他同时间戳正例进入官方列表的行数，不改动这些列表。每个测试事件计一次。[评测代码](evaluate.py) 使用 [sequence_reciprocal](../round11/evaluate.py) 将平均并列排名的倒数转成 float32，逐项核对官方输出，再用双精度汇总。

## 独立核验

候选核查覆盖全部行，并对每图 2,048 条均匀间隔的训练查询独立重建前缀邻居池与当前同步正例。对每图每分区全部正例，用两个方向首次出现的时间重建历史标记。另用 [第七轮审计](../round7/audit.py) 对 2,048 条查询的正例和一个轮换负例重建 9 个结构字段。用 [第十轮 Python 参考实现](../round10/audit.py) 对 32 条查询的正例和一个轮换负例重建所有八条记录。抽查只覆盖这些字段和记录，不能据此推断其余全部数值都经过独立重算。

## 测试列表与历史审计结果

| 图 | 首次有向交互 | 重复有向交互 | 含重复负例编号的行 | 负例中含同一来源、同一时刻其他正例的行 |
|---|---:|---:|---:|---:|
| GoogleLocal | 43,546 | 0 | 741 | 0 |
| Yelp | 949,550 | 82,804 | 12,749 | 0 |
| Taobao | 1,955,904 | 450,167 | 13,962 | 0 |
| WikiLink | 3,073,045 | 0 | 11,653 | 4,034 |

四张图共 6,555,016 个测试正例，都未出现在各自的负例列表中。WikiLink 的测试事件只落在 96 个不同的时间戳上。该图有 4,034 行的负例列表含同一来源、同一时间戳的其他正例，约占 0.13%。这些位置按官方候选保留，同一时间戳的交互均不参与当时的历史特征。四图的训练候选没有这类冲突，也没有重复编号。
