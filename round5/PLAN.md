# 第五轮 · tgbl-wiki-v2

## 目标与比较口径

在 TGB 动态链路预测任务上，给定编辑者与时间，预测会编辑的页面。主指标为官方 test MRR。采用逐时间戳的在线回放。所有得分只依赖查询前已经发生的事件。冻结模型后读取测试集，所有种子和预先指定的消融一起报告。验证集只选超参数和模型，不反向传播。遵循 [TGB 规则](https://tgb.complexdatalab.com/docs/leader_rules/)。

截至 2026-12-13，[官方榜单](https://tgb.complexdatalab.com/docs/leader_linkprop/)的逐时间戳 TRACE 为 0.833 ± 0.001，[ClockRace 预印本](https://arxiv.org/pdf/2611.35910)表 1 报告 0.8353 ± 0.0002。比较时同时列出二者。[PRISM](https://cseduashraful.github.io/pdf/PRISM.pdf) 表 2 另有 0.9199 的批量评测报告值。ClockRace 第 6 节对该批量评测中预测时可见的信息提出争议。我们没有独立复现该争议，结论仅覆盖严格按时间戳预测的可比协议。

第四轮曾在同一 Wikipedia 事件流上按自定义候选做实验。其全目录面板的 3,000 条查询落在本轮测试区间。此处披露先前接触，不能称为从未看过的外部测试集。第五轮不读取第四轮模型、候选或得分。两个协议的 MRR 不宜直接相减。

## 验证阶段

- 官方 v2 压缩包经 SHA-256 核对。读取原始事件的前三列，按 TGB 的用户 ID 偏移转换目的 ID。按时间的 70% 与 85% 分位点切分，时间戳相同的事件保持在一起。训练 110,232 条，验证 23,621 条，测试 23,621 条。
- 预测同一时间戳全部查询后才更新记忆。仅使用交互历史，不使用当前消息、节点 ID 数值或候选位置作特征。过去的同时间戳事件按原文件顺序更新历史。跨时间戳转移以前一时刻的最后一个目的地为起点。
- 每条训练查询保留正例、最多 64 个最近的个人目的地和 32 个全局最近的不同目的地，去重后均匀无放回补至 160 个。用剩余池大小与抽取数之比校正随机部分在 softmax 分母的贡献。验证和测试逐条使用官方负例，按实际候选数分组调用 TGB Evaluator，按查询数加权。并列使用平均名次的倒数。
- 两层隐藏层宽度为 96 和 48，SiLU，第一层后 dropout 0.1。AdamW 学习率 0.003，批量 512。固定训练候选，独立训练种子 0 到 4，报告均值与样本标准差，不对种子集成。
- basic 使用前 48 列，包含访问顺序、历史频次、间隔、用户和全局转移。full 再加入其他编辑者介入的次数和时延、个人历史页面之间的相对活跃程度、四个时间尺度的页面热度等。basic 保留部分可间接推断介入的特征。两者的差值代表整组新增特征的作用。
- 种子 0 的 full 在 3、6、10、15、20、30 轮验证 MRR 依次为 0.85544、0.85536、0.85597、0.85603、0.85667、0.85627。统一选 20 轮。full 五种子验证 MRR 为 **0.85622 ± 0.00032**。验证成绩不能用于宣称测试集领先。

## 测试前锁定

另一个候选 reply 扩展到 128 列。加入用户对其他编辑者历史修改的响应时间、编辑者之间的交替频次、个人页面中有其他编辑者介入的先后顺序等。这里的“响应”指其他人编辑后用户再次编辑同一页，无法据此确认因果动机。重建后前 88 列在训练和验证面板上逐字节一致。

| 方案 | 种子 0 | 1 | 2 | 3 | 4 | 验证 MRR |
|---|---:|---:|---:|---:|---:|---:|
| basic | 0.854696 | 0.854832 | 0.855087 | 0.854905 | 0.855287 | 0.854961 ± 0.000230 |
| full | 0.856670 | 0.856158 | 0.855809 | 0.856090 | 0.856378 | **0.856221 ± 0.000323** |
| reply | 0.855860 | 0.856162 | 0.856412 | 0.855728 | 0.856345 | 0.856102 ± 0.000299 |

选择验证均值最高的 **full** 为唯一主模型，basic 和 reply 作对照。三者均固定为 20 轮、5 个独立训练种子，评测全部测试查询。即使测试排序改变也不更换主模型，不根据测试结果调参。训练和测试共享公开的 1,000 个页面的候选空间，节点编号仅用于索引。训练随机抽样可能抽到没有历史的页面。离线缓存的特征为 float16，进入网络前转为 float32，允许 CUDA TF32。所有输入特征都是针对单个候选从过去计算的，测试时无候选采样校正。

验证与测试均以所有查询的平均倒数排名为主，另报 Hits@1/3/10 和连续编辑、换回旧页、首次编辑三个子集。对本地模型的差值先对五个种子平均，再按从每段首事件起算的六小时块配对重采样 10,000 次，提供描述性 95% 区间。外部基线缺少同一查询上的预测，不做配对显著性声明。

## 复现验证

使用仓库根目录说明中的 Python 环境，其余命令在仓库根目录执行。TGB 仅导入官方评测器，固定源码版本，避免额外图学习依赖。数据、第三方源码、特征与模型均保存在 LP_ROOT 下，建议预留 25 GiB。

```bash
export LP_ROOT="$(mktemp -d)"
python -m pip install scikit-learn==1.7.2
git clone https://github.com/shenyangHuang/TGB.git "$LP_ROOT/TGB"
git -C "$LP_ROOT/TGB" checkout 0e12151485e3a61427a783d4f39f4a19d7735f4b
export PYTHONPATH="$LP_ROOT/TGB${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$LP_ROOT/data/tgb"
curl -fLsS 'https://object-arbutus.alliancecan.ca/swift/v1/14c95234f6cd4a21a47deafe20cce2a7/tgb/tgbl-wiki-v2.zip' -o "$LP_ROOT/data/tgb/tgbl-wiki-v2.zip"
./build.sh
./run_tests.sh
python -m round5.data
python -m round5.prepare train val
python -m round5.audit train val
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7
python -m round5.run --smoke
python -m round5.run --variant basic --epochs 20
python -m round5.run --variant full --epochs 20
python -m round5.run --variant reply --epochs 20
python -m round5.report val
```

## 冻结后评测

在同一环境执行。测试命令从磁盘加载相应的训练权重，独立计算每个种子的分数。数据校验检查每个评测列表的完整性、正例位置、同时间戳其他正例的排除情况，并对每一行的正例和两列负例抽查 10 个特征。

```bash
python -m round5.data --test
python -m round5.prepare test
python -m round5.audit test
for MODEL in full basic reply; do
    python -m round5.run --variant "$MODEL" --epochs 20 --test
done
python -m round5.report val test
```
