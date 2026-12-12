# 第五轮 · tgbl-wiki-v2

## 目标与比较口径

在 TGB 动态链路预测任务上，给定编辑者与时间，预测会编辑的页面。主指标为官方 test MRR。采用逐时间戳的在线回放。所有得分只依赖查询前已经发生的事件。冻结模型后读取测试集，所有种子和预先指定的消融一起报告。验证集只选超参数和模型，不反向传播。遵循 [TGB 规则](https://tgb.complexdatalab.com/docs/leader_rules/)。

截至 2026-12-13，[官方榜单](https://tgb.complexdatalab.com/docs/leader_linkprop/)的逐时间戳 TRACE 为 0.833 ± 0.001，[ClockRace 预印本](https://arxiv.org/pdf/2611.35910)表 1 报告 0.8353 ± 0.0002。比较时同时列出二者。[PRISM](https://cseduashraful.github.io/pdf/PRISM.pdf) 另有更高报告值。ClockRace 第 6 节对该批量评测中预测时可见的信息提出争议。我们没有独立复现该争议，结论仅覆盖严格按时间戳预测的可比协议。

第四轮曾在同一 Wikipedia 事件流上按自定义候选做实验。其全目录面板的 3,000 条查询落在本轮测试区间。此处披露先前接触，不能称为从未看过的外部测试集。第五轮不读取第四轮模型、候选或得分。两个协议的 MRR 不宜直接相减。

## 验证阶段

- 官方 v2 压缩包经 SHA-256 核对。读取原始事件的前三列，按 TGB 的用户 ID 偏移转换目的 ID。按时间的 70% 与 85% 分位点切分，时间戳相同的事件保持在一起。训练 110,232 条，验证 23,621 条，测试 23,621 条。
- 预测同一时间戳全部查询后才更新记忆。仅使用交互历史，不使用当前消息、节点 ID 数值或候选位置作特征。过去的同时间戳事件按原文件顺序更新历史。跨时间戳转移以前一时刻的最后一个目的地为起点。
- 每条训练查询保留正例、最多 64 个最近的个人目的地和 32 个全局最近的不同目的地，去重后均匀无放回补至 160 个。用剩余池大小与抽取数之比校正随机部分在 softmax 分母的贡献。验证和测试逐条使用官方负例，按实际候选数分组调用 TGB Evaluator，按查询数加权。并列使用平均名次的倒数。
- 两层隐藏层宽度为 96 和 48，SiLU，第一层后 dropout 0.1。AdamW 学习率 0.003，批量 512。固定训练候选，独立训练种子 0 到 4，报告均值与样本标准差，不对种子集成。
- basic 使用前 48 列，包含访问顺序、历史频次、间隔、用户和全局转移。full 再加入其他编辑者介入的次数和时延、个人历史页面之间的相对活跃程度、四个时间尺度的页面热度等。basic 保留部分可间接推断介入的特征。两者的差值代表整组新增特征的作用。
- 种子 0 的 full 在 3、6、10、15、20、30 轮验证 MRR 依次为 0.85544、0.85536、0.85597、0.85603、0.85667、0.85627。统一选 20 轮。full 五种子验证 MRR 为 **0.85622 ± 0.00032**。验证成绩不能用于宣称测试集领先。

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
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7
python -m round5.run --smoke
python -m round5.run --variant basic --epochs 20
python -m round5.run --variant full --epochs 20
```
