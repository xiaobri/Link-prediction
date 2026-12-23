# Link-prediction

动态链路预测实验，研究历史交互顺序、负采样分布和重复访问对排序的影响。

## 第十七轮 · 训练集内校准

[14 图完整报告](ROUND17.md) · [复现说明](round17/README.md) · [下载结果 ZIP](https://github.com/xiaobri/Link-prediction/releases/download/round17-full/round17-results.zip) · [逐表下载 CSV](https://github.com/xiaobri/Link-prediction/releases/tag/round17-full)

保持第 16 轮模型结构不变，在每张图的训练集内按时间留出校准段，分别运行 5 个随机种子。统一 100 负例下，完整融合的图等权 MRR 为 0.791493，比 PPR 高 0.034138，配对 95% 置信区间为 [0.033571, 0.045060]。提升主要来自首次交互，重复交互的差值区间跨零。

## 论文复现 · Revisiting Temporal Link Prediction through Structural Proximity

[第十六轮 · 14 图全量结果](ROUND16.md) · [统一负采样、历史协议与复现命令](round16/README.md) · [下载全部结果 ZIP](https://github.com/xiaobri/Link-prediction/releases/download/round16-full/round16-results.zip) · [逐图 CSV 与离线交互图](https://github.com/xiaobri/Link-prediction/releases/tag/round16-full)

原先抽样的 11 张图现已完成全量测评，14 张图合计 22,190,087 条测试事件。按[论文](https://arxiv.org/pdf/2610.38385#page=6)的图类型与刷新设置复算，时间衰减 PPR 在 13 张图上与原文四位小数一致。UCI 复算为 0.788105，原文为 0.7880。

在严格历史和统一 100 个负例下，14 张图等权平均 MRR 为 0.757355（PPR）和 0.790363（加入历史计数与末跳贡献的融合模型）。[完整报告](ROUND16.md)另列按事件等权的结果，并分开比较历史刷新、抽样方式与负例数量的影响。

第十五轮保留[三图全量与十一图抽样对照](round15/REPRODUCTION.md)、[实验报告](ROUND15.md)、[复现命令](round15/README.md)及[当时的 CSV 与交互图](https://github.com/xiaobri/Link-prediction/releases/tag/round15-ppr)。

## 当前论文 · CICAI / Springer LNCS

**[When Does Path Evidence Help Compact Feature-Based Temporal Link Predictors?](paper/cicai/paper.pdf)**

[正文 10 页与参考文献 1 页](paper/cicai/paper.pdf) · [补充材料与匿名代码](paper/cicai/supplement.pdf) · [LaTeX 与编译](paper/cicai/) · [第十三轮报告](ROUND13.md) · [复现](round13/README.md)

1. 在两张测试事件均为首次接触的图上，四条记录的 Paths 相对 Base 提高 0.026089 和 0.015677 MRR。真实目标无路径支持时，两图都出现回退。六张 TGB-Seq 图的本地比较见 [Table 4](paper/cicai/paper.pdf#page=8)，八个原文基线见[补充材料](paper/cicai/supplement.pdf#page=13)。
2. **早池化的效果取决于骨干。** 轻量模型中 Pooled 保留四槽 Paths 增益的 98.3% 和 98.1%，缓存打分的配对吞吐比分别为 1.23 和 1.22。在 YouTube 的 GraphMixer 上，Pooled 五次都超过 Paths，平均高 0.002198。
3. **迁移差距对标准化敏感。** 纯源图标准化时，五个模型的重复边均值都输给 Recency。冻结 Rank 并用过去的无标签候选特征在线标准化，Coin 反超，Flight 差距缩小，Review 更差。按已见优先重排仍能改善重复边，同时损害首次接触。详见 [Table 5](paper/cicai/paper.pdf#page=10) 与 [Table 6](paper/cicai/paper.pdf#page=10)。

### 第十三轮 · 八槽路径压缩与扩散

[实验报告与区间](ROUND13.md) · [复现](round13/README.md) · [数据核验](round13/DATA.md) · [网络](round13/model.py) · [Time-decay PPR](round13/PPR.md) · [Smoothed-Count](round13/COUNT.md)

新增 GoogleLocal、Yelp、Taobao 和 WikiLink，六张 TGB-Seq 图共 7,397,560 条测试查询。预先指定的 Mean8 在 Flickr 和 YouTube 的十次配对中均低于 Wide。Sum8 将每候选路径缓存从 128 字节缩小到 32 字节，计入 Base 后缩小 25%。两图显存内打分约快 68%，包含主机传输和现场压缩时约快 28%。

下表三张图使用完整官方测试列表。等权融合在每个候选列表上结合 Sum8 与扩散分数，需要额外的 PPR 计算。WikiLink 的 4,096 条抽样查询上，融合比 PPR 低 0.005660。其他图的全量单图成绩与同列表抽样对照分开列在[第十三轮报告](ROUND13.md)。

| 图 | Wide | Sum8 | Smoothed-Count | PPR | Sum8 + PPR |
|---|---:|---:|---:|---:|---:|
| Flickr | 0.745122 | 0.745011 | 0.545017 | 0.719278 | 0.753352 |
| YouTube | 0.690599 | 0.690465 | 0.615363 | 0.705594 | 0.723549 |
| GoogleLocal | 0.478973 | 0.479091 | 0.313745 | 0.678964 | 0.682968 |

### 第十二轮 · 补充对照

第十一轮结果公布后新增 50 个轻量模型和 15 个 GraphMixer 模型。两图独立 MRR 与三折迁移宏平均如下，均使用五种子均值。迁移行只使用源图统计量。

| 设置 | Base | Pooled | Paths | Wide | Rank |
|---|---:|---:|---:|---:|---:|
| Flickr 单图 | 0.717041 | 0.742694 | 0.743131 | 0.745122 | 0.745196 |
| YouTube 单图 | 0.674638 | 0.690019 | 0.690315 | 0.690599 | 0.690728 |
| 三折迁移等权 | 0.613250 | 0.657714 | 0.663190 | 0.650689 | 0.647792 |

[完整矩阵和区间](ROUND12.md) · [在线统计](round12/scaler.py) · [冻结权重诊断](round12/online.py) · [GraphMixer](round12/mixer.py) · [吞吐计时](round12/timing.py)

### 第十一轮 · 原始单图独立训练与等步数迁移

[实验计划](round11/PLAN.md) · [训练](round11/train.py) · [评测](round11/evaluate.py) · [独立审计](round11/verify.py) · [汇总](round11/report.py)

下表是每图独立训练的五种子测试 MRR。各图独立拟合参数与标准化，均训练 3,072 步。原三图与外部基线、联合训练的并列比较见 [Table 3](paper/cicai/paper.pdf#page=7)。

| 图 | Base | Pooled | Paths | Paths − Base |
|---|---:|---:|---:|---:|
| Review | 0.560241 | 0.562598 | 0.562685 | +0.002444 |
| Coin | 0.895701 | 0.898324 | 0.898421 | +0.002720 |
| Flight | 0.922702 | 0.923025 | 0.923065 | +0.000363 |
| 原三图等权 | 0.792882 | 0.794649 | 0.794724 | +0.001842 |
| TGB-Seq Flickr | 0.717041 | 0.742694 | 0.743131 | +0.026089 |
| TGB-Seq YouTube | 0.674638 | 0.690019 | 0.690315 | +0.015677 |

原三图测试集在此前开发中已使用。项目历史和已有缓存中未见两张新增图的先前使用记录。两图的 842,544 条测试事件均为首次有向交互，单独报告。

**留一图训练与三图联合训练均使用 9,216 步，学习率在第 6,912 步后下调。** 每个目标图只提供严格早于预测时刻的历史。下表为五个种子的测试 MRR 均值，Recency 无需训练。

| 留出图 | Recency | Paths | Wide | Rank |
|---|---:|---:|---:|---:|
| Review | 0.019672 | 0.378027 | 0.369720 | 0.372515 |
| Coin | 0.782340 | 0.796122 | 0.771055 | 0.769354 |
| Flight | 0.832394 | 0.815420 | 0.811291 | 0.801506 |
| 三图等权 | 0.544802 | **0.663190** | 0.650689 | 0.647792 |

Paths 在 Review 和 Coin 的全部事件上超过 Recency，在 Flight 上仍落后。详见[分组诊断和不确定性](ROUND11.md)与[历轮结果索引](RESULTS.md)。

## 第十轮 · 联合训练中的路径覆盖与重排

[完整报告](ROUND10.md) · [预定方案](round10/PLAN.md) · [验证选择](round10/SELECTION.md) · [代码与审计](round10/)

联合训练时，四条等权 Paths、八条等权 Wide 和八条学习权重 Rank 的测试宏平均 MRR 分别为 0.794010、0.794085 和 0.794118。第十轮的三种子迁移结果仅用于记录实验历史。当前迁移结论采用第十一轮五种子等步数对照。

## 第九轮按候选提取历史路径

[完整报告](ROUND9.md) · [测试前选择记录](round9/SELECTION.md) · [实验设计与复现](round9/PLAN.md) · [实现与审计](round9/)

源节点访问过的哪些中间节点，能帮助预测它下一次会连接谁？第九轮为每个候选保留最多四条记录，分别编码历史直接交互和同一来源的访问转移。每个种子用同一套参数完成三项 TGB v2 任务。以下为五次独立训练的测试 MRR 均值与样本标准差。

| 数据集 | 第八轮 | 第九轮 paths | 绝对变化 |
|---|---:|---:|---:|
| Review | 0.559589 ± 0.000137 | 0.562138 ± 0.000142 | +0.002549 |
| Coin | 0.894775 ± 0.000165 | 0.897360 ± 0.000164 | +0.002585 |
| Flight | 0.922268 ± 0.000041 | 0.922531 ± 0.000079 | +0.000262 |
| 等权平均 | 0.792211 ± 0.000069 | **0.794010 ± 0.000042** | **+0.001799** |

三个图的五个种子均超过第八轮对应种子。Coin 首次有向交易对的 MRR 从 0.703190 提高到 0.718399。把相同记录先汇总再编码的对照组宏平均为 0.794000，与主模型仅差 0.000010。两组共享新增记录，逐条编码本身的优势有限。

本地结果使用全部 14,177,273 条测试事件和官方候选，尚未提交榜单。测试查询在此前各轮已经用过。详见[外部成绩](ROUND9.md#外部成绩)和[复核与限制](ROUND9.md#复核与限制)。

## 第八轮三图共享模型

[完整报告](ROUND8.md) · [测试前的选择记录](round8/SELECTION.md) · [复现方法](round8/PLAN.md) · [代码](round8/)

每个种子用同一套参数对 Review、Coin、Flight 排序。按验证宏平均选定动态时间权重模型，在 TGB v2 全部 14,177,273 条测试事件上使用官方候选与评测器。三图合计神经网络参数减少 33.4%，每个候选的缓存维数翻倍。表中为五个独立种子的测试 MRR 均值与样本标准差。

| 数据集 | 第七轮按图训练 | 第八轮三图共享 | 绝对变化 |
|---|---:|---:|---:|
| Review | 0.561027 ± 0.000107 | 0.559589 ± 0.000137 | −0.001437 |
| Coin | 0.889357 ± 0.000320 | 0.894775 ± 0.000165 | +0.005417 |
| Flight | 0.917976 ± 0.000043 | 0.922268 ± 0.000041 | +0.004292 |
| 等权平均 | 0.789453 ± 0.000107 | **0.792211 ± 0.000069** | **+0.002757** |

Flight 事后分析中，两个方向都没有历史记录的航线 MRR 从 0.28355 提高到 0.50977。涉及全新节点的 402 条事件出现回退。追加的[验证集消融](ROUND8.md#共现和两跳路径的验证集消融)显示，在两个方向都没有历史的航线上，加入共现和两跳路径后 MRR 从 0.30297 提高到 0.52906。动态组较同输入的全局权重模型测试宏平均仅高 0.000019。三图分数都高于核查时的 [TGB 公开榜首](https://tgb.complexdatalab.com/docs/leader_linkprop/)，尚未提交官方榜单。请同时参阅[争议成绩与评测边界](ROUND8.md#外部对照)。

## 第七轮 TGB 正式榜单任务

[第七轮报告](ROUND7.md) · [实验设计与复现](round7/PLAN.md) · [源码](round7/)

在 14,177,273 条测试事件上使用 TGB v2 官方候选与评测器。三张图上五个独立模型的平均 MRR 都高于核查时的官方榜首与 ClockRace 报告值。结果来自本地复测，尚未提交榜单。

| 数据集 | [官方榜首](https://tgb.complexdatalab.com/docs/leader_linkprop/) | [ClockRace](https://arxiv.org/pdf/2611.35910#page=7) | 本轮测试 MRR | 相对榜首的绝对差 |
|---|---:|---:|---:|---:|
| tgbl-review-v2 | GraphMixer 0.521 | 0.5398 | **0.56103 ± 0.00011** | +0.04003 |
| tgbl-flight-v2 | TPNet 0.884 | 0.9085 | **0.91798 ± 0.00004** | +0.03398 |
| tgbl-coin-v2 | TPNet 0.832 | 0.8691 | **0.88936 ± 0.00032** | +0.05736 |

主模型在稀疏交互历史上计算不同时间尺度的活跃度，并在每张图上分别使用商品共现、航线周期或交易路径等特征。Flight 的五个种子均超过已核查的 CRAFT-R 报告值 0.9139。Review 和 Coin 还存在更高但评测可比性有争议的成绩，详见[完整对照与限制](ROUND7.md)。

## 第六轮跨图评测

在 LastFM 和 Subreddit 上测试同一个假设。预测下一次交互时，过去访问目标的顺序和相邻事件的时间间隔能否帮助排序？

| TGB 数据集 | 冻结 Wiki 权重 | 本图重训 | 加入间隔与顺序 | 相对本图重训 |
|---|---:|---:|---:|---:|
| tgbl-lastfm | 0.31509 | 0.43613 | **0.45673 ± 0.00128** | +0.02060 |
| tgbl-subreddit | 0.74538 | 0.77191 | **0.77704 ± 0.00022** | +0.00513 |

两图共 294,833 条测试查询，使用 TGB 默认完整候选、严格逐时间戳回放和官方 MRR 评测器。表中为五个独立模型的均值，主模型另报样本标准差。在历史中能找到相近间隔的查询上改善更明显。Subreddit 的首次访问子集略有回退。

本轮主模型分别超过 [GTGT 附录中的 DyGFormer](https://arxiv.org/pdf/2611.16063#page=15) 0.395 和 [Smoothed Count 严格时间戳评测](https://arxiv.org/pdf/2609.35364#page=21) 0.7489。两张图没有独立的 TGB 官方排名。关于 LastFM 另一个 0.569 的报告值与候选口径、早期查询重叠和配对区间，请参阅完整报告。

**[第六轮报告](ROUND6.md)** · [测试前锁定的方案](https://github.com/xiaobri/Link-prediction/tree/a592d105daa24ade84611c8f5ffe0bc562dad30d/round6) · [复现命令](round6/PLAN.md#复现) · [实现和审计](round6/)

## 第五轮 · tgbl-wiki-v2

在严格逐时间戳的动态链路预测中，测试前选定的模型在全部 23,621 条测试查询上取得 **MRR 0.84247 ± 0.00042**，验证 MRR 为 0.85622 ± 0.00032。五个种子独立训练。模型从历史中估计用户再次编辑某页的可能性，同时考虑其他用户近期对该页的修改和页面热度的变化。

截至 2026-12-13，这个测试均值超过 [TGB 榜首 TRACE](https://tgb.complexdatalab.com/docs/leader_linkprop/) 的 0.833 和 [ClockRace](https://arxiv.org/pdf/2611.35910#page=7) 的 0.8353。比较限于该数据集上已核验的严格历史协议。本地结果尚未提交官方榜单。关于 PRISM 更高的批量评测数字、早期实验与测试集的重叠，以及全部对照，请参阅完整报告。

**[第五轮报告](ROUND5.md)** · [协议与复现命令](round5/PLAN.md) · [模型与评测](round5/) · [原投稿方案与指南](aaai-2028-链路预测投稿方案与指南.md)

第五轮沿用下方的基础环境，另需 scikit-learn 和指定版本的 TGB 官方源码。若只复现本轮，安装 requirements.txt 后按[第五轮命令](round5/PLAN.md#复现验证)执行，无需下载第四轮数据。

## 第四轮 · 多图与未知负采样比例

[第四轮结果](ROUND4.md) · [实验设计](round4/PLAN.md) · [实现](round4/)

在每条查询的负采样比例都未知时，加入有序历史的模型在 DTGB 八图上的平均 MRR 从 0.45817 提升到 0.48634，在 JODIE 三图上从 0.71751 提升到 0.78405。对照为同一批新查询上重新运行的上一轮自适应模型。主要收益来自历史顺序与目标转移特征。外部图中 LastFM 的提升最大。两份 Stack 数据略有下降。

### 第四轮复现

本实验在 Linux、Python 3.10、PyTorch 2.4.0+cu121、NVIDIA RTX A6000 上验证。需有兼容的 CUDA 驱动、支持 C++17 和 OpenMP 的 g++、Python 开发头文件、curl、unzip 和 sha256sum。CPU 单元测试无需 GPU。主实验使用单卡，运行时观测的 PyTorch 显存分配峰值约 1.6 GiB。预处理需较多主机内存和磁盘，建议留出 40 GiB 可用磁盘空间。

在仓库根目录用独立 Python 环境执行。默认数据与结果放在当前目录，可把 LP_ROOT 设为另一个可写目录的绝对路径。切换协议或数据版本时使用新的目录，避免旧缓存混入。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
./build.sh
./run_tests.sh
./fetch_data.sh
GPU=7 ./run_all.sh
```

根据机器调整 GPU 编号。默认使用物理卡 7，程序内部只看到该卡。可用 PYTHON 环境变量选择解释器。运行入口先编译扩展并跑单元测试，随后依次执行候选生成、按时回放、独立审计、冒烟测试、五个训练种子、重载核验和汇总。支持按数据集复用已完成的缓存和训练结果。所有指标在本地生成。

如需先跑一个较小的例子，在数据和扩展准备好后执行以下命令。

```bash
python -m round4.prepare wikipedia
python -m round4.audit wikipedia
GPU=7 ./gpu.sh wikipedia --smoke
GPU=7 ./gpu.sh wikipedia --smoke --verify
```

### 第四轮代码与输出

| 文件 | 用途 |
|---|---|
| [sample.py](round4/sample.py) · [prepare.py](round4/prepare.py) | 时间切分、移除上轮测试三元组、组装候选和按时回放 |
| [stream.cpp](round4/stream.cpp) · [lexical.cpp](round4/lexical.cpp) | 事件历史、转移计数和历史文本哈希 |
| [model.py](round4/model.py) · [calibrate.py](round4/calibrate.py) | 排序网络、采样校正和重复边概率校准 |
| [run.py](round4/run.py) · [report.py](round4/report.py) | 训练、重载验证、配对区间与汇总 |
| [audit.py](round4/audit.py) · [check_transitions.py](round4/check_transitions.py) | 负例、时间边界、历史频率和跨目标转移的独立检查 |

完整运行后，`runs/round4` 中的 primary.csv 保存四项主比较，macro.csv 和 summary.csv 分别保存组均值与各图均值及样本标准差。seeds.csv 保存各种子 MRR、Hits@1/3/10，paired.csv 保存配对差值和区间，groups.csv 保存首次与重复访问结果。各图目录下的 scores 保存权重与逐查询排名。请勿把数据集、模型文件或逐事件记录提交到仓库。

### 第四轮数据与引用

- [DTGB](https://github.com/zjs123/DTGB) 的八份图。文本实验仅使用严格早于查询时刻的事件记录。
- Kumar、Zhang 和 Leskovec，[Predicting Dynamic Embedding Trajectory in Temporal Interaction Networks](https://snap.stanford.edu/jodie/)，KDD 2019。外部图为 Wikipedia、Reddit 和 LastFM，仅使用边和时间。
- Reddit 使用 [TGL 发布的边表](https://github.com/amazon-science/tgl/blob/main/down.sh)。已将节点编号和毫秒时间戳与原始文件逐行核对。下载脚本按[校验值](round4/sources.sha256)核查源文件。使用数据请遵循各发布方条款。

原投稿方案保留为早期研究设想。本文库没有复现其中提到的所有模型或投稿政策。各轮实验的结论和适用范围见相应报告。
