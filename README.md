# Link-prediction

动态链路预测实验，研究历史交互顺序、负采样分布和重复访问对排序的影响。

## 论文预印本 · AAAI 2027 模板

**[When Does Pooling Matter for Temporal Link Prediction?（正文与附录合订版，13 页）](paper/aaai2027/full.pdf)**

[主论文 PDF](paper/aaai2027/paper.pdf) · [技术附录 PDF](paper/aaai2027/supplement.pdf) · [复现清单 PDF](paper/aaai2027/checklist.pdf) · [LaTeX 源码与编译说明](paper/aaai2027/)

论文区分了两种收益，一种来自增加候选相关的历史记录，另一种来自逐条编码后再汇总。附录 A 给出六个事件构成的反例与完整证明，附录 B 至 E 收录特征定义、复现步骤、逐种子结果和早期实验。

## 最新结果 · 第十轮路径重排与留一图迁移

[完整报告](RESULTS.md) · [预定方案](round10/PLAN.md) · [验证选择](round10/SELECTION.md) · [代码与审计](round10/)

在三张图上联合训练时，路径池从四条扩到八条、再学习候选内部的相对权重，验证选定模型的五种子测试宏平均 MRR 从 **0.794010 提高到 0.794118**。同样读取八条记录的等权模型达到 0.794085。固定八条后，学习权重对 Coin 的帮助最大。宏平均上这部分增益对训练种子敏感。

| 联合测试 MRR | 四条等权 | 八条等权 | 八条重排 |
|---|---:|---:|---:|
| Review | 0.562138 | 0.562296 | 0.562280 |
| Coin | 0.897360 | 0.897248 | 0.897349 |
| Flight | 0.922531 | 0.922711 | 0.922724 |
| 等权平均 | 0.794010 | 0.794085 | **0.794118** |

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
