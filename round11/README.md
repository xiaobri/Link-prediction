# 第十一轮复现

[实验计划](PLAN.md) · [结果与适用范围](../ROUND11.md) · [LNCS 稿件](../paper/cicai/)

## 准备输入

从仓库根目录运行，使用前几轮的 Python 3.10、PyTorch 2.4.0、NumPy 2.2.6、pandas 2.3.3 和 scikit-learn 1.7.2 环境。编译需要支持 AVX2、F16C 的 CPU、g++、OpenMP 和 Python 开发头文件。正式训练与评测需要一张 CUDA GPU，单进程显存上限取空闲显存的 70% 和 12 GiB 中的较小值。完整留图训练实测峰值约 7.01 GiB，运行前确保显存有余量。各阶段可以分进程执行。

将 LP_ROOT 设到已有实验根目录。使用[第七轮](../round7/PLAN.md)、[第八轮](../round8/PLAN.md)、[第九轮](../round9/PLAN.md)、[第十轮](../round10/PLAN.md)的相同版本。已有完整缓存时只需以下文件。

- 在 runs/round7/{review,coin,flight} 下保留 events.npy、test_rows.npy、test_mult.npy 和 test_x.npy。
- 第八轮各图的 train_x.npy、test_x.npy，第九轮和第十轮各图的 train_paths.npy、test_paths.npy。
- 第十轮各图的 recency_test.npy 和 joint_rerank_0_test.npy 至 joint_rerank_4_test.npy，用于重复边基线和相同种子对照。旧迁移结果不参与第十一轮计算。

两张新图取自 TGB-Seq 的 [Flickr](https://huggingface.co/datasets/TGB-Seq/Flickr) 与 [YouTube](https://huggingface.co/datasets/TGB-Seq/YouTube)，共四份文件。[prepare.py](prepare.py) 核对 SHA-256、官方 split 列、完整负例及候选顺序。按前几轮的目录约定将两张新图放到 runs/round7、round8、round9 的独立图名子目录。原三图的 SIZES 常量和缓存保持不变。除已有三图输入外，建议再预留 70 GiB。TGB-Seq 的评测器直接从固定源码导入。

```bash
set -euo pipefail
: "${LP_ROOT:?请设置为前几轮实验根目录}"
mkdir -p "$LP_ROOT/vendor"
if [[ ! -d "$LP_ROOT/vendor/TGB-Seq" ]]; then
    git clone https://github.com/TGB-Seq/TGB-Seq.git "$LP_ROOT/vendor/TGB-Seq"
fi
git -C "$LP_ROOT/vendor/TGB-Seq" checkout c1ee801ea4301c2f944f5b3da10cbc5310fa4f68
# TGB_DIR 指向第七轮固定的 TGB 仓库，提交 0e12151485e3a61427a783d4f39f4a19d7735f4b
export TGB_DIR="${TGB_DIR:-$LP_ROOT/TGB}"
export PYTHONPATH="$TGB_DIR:$LP_ROOT/vendor/TGB-Seq${PYTHONPATH:+:$PYTHONPATH}"
export OMP_THREAD_LIMIT=4 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
./build.sh
./run_tests.sh
./round11/fetch.sh
python -m round11.prepare Flickr
python -m round11.prepare YouTube
python -m round11.verify history Flickr YouTube review coin flight
GPU=0 ./round11/run.sh
```

从空目录仅复现新增图时，可省去三图数据和第十轮输出。准备两图后运行下方单图命令。若只执行新增图评测，TGB-Seq 评测器已足够。完整单元测试另需 TGB 官方评测器。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
python -m round11.verify history Flickr YouTube
python -m round11.train single Flickr YouTube --smoke
python -m round11.evaluate single Flickr YouTube --smoke
python -m round11.train single Flickr YouTube --resume
python -m round11.verify single Flickr YouTube
python -m round11.evaluate single Flickr YouTube
python -m round11.report single Flickr YouTube
```

## 计算约定与检查

- [训练](train.py)支持 single 和 transfer，目标按命令行顺序执行。中断后加 `--resume`，已完成模型通过元数据与更新数检查后跳过。只在输入相同的情况下续跑。各进程使用互不重叠的目标列表。修改输入时使用新的输出目录。
- [评测](evaluate.py)只读取最终权重，正式模式仅使用测试面板。冒烟测试在训练面板前 1,024 行检查训练和重载，使用单独文件，不写测试预测。对 TGB 以事件次数展开核对官方 MRR。对 TGB-Seq 用原始 CSV 顺序，对照官方返回的逐行 float32 倒数排名，报告用双精度汇总。
- [审计](verify.py)在 CPU 上独立重建训练标准化向量和所有测试正例的历史标记。漂移检查在同一批目标重复正例上比较两种标准化的截断比例，先用 NumPy 双精度重建统计量，按事件数计权。只诊断分布，不改变推理参数。对新图不能按 TGB 分位点重切。
- [汇总](report.py)默认报告整个协议，显式给图名时只读取指定图。输出五个种子各自的 MRR、均值、样本标准差、差值、胜出次数和种子与时间块交叉重采样区间。原三图全部存在时另算三图宏平均。fixed、rerank 对应论文 Wide、Rank。joint 指联合 Rank。seen_first 把有同向历史的候选排在前面，组内保持迁移 Rank 的顺序和并列，仅作补充诊断。新图的 supported 和 unsupported 按真实目标是否有至少一条记录分组，属于探索分析。
- 输出位于 `$LP_ROOT/runs/round11/<图名>/`。单图 75 份、留图 45 份正式权重及其逐事件或去重查询排名单独保存。诊断另存 15 份 seen_first 倒数排名。旧协议仍可按原脚本完整复现。不要把运行输出、数据或第三方仓库放进 Git。
