# When Does More Path Evidence Help Temporal Link Prediction?

[**阅读合订版（17 页）**](full.pdf) · [主论文（8 页，含参考文献）](paper.pdf) · [技术附录（9 页）](supplement.pdf) · [复现清单（2 页）](checklist.pdf)

这份英文预印本使用 [AAAI-27 官方作者套件](https://aaai.org/wp-content/uploads/2026/05/AuthorKit27.zip)。主论文和附录使用 `preprint` 模式，作者暂填 Anonymous Authors。GitHub 仓库公开显示项目身份。合订版供连续阅读，主论文、附录和复现清单各有独立的 PDF。本项目尚未向会议投稿。

## 论文内容

在 Review、Coin、Flight 上，增加候选相关的历史记录后，Paths 的五种子宏平均 MRR 从 Base 的 0.792211 提高到 0.794010。先汇总相同记录再编码的 Pooled 达到 0.794000。正文分析两种编码顺序在首次连接和重复连接上的差异。此前各轮已使用同一批公开测试查询，结果未提交官方排行榜。详见[原始四条记录实验](../../ROUND9.md)。

[第十轮](../../RESULTS.md)增加了八条等权（Wide）和八条重排（Rank）的对照。联合测试宏平均分别为 0.794085 和 0.794118。留出目标图时，四条基线为 0.649404，八条重排为 0.643774。正文第 7 页展示了留图对首次和重复连接影响的差异，该对比属于事后分析。

| 位置 | 内容 |
| --- | --- |
| [主论文](paper.tex) | 方法、命题与构造、实验设计、主结果、分组分析和局限 |
| [附录 A](supplement.tex#L24) | 六事件反例、输入相等的证明和能区分两段历史的网络 |
| [附录 B](supplement.tex#L84) | 历史更新、量化字段、128 维特征、存储与计算量 |
| [附录 C](supplement.tex#L163) | 数据划分、采样、训练、验证选择与时间块重采样 |
| [附录 D](supplement.tex#L214) | 逐种子结果、Hits、配对区间与首次连接贡献 |
| [附录 E](supplement.tex#L363) | 早期实验和不同评测协议的适用范围 |
| [附录 F](supplement.tex#L423) | 路径重排的成对分解、冻结权重干预、按支持数量分组和留图实验 |
| [复现清单](checklist.tex) | 按当前代码和实验材料填写的 31 项回答 |

## 编译

从仓库根目录执行以下命令。编译直接使用已提供的矢量图，无须下载数据或运行训练。

```bash
cd paper/aaai2027
./build.sh
```

推荐 TeX Live 2026，包括 pdfLaTeX、BibTeX、latexmk、newtx、推荐字体、natbib、caption、placeins、booktabs、amsmath 和 xcolor 等。另需 Poppler 的 `pdfinfo` 和 `pdfunite`。中间文件在 `_build/`，最终的四份 PDF 位于本目录。[参考文献](references.bib)使用官方的 `aaai2027.bst` 排版。`aaai2027.sty` 和 `aaai2027.bst` 均保留原文件。官方清单独立编译时在文末条件分支内结束文档，TeX Live 2026 会记录一条条件未闭合提示。已核对两页清单的内容。

如需重画四张图，可在本目录运行 `python3 figures/draw.py`，然后重新编译。绘图脚本使用 ReportLab、fontconfig 和 Liberation Sans。图中数值取自本版论文的实验汇总，更新实验后需同步更新[绘图脚本](figures/draw.py)。

## 复核实验

[第七轮](../../round7/PLAN.md)提供事件和候选，[第八轮](../../round8/PLAN.md)训练 Base，[第九轮](../../round9/PLAN.md)训练 Pooled 和 Paths。主模型按[事先记录的验证结果](../../round9/SELECTION.md)选定。[第十轮方案](../../round10/PLAN.md)说明如何生成八条路径记录、训练和核验两种协议。[第十轮选择记录](../../round10/SELECTION.md)仅用于联合训练。使用上述实验环境并准备好历史缓存和逐查询预测后，在仓库根目录运行以下命令。

```bash
./run_tests.sh
python -m round9.first_contact --verify-history
python -m round10.report joint test
python -m round10.report transfer test
python -m round10.shift --verify-history
```

[反例测试](../../tests/test_round9_separation.py)直接比较两段历史的输入和网络输出。[分组核验脚本](../../round9/first_contact.py)从事件流重建正反向历史标记和重复权重，复算各组差值、时间块区间及其对宏平均提升的贡献。

## 投稿前确认

依据 [AAAI-27 主轨要求](https://aaai.org/conference/aaai/aaai-27/main-technical-track-call/)、[投稿说明](https://aaai.org/conference/aaai/aaai-27/submission-instructions/)和[补充材料说明](https://aaai.org/conference/aaai/aaai-27/supplementary-material/)，本版将完整证明和扩展实验放在独立附录，复现清单单独保存。若用于 AAAI 2028，请按当年公告重新核对模板、页数、匿名要求和附件规则。

本稿的文字组织、排版和实验复核有 AI 辅助。正式投稿前，作者须复核正文、引用、署名、清单答案和当届披露要求。当前代码在仓库内，尚未另行打包为匿名代码附件，清单也未代作者承诺未来的授权条款。
