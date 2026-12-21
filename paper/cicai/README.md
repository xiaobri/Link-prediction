# When Does Path Evidence Help Compact Feature-Based Temporal Link Predictors?

[主论文 PDF](paper.pdf) · [独立补充材料 PDF](supplement.pdf) · [中文实验报告](../../ROUND13.md) · [实验复现](../../round13/README.md)

当前英文匿名稿使用 [CICAI 2026 征稿说明](https://cicai.caai.cn/15967/list.html)所链接的 [Springer LNCS 作者套件](https://cmsfiles.zhongkefu.com.cn/meetcmsrengongzhineng/upload/ueditor/20260120/1768881908662564.zip)。按该届规则排为 US Letter 单栏，技术正文 10 页、参考文献 1 页。13 页补充材料独立编译。投稿年份尚未指定，2026 年要求仅作本版排版依据。若用于后续届次，应以该届最终公告为准。

## 阅读顺序

| 位置 | 主要内容 |
|---|---|
| [第 1 至 2 页](paper.pdf#page=1) | 摘要与引言介绍路径压缩、首次接触和扩散对照 |
| [第 3 至 5 页](paper.pdf#page=3) | Fig. 1 历史查询与打分流程，Table 1 覆盖 128 个 Base 坐标，Proposition 1 给出反例与证明 |
| [第 6 至 7 页](paper.pdf#page=6) | 数据接触历史、采样与步数，Table 3 对照外部结果、单图与联合训练 |
| [第 7 至 9 页](paper.pdf#page=7) | Table 4 的六图结果、局部证据与扩散、缓存吞吐和 GraphMixer 对照 |
| [第 9 至 10 页](paper.pdf#page=9) | Table 5 的五个等步数迁移模型、Table 6 的无标签在线标准化与重复边诊断 |
| [补充材料第 1 至 6 页](supplement.pdf) | 16 个缩放常数、170 个轻量模型和 15 个 GraphMixer 模型逐种子 MRR、配对区间、冻结 Rank 对照与计时 |
| [补充材料第 7 至 13 页](supplement.pdf#page=7) | Mean8 误差界、新增 235 个神经模型的比较、计时、覆盖率、两个外部方法的本地复现、同列表融合与迁移 |

论文沿用第八至[第十轮](../../ROUND10.md)的联合训练结果，[第十一轮](../../round11/PLAN.md)原有比较与[第十二轮](../../round12/PLAN.md)追加分析分开标注。外部数值依据 [ClockRace 表 1](https://arxiv.org/pdf/2611.35910#page=7) 与 [TGB-Seq 正式论文表 4](https://proceedings.iclr.cc/paper_files/paper/2025/file/db5ca61dbc08cf5143c05ad2d1b0b2ca-Paper-Conference.pdf#page=10)。[第十三轮](../../ROUND13.md)复现 [Time-decay PPR](../../round13/PPR.md) 与 [Smoothed-Count](../../round13/COUNT.md)。新增图使用 [TGB-Seq](https://github.com/TGB-Seq/TGB-Seq) 的官方评测器、划分和测试候选。

## 编译与校验

从仓库根目录执行以下命令。随稿的三张图是矢量 PDF，编译不读取训练数据、模型或日志。

```bash
cd paper/cicai
./build.sh
```

已用 TeX Live 2026 验证，包括 pdfLaTeX、BibTeX、latexmk、aliascnt、cm-super、amsmath、amssymb、graphicx、array、booktabs 和 hyperref。另需 Python 3 及 Poppler 的 pdfinfo、pdftotext、pdffonts 和 pdfdetach。中间文件在 _build/。脚本检查未解析的引用、越界排版、缺字、页面尺寸、字体嵌入、PDF 作者字段、正文章节页数和附件的字节一致性。最终写入 paper.pdf、supplement.pdf，并生成可独立编译的 source.zip。压缩包是本地构建产物，不进版本库。

[绘图脚本](figures/draw.py)使用 ReportLab、fontconfig 和 Liberation Sans。在本目录运行 `python3 figures/draw.py` 后重新编译即可。图表是本版数值的静态快照。更新实验时需同步更新 [results.tex](results.tex)、[transfer.tex](transfer.tex)、[seeds.tex](seeds.tex)、[supplement.tex](supplement.tex)、[controls.tex](controls.tex)、[compression.tex](compression.tex) 与图中数值。

[llncs.cls](llncs.cls) 为套件自带的 2.20 版，[splncs04.bst](splncs04.bst) 为同一套件的参考文献样式。二者保留原文件字节。TeX Live 2026 会提示 aliascnt 已过时，参考文献还有一处行内间距较宽的提示，两份 PDF 均无越界行。以下为 SHA-256。

```text
ba10ad95b4dacd81dbb80bab5631d2af54a32e2f865dd12e3e5d4920655ec40f  CICAI2026 AuthorKit.zip
f1be281bc631f07c4405566d64b294ec8df018e75e6d6c6c643cbdd5806677a5  llncs.cls
a370ad563909f7264038e3388d59036306c3ecd53c6de26279ba921f3a9979df  splncs04.bst
```

## 匿名与使用范围

本稿未填作者、单位、致谢或投稿编号。若已获得编号且当届需要显示，可在两个主文件的文档类之前定义 `\def\CICAISubNumber{实际编号}`。公开仓库有可识别的账号与项目历史，匿名稿没有引用本仓库。正文第 6 页的匿名代码链接使用相对路径，指向同目录 `supplement.pdf` 的 `code` 锚点。请保留这两个文件名。补充材料首页有回形针，离线可取出 `anonymous-code.zip`。有些阅读器只支持附件面板，或分别显示文件图标和附件目录中的同一份文件。也可在本目录执行以下命令。

```bash
pdfdetach -savefile anonymous-code.zip -o anonymous-code.zip supplement.pdf
```

[打包工具](package_code.py)按文件类型只收录相关源码、测试、启动脚本和独立复现指南，去除原始时间戳，不含 Git 历史、身份信息、数据、模型及预测。完整仓库编译自动生成附件。独立 `source.zip` 已含附件，可解压后直接执行 `./build.sh`。构建另生成 `review.zip`，包含两份 PDF 和独立的匿名代码包，供无法显示 PDF 附件的阅读器使用。匿名材料没有依赖外部托管服务。

实验实现、分析、英文写作和排版使用了 AI 辅助。正式投稿前需由作者复核实验记录、文献、署名、匿名和当届披露要求。本次没有提交会议、预印本平台或排行榜。
