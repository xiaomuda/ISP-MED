# V1 的 P 峰什么时候值得换点？

## 一、先查最像的反例

**II 导联引导 V1 在峰谷间选择已有明确先例。** [CN1](https://patents.google.com/patent/CN103549951B/zh) 的说明书 A2 和 B2 公开了这种比较。该文献中的 20 ms 用于导联间临近判断，本实验的 ±20 ms 用于对照专家参考评分，两者用途不同。不能把换导联、加波谷或把时间阈值取成 38 ms 单独作为原创依据。

值得检验的问题是，**当一个替换建议更接近 II 的预测时，什么证据足以保留 V1 原点？** 考察分割区间与原始时差历史能否减少误改，以及为此放弃多少次纠错。

## 二、Agent 怎样修订假设

| 节点 | 待查说法 | 同篇要素匹配 | 决策 |
|---|---|---|---|
| A | 用多导联时间信息辅助 P 峰定位 | [CN1](https://patents.google.com/patent/CN103549951B/zh)、[CN5](https://patentimages.storage.googleapis.com/27/f9/45/779082eef86bc5/CN109893119B.pdf#page=8)、[CN6](https://patents.google.com/patent/CN110013247A/zh)、[WO1](https://patents.google.com/patent/WO2021143401A1/zh)、[L1](https://eurasip.org/Proceedings/Eusipco/Eusipco2024/pdfs/0001402.pdf#page=3) | 已有单篇材料覆盖这些要素，撤回宽泛主张。 |
| B | 以 II 的时间位置比对 V1 的极大值和极小值 | [CN1](https://patents.google.com/patent/CN103549951B/zh) | 已有单篇材料覆盖这些要素，撤回宽泛主张。 |
| C | 使用历史时间信息筛选当前 P 波候选 | [CN6](https://patents.google.com/patent/CN110013247A/zh)、[L2](https://lig-membres.imag.fr/portet/publications/portet_physiological_measurement_P_wave.pdf#page=7)、[L3](https://pmc.ncbi.nlm.nih.gov/articles/PMC7970665/) | 已有单篇材料覆盖这些要素，撤回宽泛主张。 |
| D | 用分割结果和阈值辅助波形定位 | [L5](https://www.mdpi.com/1424-8220/24/14/4645) | 已有单篇材料覆盖这些要素，撤回宽泛主张。 |
| E | 仅在时差门槛通过、同一预测区间支持且无稳定历史偏移时换点，否则回退原坐标 | 未命中完整组合 | 有待核实的要素缺少正面标记，需阅读全文和扩展检索。 |

单篇匹配要求同一份证据卡具备全部指定标签。标签依据公开原文、摘要或索引片段整理，缺标签只代表未标引。节点 E 中三个专门条件没有据此获得新颖性证明。查看[逐步日志](trace.jsonl)中的检索词、候选排名、未标引标签、打分及停止条件。

## 三、与最接近工作的差异

| 对照 | 对方已做 | 还要区分什么 |
|---|---|---|
| [CN1](https://patents.google.com/patent/CN103549951B/zh) | 说明书在 QRS 起点前 200 ms 找最大值和最小值，用 II 导联极大值比对 V1 的两个极值。先在 II 和 aVF 间判断时间差小于 20 ms 并检查幅值关联，后续导联沿用关联原则。 | 本实验从已选 V1 点出发，用显著度保留至多三峰一谷，并分别检查原点分歧、新点距离和改善量。专利已披露跨导联比对峰谷的核心想法。 |
| [CN6](https://patents.google.com/patent/CN110013247A/zh) | 当条件满足时用 PP 间期聚类筛选候选，再根据其他导联相应位置的支持数量决定保留或排除。 | 跨拍节律加多导联校正已有相似技术。需要比较 PP 间期与跨导联有符号时差，明确否决后是保留原点还是移除检测。 |
| [CN5](https://patentimages.storage.googleapis.com/27/f9/45/779082eef86bc5/CN109893119B.pdf#page=8) | 超过半数导联支持时，在缺波导联相应时刻附近查找满足幅值条件的特征波，缺乏多数支持时去除多余 P 波。 | 跨导联支持目标导联局部搜索和保留已有点都有先例。还需区分补检、删除与换点。 |
| [WO1](https://patents.google.com/patent/WO2021143401A1/zh) | 双导联去除 T 波干扰后，对位置排序，将相邻 QRS 之间 60 ms 内的多个 P 波融合。 | 双导联位置融合和时间阈值均已有依据。这里评价目标导联候选是否替换原峰，并追踪新增和损失。 |
| [L1](https://eurasip.org/Proceedings/Eusipco/Eusipco2024/pdfs/0001402.pdf#page=3) | 以显著度在生理窗口中识别波形。检出导联不足三分之一时剔除，至少三分之二时用平均坐标校正。两导联情况下也处理同波匹配。 | 对照时应拆开多导联位置汇总和同一导联内的重新选点。 |
| [L3](https://pmc.ncbi.nlm.nih.gov/articles/PMC7970665/) | 从正向和负向信号中提取候选，再将候选的 PR 间期与前 10 个 P 波的平均 PR 间期比较，依据偏差选点。 | 同导联 PR 历史和同拍跨导联时差的定义不同。 |
| [L5](https://www.mdpi.com/1424-8220/24/14/4645) | 先训练卷积编码解码网络，再从概率信号中用训练得到的阈值测量代表心拍的波形边界。 | 神经网络结合阈值测量已有工作。应分开检验整段分割输出能否否决一次跨导联替换。 |
| [C2](https://github.com/Skorik99/ISP-MED/blob/75933dec419cfa785d47a0d99a9dcca4e1522b5a/delineation_code/utils/unet_dataloader.py#L35-L94) | 默认读取 II 导联，在合法三元组中使用起点与终点生成波段标签，未把中间的 P 峰采样点作为独立学习目标。 | 模型输出波段只能提供辅助信息，需要另外验证目标导联的峰位。 |

## 四、回到代码和实验

1. [候选生成与门槛](../experiments/v1_gate.py)保留 V1 的前三个局部极大值和一个最显著极小值。有原点时，最近的拟换点距 II 预测不超过 40 ms，且至少比原点近 10 ms。原点与 II 的差距还要达到训练所得 38 ms。无原点时按 40 ms 条件尝试补检。
2. [区间与历史](../experiments/fusion.py)使用完整 10 秒输入的 U-Net 预测。区间条件检查 II 预测和 V1 拟换点是否同在一个 P 波段。历史条件检查前三拍原始 V1−II 时差及当前时差与前三拍中位数的偏差是否都不超过 10 ms。历史稳定或区间不支持时，双保护保留原点。修正坐标不写回历史。
3. Agent 独立读取[冻结坐标表](../results/fusion_points.csv)的 995 拍，按 V1 峰与人工峰相距不超过指定容差，且位于 P 区间、500 Hz 采样点 375 至 4625 内判定命中。下表新增和丢失均逐拍与 p2 比较。

| 容差 | 策略 | 命中 | 新增 | 丢失 | 新增减丢失 | 新增减两倍丢失 |
|---|---|---:|---:|---:|---:|---:|
| ±20 ms | p2 原点 | 538 | 0 | 0 | +0 | +0 |
| ±20 ms | 38 ms | 722 | 231 | 47 | +184 | +137 |
| ±20 ms | 38 ms + 区间 | 727 | 219 | 30 | +189 | +159 |
| ±20 ms | 38 ms + 历史 | 721 | 214 | 31 | +183 | +152 |
| ±20 ms | 38 ms + 区间 + 历史 | 720 | 202 | 20 | +182 | +162 |
| ±40 ms | p2 原点 | 626 | 0 | 0 | +0 | +0 |
| ±40 ms | 38 ms | 827 | 244 | 43 | +201 | +158 |
| ±40 ms | 38 ms + 区间 | 827 | 228 | 27 | +201 | +174 |
| ±40 ms | 38 ms + 历史 | 824 | 226 | 28 | +198 | +170 |
| ±40 ms | 38 ms + 区间 + 历史 | 819 | 211 | 18 | +193 | +175 |

±20 ms 下，38 ms 规则丢失的 47 拍分布在 19 条记录，其中前三条合计 24 拍。误改集中促使 Agent 检查记录内的稳定偏移。

**把每次新增记作 1，把每次误改的代价设为 λ。** 当前 λ 取 1，±20 ms 的最高分策略为 **38 ms + 区间**。

相比只用区间，双保护少误改 10 拍，也少救回 17 拍。两种策略得分相同的代价为 λ = 17/10 = 1.70。这只是两条候选规则在这批记录上的交点。λ 是敏感性分析假设，未按临床损失或独立数据校准。

结果基于专家 QRS 锚点、离线邻拍和有完整 P 波参考的样本。不能由此估计实时性能、无 P 误报或处置风险。数据多次用于开发，不能把同批记录的最高分解释为独立验证。同一记录内心拍相关，[记录级分析](../results/record_audit.md)只覆盖其中的基础方法。

## 五、检索范围和证据

Europe PMC 题录快照时间为 2026-12-22T02:16:36+00:00。每个查询最多保留前 8 条，共取回 26 条，按 DOI 或来源编号合并后有 25 条。下方另外整理了 21 张带定位信息的证据卡，含摘要、论文、专利文本和源码。两部分有重合。

| 检索主题 | 服务返回总数 | 收录题录 |
|---|---:|---:|
| [lead](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=TITLE_ABS%3A%28%22P+wave%22+OR+%22P-wave%22%29+AND+TITLE_ABS%3A%28multilead+OR+%22multi-lead%22+OR+%22cross-lead%22%29+AND+TITLE_ABS%3A%28detection+OR+delineation+OR+localization%29&format=json&pageSize=8) | 8 | 8 |
| [pair](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=TITLE_ABS%3A%28%22P+wave%22+OR+%22P-wave%22%29+AND+TITLE_ABS%3A%28%22lead+II%22+AND+V1%29+AND+TITLE_ABS%3A%28algorithm+OR+delineation+OR+detection%29&format=json&pageSize=8) | 2 | 2 |
| [history](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=TITLE_ABS%3A%28%22P+wave+detection%22+OR+%22P-wave+detection%22%29+AND+TITLE_ABS%3A%28adaptive+OR+template+OR+interval+OR+tracking%29&format=json&pageSize=8) | 18 | 8 |
| [mask](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=TITLE_ABS%3A%28%22ECG+delineation%22+OR+%22electrocardiogram+delineation%22%29+AND+TITLE_ABS%3A%28segmentation+OR+%22U-Net%22+OR+%22encoder-decoder%22%29&format=json&pageSize=8) | 11 | 8 |
| [veto](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=TITLE_ABS%3A%28%22P+wave%22+OR+%22P-wave%22%29+AND+TITLE_ABS%3A%28%22ECG+delineation%22+OR+%22ECG+segmentation%22%29+AND+TITLE_ABS%3A%28rejection+OR+%22confidence%22+OR+%22interlead%22+OR+%22inter-lead%22+OR+%22time+lag%22%29&format=json&pageSize=8) | 0 | 0 |
| [combined](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=TITLE_ABS%3A%28%22P+wave%22+OR+%22P-wave%22%29+AND+TITLE_ABS%3A%28multilead+OR+%22cross-lead%22+OR+%22interlead%22+OR+%22multi-lead%22%29+AND+TITLE_ABS%3A%28segmentation+OR+mask%29+AND+TITLE_ABS%3A%28%22time+lag%22+OR+%22time+difference%22+OR+%22history%22+OR+%22hysteresis%22+OR+%22fallback%22%29&format=json&pageSize=8) | 0 | 0 |

题名和摘要检索可能漏掉只在正文出现的实现细节。联合查询的零命中不能证明没有相同方案。详见[原始检索式与返回标识](europepmc.json)、[网页补查记录](queries.md)和[证据卡](evidence.json)。

### 可逐条复核的依据

- [CN1](https://patents.google.com/patent/CN103549951B/zh) · CN103549951B · 一种基于心电图12导联关联计算的P波信息测量方法。说明书 A2、B2 及权利要求 1、2。2015-07-15 授权公告。说明书在 QRS 起点前 200 ms 找最大值和最小值，用 II 导联极大值比对 V1 的两个极值。先在 II 和 aVF 间判断时间差小于 20 ms 并检查幅值关联，后续导联沿用关联原则。
- [CN2](https://patents.google.com/patent/CN108294745B/zh) · CN108294745B · 多导联心电图信号中P波、T波起止点检测方法及系统。摘要、虚拟导联合成模块、权利要求。评价导联后选取三路叠加为虚拟导联，在合成信号上定位，进一步用动态阈值求边界。
- [CN3](https://patents.google.com/patent/CN112438735B/zh) · CN112438735B · 一种心电图P波检测方法、分析装置以及存储介质。摘要及说明书图 11 前的候选波筛选。选择符合条件的心拍建立平均模板，从参考 P 波提取信息，比较候选波幅值和时限。
- [CN4](https://patents.google.com/patent/CN105030228B/zh) · CN105030228B · 在心电信号中确定其P波位置的方法及装置。说明书 S13 至 S15。由 CN103549951B 引证链扩展。在 QRS 起点确定的时间窗内找 P 峰，计算两侧拐点并分段拟合起止位置。
- [CN5](https://patentimages.storage.googleapis.com/27/f9/45/779082eef86bc5/CN109893119B.pdf#page=8) · CN109893119B · 多导联 P 波位置补充和剔除。说明书第 0069 至 0072 段。超过半数导联支持时，在缺波导联相应时刻附近查找满足幅值条件的特征波，缺乏多数支持时去除多余 P 波。
- [CN6](https://patents.google.com/patent/CN110013247A/zh) · CN110013247A · 一种心电图P波和T波的检测、区分与定位方法。公开文本权利要求 9，P 波初步定位与多导联位置校正。当条件满足时用 PP 间期聚类筛选候选，再根据其他导联相应位置的支持数量决定保留或排除。
- [US1](https://patents.google.com/patent/US20210076969A1/en) · US20210076969A1 · Method and system to detect p-waves in cardiac arrhythmic patterns。公开文本，检索 threshold peak rejection 与 absolute maximum。比较个体片段或合并片段的峰值特征与门限，并拒绝不符合条件的候选。
- [WO1](https://patents.google.com/patent/WO2021143401A1/zh) · WO2021143401A1 · 一种用于心电信号中P波和T波的检测方法和装置。双导联情形，步骤 182 至 184 前的位置融合。双导联去除 T 波干扰后，对位置排序，将相邻 QRS 之间 60 ms 内的多个 P 波融合。
- [C1](https://github.com/JonasEmrich/prominence-delineator) · JonasEmrich/prominence-delineator。README，Limitations 与示例。公开实现提供清理、R 峰检测和基于显著度的波形定位接口。
- [C2](https://github.com/Skorik99/ISP-MED/blob/75933dec419cfa785d47a0d99a9dcca4e1522b5a/delineation_code/utils/unet_dataloader.py#L35-L94) · Skorik99/ISP-MED · U-Net 标注转换。unet_dataloader.py 第 36、83 至 94 行。默认读取 II 导联，在合法三元组中使用起点与终点生成波段标签，未把中间的 P 峰采样点作为独立学习目标。
- [D1](https://physionet.org/content/ludb/1.0.1/) · PhysioNet · Lobachevsky University Electrocardiography Database 1.0.1。Data Description，DOI 10.13026/eegm-h675。每条 10 秒，500 Hz，12 导联，专家对各导联分别标注 P、QRS、T 波的峰和边界。
- [L1](https://eurasip.org/Proceedings/Eusipco/Eusipco2024/pdfs/0001402.pdf#page=3) · Emrich 等，2024，Physiology-Informed ECG Delineation Based on Peak Prominence。EUSIPCO，II-C 和 II-D，第 2 至 3 页。以显著度在生理窗口中识别波形。检出导联不足三分之一时剔除，至少三分之二时用平均坐标校正。两导联情况下也处理同波匹配。
- [L10](https://pubmed.ncbi.nlm.nih.gov/29792645/) · A Novel and Fast P Wave Detection Algorithm in ECG Signals，2017。中文论文英文摘要，PMID 29792645。多导联算法先处理 QRS-T，再结合低通差分与切线法求 P 波起止点。
- [L2](https://lig-membres.imag.fr/portet/publications/portet_physiological_measurement_P_wave.pdf#page=7) · Portet，2008，P wave detector with PP rhythm tracking。3.3 至 3.5 节，公式 6，DOI 10.1088/0967-3334/29/1/010。根据近期 P 波间期预测搜索位置，使用历史幅度中位数筛选候选，再结合幅度和宽度选择。
- [L3](https://pmc.ncbi.nlm.nih.gov/articles/PMC7970665/) · Hossain 等，2019，An Accurate QRS Complex and P Wave Detection in ECG Signals Using Complete Ensemble Empirical Mode Decomposition Approach。P 峰选择算法，检索 previous M。从正向和负向信号中提取候选，再将候选的 PR 间期与前 10 个 P 波的平均 PR 间期比较，依据偏差选点。
- [L4](https://publikationen.bibliothek.kit.edu/1000128293/101314345#page=5) · Pilia 等，ECGdeli。图 4、图 5 附近，Sync_Beats.m。逐导联进行 P、QRS、T 定位，再依据多导联投票处理缺少多数支持的心拍。
- [L5](https://www.mdpi.com/1424-8220/24/14/4645) · Delineation of 12-Lead ECG Representative Beats Using Convolutional Encoder–Decoders with Residual and Recurrent Connections。Sensors 2024，图 2、图 8、图 9。先训练卷积编码解码网络，再从概率信号中用训练得到的阈值测量代表心拍的波形边界。
- [L6](https://www.sciengine.com/doi/pdf/59572BAD6A2B445EBBCF383A9403D5F1#page=5) · 熊鹏等，基于平稳和连续小波变换融合算法的心电信号P、T波检测。第 2 节和第 1445 页。融合两类小波，平滑候选段并对过零点做尺度时移修正，减轻毛刺和重构位置偏差。
- [L7](https://pubmed.ncbi.nlm.nih.gov/19692287/) · Ghaffari 等，2009，A robust wavelet-based multi-lead Electrocardiogram delineation algorithm。摘要，PMID 19692287。多导联小波定位使用可变阈值，并区分波形向上或向下。
- [L8](https://pubmed.ncbi.nlm.nih.gov/38870233/) · Joung 等，2024，Deep learning based ECG segmentation for delineation of diverse arrhythmias。摘要，PMID 38870233。基于类 U-Net 分割后处理波形边界，并检验常见基准与特定心律下的表现差异。
- [L9](https://pubmed.ncbi.nlm.nih.gov/42456448/) · Chen 等，2026，GLF-Net: A quasi-periodic prior-guided waveform segmentation network for ECG delineation。摘要，PMID 42456448。利用 R 峰先验划分心拍，再借助局部特征和全局时间依赖进行波形分割。

## 六、保留什么，如何反驳

可保留的研究假设是，在更换 V1 原点前同时检查预测区间和未经回写的导联时差历史，可能降低连续误改，但也可能持续保留错误峰。现有比较已经显示这种代价。如果分割区间错位或某条记录的 V1 持续选错，稳定性本身不能证明选对。

下一步应先冻结门槛和代价，再用未参与设计的记录比较单阈值、区间、历史和双保护。比较按记录配对的增益、误改和连续误改最长长度，增设自动 QRS、无 P 标签和节律变化组。若独立样本未降低误改，或代价加权收益无改善，应放弃相应的保护条件。

若需进一步评估专利潜力，应扩展到 CNIPA、PATENTSCOPE、Espacenet 的同族和引证，逐条核对中英文权利要求。这里仅提供技术比对，未对可专利性、权利范围或实施自由作法律判断。
