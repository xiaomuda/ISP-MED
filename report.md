# 心拍基准点定位中的跨导联选点

**ISP-MED 波形分割复现与 V1 导联 P 峰修正实验**

人工智能开源软件的开发 · 课程报告 · 2026 年 12 月 26 日

[论文精读](docs/paper_notes.md) · [查新 Agent](research_agent/README.md) · [查新报告](research_agent/report.md) · [逐拍数据](results/fusion_points.csv) · [交互选点练习](docs/review.html) · [答辩 PPT](defense/ISP-MED.pptx) · [报告源文件](report.md)

**一拍心电里，II 导联和 V1 导联给出了两个不同的 P 峰时间，应该改哪一个？** 在图中的第 183 号记录上，借助 II 导联重新选点，把 V1 峰位误差从 200 ms 降到了 8 ms。换到第 89 号记录，原点只差 2 ms，同样的操作却会把误差放大到 188 ms。两次选择的区别，在于 II 导联预测的 P 波区间能否同时容纳参照点和拟换点。

![同一规则在两条 LUDB 实测记录上的结果，左图换点纠错，右图否决换点](docs/images/waveforms.png)

图 1　蓝圆为 V1 原检测点，橙色三角为拟换点，粉色虚线为专家标注。浅绿色区域来自 U-Net 对 II 导联的预测。横轴是相对记录起点的毫秒数。[绘图脚本](scripts/waveform.py)直接读取 LUDB 原始波形。两例用来解释机制，下面的统计覆盖全部符合条件的拍。

**主要发现**　在 125 条记录的 995 个可评分心拍上，采用 38 ms 时差门槛，V1 峰位的 ±20 ms 命中率从 54.07% 升至 72.56%。再检查分割区间后，原本正确却被改错的心拍由 47 拍降至 30 拍，总命中由 722 拍增至 727 拍。后者的增幅只有 0.50 个百分点，配对区间跨过零。增加保护条件最有说服力的证据是少改错了多少拍。

## 1　论文及代码来源

选读 Aram Avetisyan 等的 [*ECG Dataset with Multi-Expert Annotations and Delineations*](https://neurips.cc/virtual/2026/loc/sydney/poster/138906)。ISP-MED 提供多专家诊断和心电波形起止点。课程实验选择与心拍基准点定位直接相关的 [delineation_code](delineation_code/README.md) 分支。

| 核验项 | 证据与判断 |
|---|---|
| 会议与分轨 | [CCF 人工智能目录](https://www.ccf.org.cn/Academic_Evaluation/AI/)将 NeurIPS 列为 A 类。[官方日程](https://neurips.cc/static/virtual/data/neurips-2026-orals-posters.json)的[第 138906 项](docs/neurips-entry.json)显示录用为海报展示，所属分轨为 Evaluations & Datasets。[分轨征稿说明](https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets)明确录用论文进入 NeurIPS 论文集。 |
| 代码时间 | [作者海报](https://neurips.cc/media/PosterPDFs/NeurIPS%202026/138906.png?t=1796334709.5545368)给出 [AvetisyanAram/ISP-MED](https://github.com/AvetisyanAram/ISP-MED)。本项目以其[初始提交 812c52e](https://github.com/AvetisyanAram/ISP-MED/commit/812c52eac07e600720519dc263bf0af6c8d5e805)为 Git 基线。该提交为 2026 年 11 月 6 日 UTC，另一作者的[同名实现](https://github.com/Skorik99/ISP-MED/commit/75933dec419cfa785d47a0d99a9dcca4e1522b5a)提交于 2026 年 5 月 7 日，均在核验日前 12 个月内。提交时间不能精确确定仓库何时转为公开。 |
| 课程认定 | [CCF 第七版说明](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml)对论文类型有要求。课程是否接受该分轨、历届和本届是否已有同学选用，仍需以授课方认定和选题登记为准。 |

## 2　原论文要解决什么问题

**问题一是专家之间存在分歧。** 只提供一份合并诊断，就难以研究同一份心电图在不同参考答案下的评价差异。作者收集 2,731 名成年患者各一条 10 秒十二导联心电图。七名医生分组独立阅片，每份记录平均获得 3.66 份意见。作者统一诊断编码，保留个人意见和多数票共识，让同一模型可以对照不同参考评价。

**问题二是诊断标签缺少逐拍时间信息。** 在其中 1,527 条记录上，一名医生逐拍标记 II 导联 P 波、QRS 波群和 T 波的起点与终点，另一名医生复核，存在问题时退回修订。作者再用 ECG-CODE、U-Net、SegNet 检验不同训练数据对六个边界定位的影响。

![论文的两项标注贡献、课程复现与选点扩展流程，绿色标注论文贡献，橙色标注课程检验](docs/images/method.png)

图 2　第一行是论文的数据构建和评价设计。第二、三行分别对应本次复现及新增实验。[可缩放流程图](docs/method.html)

作者海报报告，在 150 ms 容差下，U-Net 在 LUDB 训练后，测试 LUDB 与 ISP-MED 的六边界平均 F1 分别为 0.989、0.933。改用 ISP-MED 训练，对应结果为 0.972、0.977。由此可见，训练数据改变后，两个测试库上的变化方向不同。[原始海报与分模型数据](docs/paper_notes.md)还给出了更严格容差下的对照。

**与本课题的连接**　训练标签只使用波形的起止时刻，三元组中间标记的类别决定掩码通道，峰坐标没有进入监督。即使边界识别正确，V1 的正峰和负谷仍可能同时存在。课程扩展将网络预测的 II 导联 P 波区间用作换点条件，并用 LUDB 的 V1 专家峰位单独评分。

## 3　公式与程序对照

[OpenReview](https://openreview.net/forum?id=xkNSMx4swk) 论文 PDF 本次未能读取。海报给出了六边界评价口径。下表按可核验的作者实现写出计算关系，ECG-1 至 ECG-11 是本项目加在源码中的注释编号，G1 至 G4 是课程扩展编号。行号对应本仓库含注释的版本。表中 `abs` 表示绝对值，`1{条件}` 表示指示函数。

| 编号 | 计算关系与用途 | 文件及行号 |
|---|---|---|
| ECG-1 | 逐导联 `z=(x−μ)/σ`，总体标准差为零时输出零 | [preprocessing.py 15–23](delineation_code/utils/preprocessing.py#L15-L23) |
| ECG-2 | 采样坐标 `t′=round(t·f_out/f_in)`，从 500 Hz 到 1 kHz 即乘 2 | [unet_dataloader.py 73–82](delineation_code/utils/unet_dataloader.py#L73-L82) |
| ECG-3、4 | 三元组产生类别、起止点。`y_c(t)=1{a≤t<b}`，背景为 `1−max_c y_c(t)` | [unet_dataloader.py 84–112](delineation_code/utils/unet_dataloader.py#L84-L112) |
| 输入处理 | 启用首尾置零时，保留首个参考起点至末个参考终点间的十二导联输入 | [unet_dataloader.py 31–42](delineation_code/utils/unet_dataloader.py#L31-L42) |
| ECG-5 | 跳跃连接 `Dᵢ=ConvBlock(concat(Up(Dᵢ₊₁),Eᵢ))`，E、D 分别为编码、解码特征 | [unet_ludb.py 44–71](delineation_code/models/unet_ludb.py#L44-L71) |
| ECG-6 | 未加权二元交叉熵 `L=mean(log(1+exp(z))−y·z)`，此处 z 是网络输出的 logit | [unet_ludb.py 79–92](delineation_code/models/unet_ludb.py#L79-L92) |
| ECG-7 | 概率严格大于 0.5 记为前景，一阶差分 +1、−1 分别定位起、止 | [postprocessing.py 29–55](delineation_code/postprocessing.py#L29-L55) |
| ECG-8 | 相邻同类间隔 ≤300 ms 则合并，保留长度 ≥50 ms 的区间。预测重叠时按 QRS、P、T 顺序优先 | [postprocessing.py 106–154](delineation_code/postprocessing.py#L106-L154) |
| ECG-11 | 同记录同类边界按时间顺序寻找首个 `abs(t_ref−t_pred)<τ` 的参考，匹配后移出。时间为零的预测不匹配 | [metric_utils.py 46–58](delineation_code/metric_utils.py#L46-L58)、[120–138](delineation_code/metric_utils.py#L120-L138) |
| ECG-9 | `Se=TP/(TP+FN)`，`PPV=TP/(TP+FP)`，`F1=2TP/(2TP+FP+FN)` | [metric_utils.py 95–103](delineation_code/metric_utils.py#L95-L103) |
| ECG-10 | 匹配误差 `e=t_ref−t_pred`，样本标准差 `s=√(Σ(e−ē)²/(n−1))` | [metric_utils.py 104–109](delineation_code/metric_utils.py#L104-L109) |
| 海报评价 | 各类先汇总 TP、FP、FN，再求 `F̄₁=ΣF1ᵢ/6`。课程脚本重算三档容差 | [fusion.py 43–62](experiments/fusion.py#L43-L62)、[91–94](experiments/fusion.py#L91-L94) |
| G1、G2 | 令 `d(x)=2·abs(x−g)` ms。已有点 p 换成 q 要满足 `d(q)≤40`、`d(p)−d(q)≥10`、`d(p)≥T` | [v1_gate.py 29–46](experiments/v1_gate.py#L29-L46)、[88–99](experiments/v1_gate.py#L88-L99) |
| G3、G4 | 存在同一预测 P 区间 `[a,b)` 包含 `2g` 和 `2q`，且原始时差未持续稳定时，双条件允许替换 | [fusion.py 14–40](experiments/fusion.py#L14-L40) |

## 4　复现 U-Net 时发现的评分问题

采用 [LUDB 1.0.1](https://physionet.org/content/ludb/1.0.1/) 的 200 条公开记录。固定 60 条开发记录和 140 条评估记录。开发记录按种子 42 划为 48 条训练、6 条验证和 6 条保留。十二导联各重采样为 10,000 点，输出 P、QRS、T 和背景四个通道。原模型、损失、标准化和后处理沿用作者实现。[课程适配器](experiments/unet_eval.py#L32-L140)替换数据读取和配置入口，将批量从 16 改为 2，使用全部 140 条评估记录，跳过原预测脚本的二次抽样。

在 RTX 3050 Laptop GPU 上，以 Adam 和 0.003 初始学习率训练。验证损失停滞时将学习率乘 0.4，调度器耐心值为 3，连续 8 轮无改善则早停，上限 50 轮。[训练日志](results/unet_history.csv)记录了 39 轮，最优为第 31 轮，验证 BCE 为 0.07640。首次验证的 BCE 达 18.91，保留了[前八轮排查记录](results/unet_curve.md)。

![U-Net 实际结果页面截图，含两种输入条件下的六边界指标](docs/images/unet-results.png)

**改动评分范围能解释多少差异？** 冻结相同权重，分开改变测试输入与评分范围。受限评分只计入最早参考起点到最晚参考终点、两侧各扩 150 ms 内的预测边界。

| 测试输入 | 全段评分的六边界平均 F1 | 受限评分的六边界平均 F1 |
|---|---:|---:|
| 用标注将信号首尾置零 | 96.89% | 96.89% |
| 完整 10 秒信号 | 83.74% | 95.00% |

完整输入下，仅改变评分范围便排除了 1,866 个无法匹配参考的边界。它们可能是误报，也可能落在未标注的波形上。**95.00% 仍依赖参考范围，不能当作全自动性能。** 此外，原读取器每次读三个符号，记录 104、95 改为逐符号扫描时，识别区间分别会从 2 段增至 8 段、1 段增至 13 段。本次保留原规则，便于追查差异。[六边界明细](results/unet_eval.md) · [评分范围对照](results/scope.md) · [40、75、150 ms 对照](results/fusion.md)

本地实验覆盖 LUDB 上的 U-Net 分支。ISP-MED 跨库实验、诊断分类和其余网络的数字均引用作者海报。数据划分及训练批量有差异，本次分数不直接与作者结果排名。

## 5　查新 Agent 怎样改变研究问题

参考[李宏毅 2026 春季机器学习课程 HW2](https://speech.ee.ntu.edu.tw/~hylee/ml/2026-spring.php) 的 AI Agent as an AI Engineer 主题，开发了[规则驱动的 Agent](research_agent/agent.py#L185-L255)。程序可查询 Europe PMC、检索中英文证据卡、检查同篇反例、逐拍复算和比较方案。技术标签来自人工核对，假设分支预先定义。运行过程按检索和实验结果决定下一步，无需语言模型密钥。

1. **先找能推翻初始想法的资料。** 初始设想是用 II 导联的时间在 V1 的正峰和负谷间选点。[CN103549951B](https://patents.google.com/patent/CN103549951B/zh) 说明书 A2、B2 已有很接近的比较。该专利用时间差判断导联间对应关系，本实验的 ±20 ms 用于对照专家峰评分。撤回把峰谷比较本身当作创新的主张。
2. **从改错的心拍提出下一步问题。** 38 ms 规则误改了 47 拍，其中 24 拍集中在第 56、100、72 号记录。Agent 因此检查历史时差与分割结果能否否决一次替换。[CN110013247A](https://patents.google.com/patent/CN110013247A/zh) 已涉及 PP 间期和多导联校正，[Emrich 等](https://eurasip.org/Proceedings/Eusipco/Eusipco2024/pdfs/0001402.pdf)也使用显著度及跨导联信息。单独加入这些要素不足以支持首创主张。
3. **收窄到可验证的组合。** 对已通过时差门槛的换点建议，要求两个点同处一段预测 P 波，并在原始跨导联时差持续稳定时保留原点。只把原始时差写入历史，避免先前的修正影响后续判断。以连续误改及被放弃的纠错次数共同衡量效果。

![在本地运行查新 Agent 后截取的五个假设及决策输出](docs/images/agent.png)

2026 年 12 月 22 日保存了 6 组 Europe PMC 搜索，去重后 25 条题录。另有 21 张核对过出处的证据卡，覆盖 10 篇论文、8 项专利文献、2 项代码和 1 项数据。程序要求**同一份文献**覆盖全部指定标签才提示直接反例。现有证据卡没有完整标引上述组合，部分材料只查到摘要或索引片段。还需扩展专利同族、引证及权利要求比对，无法证明全球首创或达到授权条件。[检索与排除记录](research_agent/queries.md) · [27 步运行日志](research_agent/trace.jsonl) · [逐项技术对比](research_agent/report.md)

## 6　V1 导联 P 峰修正与消融实验

**候选与训练。** 既有 p2 前端从扩展过的心拍窗口输出 P 峰。记 V1 原点为 p，同拍 II 预测为 g。按显著度取 V1 最多三个波峰和一个波谷，选离 g 最近的极值 q。固定引导检查新点距离和改善量，单阈值再检查原点距离。原点缺失时只检查新点是否离 g 不超过 40 ms。缺少引导或有效候选时保留原输出。

LUDB60 有 51 条记录的 399 拍满足评分条件。按记录分五折，在 0 至 200 ms 间以 2 ms 步长和永不替换已有峰之间，选择训练拍命中数最高的阈值。同分取较大值，五折分别为 38、32、38、32、58 ms，全量开发集选出 38 ms。另将建议极性、显著度对数比、带符号位移、新旧点距 g 的时差输入[逻辑回归](experiments/v1_gate.py#L67-L85)，用恰有一个点命中的 173 个替换样本训练。

**两种保护条件。** 区间条件使用完整输入的 U-Net 预测，将 500 Hz 点坐标乘 2 后检查 g 和 q 是否同在一个左闭右开的 P 区间内。历史条件计算 `δ=2(p−g)` ms，若前三拍与当前拍的 δ 均距前三拍中位数不超过 10 ms，保留原点。历史按记录隔离，缺失时清空。三个历史点和 10 ms 为探索性设定。

**评价。** 先在 LUDB140 的 1,286 个窗口决策，再在 125 条记录的 995 拍上评分。命中要求预测落在专家 P 区间和样点 375 至 4625 内，且距参考峰不超过 20 ms。新增指 p2 未中而新方案命中，误改指相反情形。两列均以 p2 为参照。

| 方法 | 命中 / 995 | 命中率 | 新增 | 误改 | 最长连续误改 |
|---|---:|---:|---:|---:|---:|
| p2 左扩版 | 538 | 54.07% | 0 | 0 | — |
| 固定 II 引导 | 647 | 65.03% | 301 | 192 | — |
| 逻辑回归选择 | 716 | 71.96% | 247 | 69 | — |
| 38 ms 单阈值 | 722 | 72.56% | 231 | 47 | 10 拍 |
| 单阈值加区间 | **727** | **73.07%** | 219 | 30 | 8 拍 |
| 单阈值加历史 | 721 | 72.46% | 214 | 31 | 3 拍 |
| 单阈值加区间与历史 | 720 | 72.36% | 202 | **20** | **2 拍** |

![V1 在两种评分容差下的实际运行结果页截图](docs/images/v1-results.png)

**误改减少也有代价。** 相对单阈值，仅加区间挽回了 17 个原本正确的点，也放弃了 12 次纠错，净增 5 拍。两种保护同时启用则少误改 27 拍，同时少纠正 29 拍。第 56 号记录原本连续 10 拍被改错，加区间后该记录没有连续误改。第 100 号记录加区间后仍连续误改 8 拍，加上历史条件后缩短至 2 拍。[连续误改明细](results/streaks.md)仅统计同一记录内索引连续的拍，表中破折号表示未纳入该项比较。

**差值的不确定性。** 在 125 条记录间有放回配对重采样 20,000 次，种子为 42，保留每条记录全部评分拍。单阈值相对 p2 提高 18.49 个百分点，95% 百分位区间为 [11.26, 25.86]。逻辑回归相对单阈值为 −0.60 [−2.84, 1.63]，仅加区间相对单阈值为 +0.50 [−1.21, 2.99]。记录内相关性和反复探索都限制了结论。[记录级对照](results/record_audit.md) · [保护条件的配对区间](results/paired_fusion.md) · [另一容差及交叉验证](results/v1_gate.md)

**怎样选方案？** 用 `新增−λ×误改` 描述取舍。每次误改按一次纠错计价时，区间方案得 189 分，优先保留。按两次计价时，双条件方案以 162 分超过区间方案的 159 分。两者交点为 λ=1.70。这里的 λ 仅用于演示取舍。

**边界与下一步。** p2 使用专家 QRS 锚点和前后邻拍。本实验从冻结候选开始复算，没有重建该前端。仅有完整 P 波参考的心拍参与评分，无法估计无 P 时的误报。两组数据均已用于探索。下一轮应先冻结参数，在未参与设计的记录上加入自动 QRS、无 P 和节律变化分组。如果连续误改改善不能重复，或代价加权收益下降，就放弃相应的保护条件。

## 7　环境、数据与运行

以下命令在项目根目录的 PowerShell 执行。随项目提供的 [LUDB 子集与署名许可](data/README.md)包括原始十二导联信号和 II、V1 标注。准备脚本按 [SHA-256 清单](data/sources.csv)校验 800 个文件，拆成 60 和 140 两组。也可以向 `experiments/prepare_ludb.py` 传入自行下载的 1.0.1 版 ZIP 或数据目录。

### 7.1　离线复算与测试

使用 Python 3.12，[依赖文件](requirements-course.txt)固定 NumPy 1.26.4、SciPy 1.13.1、scikit-learn 1.5.1。安装好依赖后无需联网。默认从[本次模型输出](results/unet_segments.json)和冻结候选重算，含阈值搜索、逻辑回归拟合、逐拍比较、统计、查新与测试。

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-course.txt
.\.venv\Scripts\python.exe -B -X utf8 run_course.py
~~~

[本次运行日志](results/verification.txt)保留了加载第 31 轮权重重新推理的输出以及测试结果。800 个数据文件全部通过校验，8 项 Agent 测试与 17 项实验测试均通过。

### 7.2　从波形重新训练或加载权重

使用[独立训练环境](requirements-unet.txt)，本机实际运行 PyTorch 2.6.0+cu126、NumPy 2.1.2、SciPy 1.15.1。无 CUDA 时可使用 CPU。重训会更新训练日志、权重和派生结果，硬件差异可能改变分数，建议在副本内执行。

~~~powershell
py -3.12 -m venv .torch
.\.torch\Scripts\python.exe -m pip install -r requirements-unet.txt
.\.venv\Scripts\python.exe run_course.py --train --torch-python .\.torch\Scripts\python.exe
~~~

若已有 `.local/unet_eval/best_unet.pt` 和配套训练日志，把 `--train` 改为 `--eval-only` 即可重新推理。课程 ZIP 随附这份权重，Git 历史仅保存分割区间与日志。

### 7.3　演示一次查新和一次选点

下面三条命令只依赖 Python 标准库。第一条检验初始主张，后两条改变误改代价，再恢复默认报告。需要实时更新 Europe PMC 题录时可使用 `run --refresh`。

~~~powershell
py -3.12 -X utf8 research_agent/agent.py challenge "V1 峰谷 时差 候选"
py -3.12 -X utf8 research_agent/agent.py run --cost 2
py -3.12 -X utf8 research_agent/agent.py run
~~~

解压后可在浏览器直接打开[十拍选点练习](docs/review.html)。先选择原点或建议点，再显示专家峰位、误差与本折算法选择。示例来自 LUDB60 的折外预测，经过挑选，仅供答辩演示。两张实验表截图和查新输出由[截图脚本](scripts/capture_results.cjs)从本地运行记录生成。

### 7.4　Git 变更和复核

课程分支 `codex/isp-med` 保留作者初始提交。先给公式对应行补注释，再加入数据校验、训练、选点、查新与测试。根目录 README 与 `report.md` 内容相同，[作者原始首页](docs/upstream-readme.md)单独保留。在有 Git 历史的目录中运行下列命令，可逐次检查修改并确认对作者模型所做的注释变更。

~~~powershell
git log --oneline --reverse 812c52e..HEAD
git diff 812c52e..HEAD -- delineation_code
git diff --check 812c52e..HEAD
~~~

[答辩演示与提交说明](docs/defense.md)列出了现场复核顺序和 Git 历史恢复方法。
