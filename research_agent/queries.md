# 查新检索记录

本次补查日期为 2026 年 12 月 22 日。下列记录分为程序执行的题录检索和使用网络工具直接核对网页、论文及专利的部分。报告中的技术判断以带出处的[证据卡](evidence.json)为依据。检索页排名会变化，保留可定位原文的编号和章节。

## 1. Europe PMC 题录

程序通过 [Europe PMC REST 服务](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=TITLE_ABS%3A%22ECG+delineation%22&format=json&pageSize=1) 查询，限标题与摘要，按接口默认顺序保留每组前 8 条。未指定起始年份。结果保存在 [europepmc.json](europepmc.json)，包括检索时刻、完整请求地址、接口返回总数、标题、来源编号和可用的 DOI。下表对应随作业保存的快照。

| 代号 | 检索式 | 总数 | 保存数 |
|---|---|---:|---:|
| lead | `TITLE_ABS:("P wave" OR "P-wave") AND TITLE_ABS:(multilead OR "multi-lead" OR "cross-lead") AND TITLE_ABS:(detection OR delineation OR localization)` | 8 | 8 |
| pair | `TITLE_ABS:("P wave" OR "P-wave") AND TITLE_ABS:("lead II" AND V1) AND TITLE_ABS:(algorithm OR delineation OR detection)` | 2 | 2 |
| history | `TITLE_ABS:("P wave detection" OR "P-wave detection") AND TITLE_ABS:(adaptive OR template OR interval OR tracking)` | 18 | 8 |
| mask | `TITLE_ABS:("ECG delineation" OR "electrocardiogram delineation") AND TITLE_ABS:(segmentation OR "U-Net" OR "encoder-decoder")` | 11 | 8 |
| veto | `TITLE_ABS:("P wave" OR "P-wave") AND TITLE_ABS:("ECG delineation" OR "ECG segmentation") AND TITLE_ABS:(rejection OR "confidence" OR "interlead" OR "inter-lead" OR "time lag")` | 0 | 0 |
| combined | `TITLE_ABS:("P wave" OR "P-wave") AND TITLE_ABS:(multilead OR "cross-lead" OR "interlead" OR "multi-lead") AND TITLE_ABS:(segmentation OR mask) AND TITLE_ABS:("time lag" OR "time difference" OR "history" OR "hysteresis" OR "fallback")` | 0 | 0 |

- **已复核的题录示例**。在 lead 组查到 PMID [19692287](https://pubmed.ncbi.nlm.nih.gov/19692287/) 的多导联小波算法和 [29792645](https://pubmed.ncbi.nlm.nih.gov/29792645/) 的多导联 P 波起止点定位。history 组的 [33747666](https://pmc.ncbi.nlm.nih.gov/articles/PMC7970665/) 涉及历史 PR。mask 组的 [38870233](https://pubmed.ncbi.nlm.nih.gov/38870233/) 和 [42456448](https://pubmed.ncbi.nlm.nih.gov/42456448/) 用于筛查分割和周期先验工作。
- **去重示例**。PMID [39066042](https://www.mdpi.com/1424-8220/24/14/4645) 在 history 和 mask 同时返回，按 DOI 保留一个索引条目。未给出 DOI 的题录按数据库来源与编号去重。预印本和正式版本可能有不同 DOI，去重后的 25 条记录不等于 25 项独立研究。
- **排除示例**。pair 返回的 [42929310](https://pubmed.ncbi.nlm.nih.gov/42929310/) 研究犬的心房增大筛查，[31440830](https://pubmed.ncbi.nlm.nih.gov/31440830/) 研究合成 V7 形态与起源判断。二者标题没有展示当前的 V1 原峰替换决策，未提升为技术反例。
- **查询过窄的反例**。combined 和 veto 返回零条，拆分后的 lead、history 和 mask 均有命中。中文专利的具体实施例已经给出了很接近的导联关联方法。单独使用题名和摘要检索，容易把检索失败误读为创新。

## 2. 论文和代码补查

保留下列实际输入过的代表性检索式。网络工具检索与按链接回查发生在构建证据库时，离线运行不会重复访问这些站点。

| 目标 | 检索词或直接核对的来源 | 筛选结果 |
|---|---|---|
| 课题来源 | `site:speech.ee.ntu.edu.tw machine learning 2026 spring HW2 AI agent as an AI engineer slides` | [台大课程作业表 HW2](https://speech.ee.ntu.edu.tw/~hylee/ml/2026-spring.php) |
| 迭代搜索思路 | `AIDE AI-driven exploration code agents machine learning engineering nodes draft improve debug search agent site:arxiv.org` | [AIDE](https://arxiv.org/abs/2502.13138) |
| P 波显著度 | `"P-wave detection" "multiple leads" candidate lead timing agreement multi-lead detection fusion search window location algorithm leads reference lead` | L1 原文 II-C、II-D 和 CN2 |
| 公开实现 | `site:github.com ECG P wave prominence correction peak lead correction delineator Emrich` | C1 实现，对应 L1 |
| 目标项目 | [Skorik99/ISP-MED 固定版本](https://github.com/Skorik99/ISP-MED/blob/75933dec419cfa785d47a0d99a9dcca4e1522b5a/delineation_code/utils/unet_dataloader.py#L35-L94) | C2，核对导联和标签 |
| 时序和历史参照 | [Portet 原文](https://lig-membres.imag.fr/portet/publications/portet_physiological_measurement_P_wave.pdf#page=7) 与 `site:pmc.ncbi.nlm.nih.gov "P wave" "average" candidate "PR" peak 10 Hossain 2019` | L2、L3 |
| 多导联投票 | `"P wave detection" lead fusion consensus timing ECG peak candidate signal quality monitoring multi lead wave delineation "leads" ECG computer` | L4，Sync_Beats.m |
| 分割与置信度 | `"P-wave" detection "ECG" "confidence" P wave candidate quality lead delineation rejection template prior accepted ECG uncertainty abstention` | L5，图 2、8、9 |
| 区间与候选组合 | `ECG P-wave segmentation peak delineation neural network "mask" "candidate" multi-lead ECG peak selection time lag lead II V1 detection threshold correction validation` | 候选结果含心率分析和分类，未据此认定其实现 V1 换点 |
| 中文波峰定位 | `心电图 P波峰值定位 多导联 时差 候选 校正 保留原位置 分割 误改 相邻心拍 一致性` | L6、CN5、CN6 |
| 追查稳定偏移 | `P wave ECG interlead time difference stability previous beats` | 返回项目包括[监护设备说明书](https://www.mindray.com/content/dam/xpace/en_gb/resources/downloads/education/education-epm/ePM-Compact-Operators-Manual.pdf#page=314)，检索片段中的噪声稳定性与连续心拍时差稳定性含义不同。 |
| 追查区间否决 | `P wave ECG segmentation interval candidate rejection` | 再次找到 [Portet 的候选区间](https://lig-membres.imag.fr/portet/publications/portet_physiological_measurement_P_wave.pdf#page=7)。滤波信号的候选段需要与 U-Net 输出的预测区间区分。 |
| 追查原点回退 | `P wave ECG preserve original peak correction threshold` | [小波检测与定位](https://www.degruyterbrill.com/document/doi/10.1515/bmt-2014-0161/html)在原始信号中搜索临近极值，片段不足以判断是否保留旧预测。 |

最后三项使用 `challenge` 针对未标引要素生成的检索词做网页复查。筛选结果记录在这里，未据此新增组合匹配标签。

## 3. 专利补查与引证追踪

| 检索式或扩展步骤 | 核对结果 |
|---|---|
| `site:patents.google.com P 波 检测 V1 导联 II 导联 P波 位置 峰值 相差 阈值 其他 导联` | CN1 的 A2、B2 是最直接反例。同一申请的 A、B 文本只留 B 文本。CN2 叠加虚拟导联。 |
| 追踪 CN1 页面列出的引证 | CN4 的 S13 至 S15 从 P 峰计算左右拐点和边界，登记为相邻任务。 |
| `site:patents.google.com 心电 P波 保留 原波峰 导联 时差 替换 可信度 连续 心拍误检 保护 回退 迟滞 一致` | CN3 的模板、幅值与时限过滤。 |
| `site:patents.google.com "P波" "导联" 峰值 位置 保留原位置 可信度 心拍 时差 选择 语义分割 峰值修正` | 发现 WO1 的双导联 60 ms 内位置融合。 |
| `site:patents.google.com P-wave localization preservation lead timing candidate replacement differences previous beats detection confidence hysteresis rejection ECG` | US1 采用峰值剔除。 |
| `site:patents.google.com ECG delineation P-wave confidence "rejection" peak candidate timing alternate lead "segmentation" peak delineation lead consistency beat history lead refractory preserving original` | 返回项包含 QRS 检测，未将其算作 P 波替换依据。 |

证据强度有差异。CN1、CN2、CN4、CN5、WO1 查到说明书或原始 PDF 段落。CN3、CN6 和 US1 使用索引返回的原文段落，不能视为已审查全部权利要求。英文论文 L7 至 L10 主要依据 PubMed 摘要。技术比对没有覆盖所有专利同族、未公开申请、非中英文资料、全部全文及软件历史提交。
