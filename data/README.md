# 公开数据、派生数据和复算范围

本目录仅包含公开 LUDB 记录及由它们计算的结果。所有波形均来自 PhysioNet，候选生成器只提供公开记录上的派生输出。

## 数据来源

Kalyakulina, A., Yusipov, I., Moskalenko, V., Nikolskiy, A., Kosonogov, K., Zolotykh, N., & Ivanchenko, M. (2021). [Lobachevsky University Electrocardiography Database, v1.0.1](https://doi.org/10.13026/eegm-h675). PhysioNet. RRID:SCR_007345. 本报告使用其中的 200 条 12 导联波形及 II、V1 两导联标注。数据按 [Open Data Commons Attribution 1.0](LICENSE-LUDB.txt) 提供。派生表采用相同的数据署名要求。本目录的数据许可不改变上游程序的许可。

数据库论文为 Kalyakulina et al., [LUDB: A New Open-Access Validation Tool for Electrocardiogram Delineation Algorithms](https://doi.org/10.1109/ACCESS.2020.3044638), IEEE Access, 2020。更多引用及下载入口见 [PhysioNet 记录页](https://physionet.org/content/ludb/1.0.1/)。

## 从干净目录开始

在项目根目录运行 `python experiments/prepare_ludb.py`。脚本从 [信号压缩包](ludb-signals.zip) 解出每条记录的 .dat、.hea、.ii、.v1 文件，逐一核对 [清单](sources.csv) 中的 SHA-256，再依据既定的记录号拆分。原始波形以 500 Hz 采样，每条 10 秒。若使用自行下载的 1.0.1 版，也可以把原始 ZIP 或 data 文件夹的路径作为第一个参数传入。已有同名文件若内容不同，程序停止并保留原文件。

| 文件 | 单位与用途 |
| --- | --- |
| LUDB60/专家位置参考.csv | 从专家标注整理出的 II 导联 P 峰、QRS 起点和 T 峰，仅用于核验本地解码器 |
| frozen/all_target_windows.csv | 200 条记录中 II 和 V1 的 QRS 锚点 r 及 p2 左扩版原始输出 extended_final |
| frozen/candidates.csv.gz | V1 的局部峰谷坐标、极性和左扩片段中的显著度，单位 mV |
| frozen/complete_beats.csv | 有唯一完整 V1 P 波起点、峰与终点的记录和基线校验位。未标注不等于生理上不存在 |
| ../results/unet_segments.json | 140 条记录的 II 导联参考区间、按标注范围置零与完整输入的预测区间。类别 0、1、2 分别是 P、QRS、T，时间为 1 kHz 下左闭右开样点 |

冻结表的联合键为 dataset、unit、lead、context，其中 unit 是记录号，context 是从 0 起的拍索引。表中位置均从 0 起算，1 个样点是 2 ms，-1 表示未输出。不得将参考、校验位或记录号输入分类器。比较前用 `record_audit.py` 的锚点检查逐条对照原始 .ii 和 .v1 文件中的专家 QRS 标记。

## 研究组的 p2 前端

冻结输入来自既有的 P 波候选覆盖实验。其前端以相邻 R 点的中点切段，必要时左扩最多 100 ms，保留 Q 点前最多 300 ms 及早于有效 QRS 起点的候选。用局部峰显著度与同导联前后可靠邻拍的 P–R 时差排序，选出 p2 原点。波谷在反相信号上计算显著度。可参考 [Emrich 等的峰显著度方法](https://eurasip.org/Proceedings/Eusipco/Eusipco2024/pdfs/0001402.pdf)。这里的 p2 是研究组已有实现，不能把改动归于原作者。

本仓库复算范围包括从 LUDB 波形训练及评测 U-Net，以及从冻结 p2 候选重新训练选择器、联合检验、按记录重采样。它没有重建 p2 的专有前端。LUDB60 与 LUDB140 已用于研究探索，不将后者称作全新独立盲测。
