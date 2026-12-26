# V1 心拍基准点定位查新 Agent

**从一个可以证伪的想法开始。** 如果用 II 导联预测的 P 峰时间在 V1 的峰和谷之间选点，最接近的先例是什么？当一次替换会破坏原本正确的峰时，有哪些条件可以让系统放弃替换？

直接查看[查新报告](report.md)、[检索过程与筛选理由](queries.md)、[逐步决策记录](trace.jsonl)。最值得先读的是 [CN103549951B 说明书 A2、B2](https://patents.google.com/patent/CN103549951B/zh)，它使我们撤回了把 II 与 V1 的峰谷时间比较本身当作创新的主张。

## 复现本次运行

使用 Python 3.10 或更新版本，在仓库根目录运行。只依赖标准库，默认离线，不需要模型、密钥、GPU 或原始心电数据。

```bash
python -B -X utf8 research_agent/agent.py run
python -B -X utf8 research_agent/test_agent.py
```

`run` 读取[证据卡](evidence.json)、[公开题录快照](europepmc.json)和[冻结预测坐标](../results/fusion_points.csv)，覆盖同目录的 `report.md` 和 `trace.jsonl`。日志第一行记录了三个输入文件的 SHA-256，后续每行是一项操作。本次快照有 21 张证据卡、去重后 25 条题录，默认运行共 27 步。测试包含同篇证据核对、分支条件、评分边界、代价变化、DOI 去重和网络异常保护。若需从冻结候选和分割结果重建坐标表，可先执行 `python experiments/fusion.py`，详见[实验说明](../results/fusion.md)。

## 交互式查新

```bash
python -B -X utf8 research_agent/agent.py search "II导联 V1 峰谷 时差" --kind 专利
python -B -X utf8 research_agent/agent.py challenge "V1 峰谷 时差 候选"
python -B -X utf8 research_agent/agent.py challenge "II导联 V1 同一区间否决 原点回退 持续偏移"
```

- `search` 用中英文关键词检索。可把 `--kind` 设为论文、专利、代码或数据。省略时同时给出证据卡和待复核的题录。两类结果分栏显示。
- `challenge` 把说法拆为可查询要素，返回匹配编号、最接近的三张证据卡、尚无标引的要素和下一轮检索式。上面两条示例依次展示已存在的反例 CN1 和需要扩展阅读的组合条件。系统只识别 [TERMS 词表](agent.py)，遇到歧义要检查输出的 `features`。否定、数值范围和执行顺序需要对照原文。
- 检索评分将每个必要要素的命中加 4 分，每个共享标签加 2 分，题名和技术摘要内每个命中的检索词再加 1 分。必要要素也计入共享标签。排序只用于优先阅读。指出反例时另做集合检查，要求同一张卡覆盖全部指定要素，避免把几篇文章拼成一个先例。
- [补查日志](queries.md)记录了独立的网络检索、专利引证追踪与纳入理由。读过来源后，可以在 `evidence.json` 增加唯一编号、类别、标题、链接、原文定位、已公开的做法、差异与标签，再运行 `challenge` 和测试。某一标签未收录只能说明证据有缺口。

## Agent 怎样选择下一步

设计参考[李宏毅 2026 春季机器学习课程 HW2](https://speech.ee.ntu.edu.tw/~hylee/ml/2026-spring.php) 的 AI Agent as an AI Engineer 主题和 [AIDE](https://arxiv.org/abs/2502.13138) 的候选方案搜索思路。这里用有界规则控制器调用检索、反例比对、逐拍计分和方案比较工具。候选操作和词表由开发者给出，程序根据实际返回值决定是否继续扩展。没有调用大语言模型生成结论。

```mermaid
flowchart TD
    A[提出多导联定位假设] --> B[缩小到 II 与 V1 的峰谷比较]
    B --> X[检索专利与论文并核对单篇反例]
    X --> F[重算 38 ms 规则的新增和丢失]
    F --> G{有命中被改错吗}
    G -->|没有| T[比较候选得分]
    G -->|有| C[查历史时差与邻拍]
    G -->|有| D[查分割区间支持]
    C --> E[核对双保护和原点回退的组合]
    D --> E
    E --> R{组合检索有结果吗}
    R -->|没有| W[拆分术语并合并题录]
    R -->|有| T
    W --> T
    T --> O[生成差异表与后续证伪实验]
```

在 995 个有完整 V1 参考的心拍上，若基础规则把原本命中的拍改错，Agent 就检查历史、分割与二者组合。若前三条记录占丢失数至少一半，程序标记历史时差为优先检查项。比较的是工程实验预先生成的各组预测，Agent 独立按拍重算结果，专家 P 坐标只用于评价。

## 演示代价如何改变结论

```bash
python -B -X utf8 research_agent/agent.py run --cost 2
python -B -X utf8 research_agent/agent.py run
```

决策分数为新增命中数减去 λ 倍的丢失数，均相对 p2 原点计算。得分相同优先丢失少的方案，仍相同则按 `METHODS` 声明顺序取首项。±20 ms 下，只有区间保护时新增 219 拍、丢失 30 拍。加历史保护后新增 202 拍、丢失 20 拍。λ 从 1 调到 2 会改变优先方案，最后一条命令恢复默认报告。λ 是演示不同取舍的假设参数，不能据此指定临床代价。

## 联网重查与局限

```bash
python -B -X utf8 research_agent/agent.py search "P wave ECG interlead time difference stability previous beats" --live
python -B -X utf8 research_agent/agent.py run --refresh
```

`--live` 只将输入的公开检索词发送到 Europe PMC。不要在检索词中填写个人信息或心电样本。`--refresh` 运行 [6 组检索式](europepmc.py)，全部成功后替换题录快照并重算报告。刷新后排序、命中数和时间可能变化。题录不会自动获得技术证据标签，中文专利与代码证据需要按[检索记录](queries.md)补充核对。离线重放可使用随仓库保存的版本。

既有工作已覆盖多项单独技术。当前组合仍需逐项核对权利要求、专利同族和全文，并在独立记录上验证收益。检索结果不能证明全球首创，也不能保证专利授权。
