# 答辩演示与提交说明

[返回报告](../report.md) · [打开答辩 PPT](../defense/ISP-MED.pptx) · [十拍选点练习](review.html) · [查新记录](../research_agent/queries.md)

## 建议用 8 分钟讲完的顺序

| 时间 | 页码 | 讲解或操作 |
|---|---|---|
| 0:00–1:15 | 1–3 | 用“医生同意诊断就等于同意每拍峰位吗”引出诊断与逐拍标注。先说作者的跨库结果，指出论文只在 II 导联提供详细边界。 |
| 1:15–3:10 | 4–7 | 展示训练日志和六边界结果。先解释首尾置零用到了专家信息，再固定预测改变评分范围，解释 83.74% 和 95.00% 的差距。 |
| 3:10–4:00 | 8 | 切到解压后的 `docs/review.html`。第一例是记录 134，先看原始波形，请听众在 A 和 B 之间选择，然后点选并显示专家峰位。 |
| 4:00–5:40 | 9–11 | 解释为什么只让 II 提供时间、仍在 V1 上选极值。报告 38 ms 从哪来，以及为何按记录抽样。 |
| 5:40–6:40 | 12 | 结合报告图 1 对比两个具体心拍。区间保护净多命中 5 拍。双条件把误改从 47 拍降至 20 拍，同时少纠正 29 拍。 |
| 6:40–8:00 | 13 | 演示 Agent 怎样找反例和改变策略。收尾交代未解决的无 P 误报、自动 QRS、独立样本与查新覆盖问题。 |

每页演讲备注均附讲解和来源。报告的本地阅读版 `report.html` 可以直接点开公式行号显示对应源码。HTML 文件请在本地用浏览器打开，GitHub 的文件页通常展示源码。

## 现场演示查新

在项目根目录执行。命令使用本地题录快照，无需外网。

~~~powershell
py -3.12 -X utf8 research_agent/agent.py challenge "V1 峰谷 时差 候选"
py -3.12 -X utf8 research_agent/agent.py run --cost 2
py -3.12 -X utf8 research_agent/agent.py run
~~~

第一条命令返回 CN1，可与 [CN103549951B 的 A2、B2](https://patents.google.com/patent/CN103549951B/zh) 对照。后两条分别把误改的代价设为 2 和 1，最后恢复默认报告。±20 ms 时观察推荐策略如何从双条件变成仅用区间。阈值、候选数和试验方案由人提出，Agent 对已有证据和冻结坐标执行反例检索与计数，再决定扩展哪些分支。

## 常见追问

**为什么 U-Net 不能直接给出 V1 的 P 峰？** 训练使用 II 导联的起止时间，损失没有要求峰坐标吻合。V1 原始极值补充了导联自身的形态信息。

**为什么 38 ms 和 ±20 ms 不相等？** 38 ms 是原检测点与 II 参照之间的换点门槛，±20 ms 是新旧点相对 V1 专家的评分容差。边界 F1 的 150 ms 是第三种判据。

**为什么说少改错比平均提高 0.50 个百分点更有依据？** 只加区间，相对单阈值的误改占比下降 1.71 个百分点，95% 记录配对区间为 [−4.16, −0.20]。命中率变化的区间为 [−1.21, +2.99]。后者同时包含下降与上升。两者都来自已探索样本。

**有什么可能推翻“双条件值得保留”的判断？** 偏移稳定可能是持续选错。比较相同误改代价下的收益，并预先确定最长连续误改的统计方法。如果独立数据上长期保留错误峰而代价收益下降，应删去历史条件。

**新增工作和既有代码怎样区分？** 上游提供网络与评测实现，既有 p2 输出冻结的候选位置。课程新增读取适配、输入及评分范围对照、选点门槛与回归比较、两种保护及其消融、按记录抽样、查新 Agent 与交互复核。仓库中的 [公式表](../report.md)及版本历史可逐项核查。

## 材料与 Git 历史

[课程报告](../report.md)和[项目首页](../README.md)内容一致。ZIP 适合直接阅读和运行，附带第 31 轮权重。Git bundle 用于恢复版本历史，不包含权重。若已有当前项目的 Git 目录，直接查看提交即可。需要在空目录旁从随附的 bundle 恢复时，运行以下命令。

~~~powershell
git clone -b codex/isp-med .\ISP-MED-history.bundle ISP-MED-history
git -C ISP-MED-history log --oneline --reverse
git -C ISP-MED-history diff --stat 812c52e..HEAD
~~~

如需在 GitHub 提交，先核对课程选题登记、分轨口径与允许公开的材料范围。向 [AvetisyanAram/ISP-MED](https://github.com/AvetisyanAram/ISP-MED) 创建自己的 Fork，确认个人仓库地址后，在已经有 Git 历史的项目根目录运行以下命令。命令会公开推送提交，目标必须是自己的 Fork。

~~~powershell
$myFork = Read-Host '个人 Fork 的 HTTPS 地址'
git remote add course-fork $myFork
git remote -v
git push -u course-fork codex/isp-med
~~~

将个人 Fork 默认分支切换为 `codex/isp-med`，或将该分支合并到个人 Fork 的默认分支。打开个人项目首页检查正文、图片、代码行链接和 PPT。仓库没有代填姓名和学号。课程如要求实名，可在 `report.md` 标题下添加身份信息并同步 README，之后再提交。

## 可选的展示文件重建

- 用 Python 3.12 和 `Markdown==3.4.1` 执行 `python scripts/build_report.py`，从 Markdown 更新项目首页与本地阅读版，同时核验报告链接和代码范围。
- 在课程 Python 环境安装 Matplotlib 和可用中文字体后，`python scripts/waveform.py` 用第 183 和 89 号记录还原报告图 1。脚本核对这两例在本次快照中的决策，重新训练的模型可能需要重新选择例子。
- 已安装 Node.js 20、Playwright 与 Edge 或 Chromium 时，`node scripts/capture_results.cjs` 在断网浏览器环境下读取本地结果、运行默认查新、生成截图和验证交互。可设置 `V1_PYTHON`、`EDGE_PATH`、`PLAYWRIGHT_PATH` 指向相应路径。
- 本次交付的截图、PPT 和主报告记录固定实验。重训后生成的数据以 `results/` 中新输出为准。
