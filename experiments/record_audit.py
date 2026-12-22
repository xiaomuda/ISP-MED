"""Pair methods by LUDB record. Run with D:/Anaconda3/python.exe -B -X utf8 experiments/record_audit.py."""
from collections import Counter

import numpy as np

import v1_gate as gate

N_RESAMPLES = 20000
SEED = 42
METHODS = ("p2 左扩版", "固定 II 引导", "单阈值", "逻辑回归")
DATA = gate.ROOT / "data"


def qrs_marks(path):
    """Read N labels for the two LUDB leads only. Fail on unknown annotation types."""
    words = np.fromfile(path, dtype="<u2").tolist()
    i = sample = 0
    while i < len(words):
        w = words[i]
        i += 1
        if w == 0 and i == len(words):
            return
        code = w >> 10
        if code == 59:  # WFDB SKIP, high 16 bits first
            dt = (words[i] << 16) | words[i + 1]
            sample += dt if dt < 2**31 else dt - 2**32
            i += 2
        elif code in (1, 24, 27, 39, 40):
            sample += w & 1023
            if code == 1:
                yield sample
        else:
            raise ValueError(f"Unsupported annotation {code} in {path}")
    raise ValueError(f"Missing end marker in {path}")


def check_anchors():
    """Check provenance separately. These annotation values do not enter the gate."""
    marks = {}
    for (split, unit, ctx), row in gate.rows(gate.DEFAULT / "all_target_windows.csv", {"II", "V1"}):
        marks.setdefault((split, unit, row["lead"].lower()), []).append(int(row["r"]))
    anchors = {}
    for split, total in [(gate.TRAIN, 60), (gate.CHECK, 140)]:
        files = {p.stem: p for p in (DATA / split).rglob("*.hea")}
        assert len(files) == total
        counts = Counter()
        for unit, path in files.items():
            for lead in ("ii", "v1"):
                expected = list(qrs_marks(path.with_suffix("." + lead)))
                assert sorted(marks[split, unit, lead]) == expected, (path, lead)
                counts[lead] += len(expected)
        anchors[split] = counts
    return anchors


def evaluate():
    # Predict all target windows, then restrict scoring to complete P annotations.
    proposals = gate.prepare(gate.DEFAULT)
    rows = list(gate.rows(gate.DEFAULT / "complete_beats.csv", {"V1"}))
    refs = dict(rows)
    assert len(rows) == len(refs) and all(k[1] == r["record"] for k, r in rows)
    train = sorted(k for k in refs if k[0] == gate.TRAIN)
    check_all = sorted(k for k in proposals if k[0] == gate.CHECK)
    assert {k[1] for k in train}.isdisjoint(k[1] for k in check_all)
    learn = {k: refs[k] for k in train}
    model, _, _ = gate.fit(train, proposals, learn)
    threshold = gate.fit_threshold(train, proposals, learn)
    learned = gate.choose(model, check_all, proposals)
    predictions = {k: (*proposals[k][:2], gate.threshold_choice(proposals[k], threshold),
                       learned[k]) for k in check_all}
    check = sorted(k for k in refs if k[0] == gate.CHECK)
    records = sorted({k[1] for k in check}, key=int)
    index = {rid: i for i, rid in enumerate(records)}
    hits = np.zeros((len(records), len(METHODS)), dtype=np.int64)
    sizes = np.zeros(len(records), dtype=np.int64)
    errors = Counter()
    for key in check:
        rid = key[1]
        success = [gate.hit(refs[key], pos, 20) for pos in predictions[key]]
        assert success[0] == int(refs[key]["final20"])
        sizes[index[rid]] += 1
        hits[index[rid]] += success
        if success[0] and not success[2]:
            errors[rid] += 1
    assert (len(records), sizes.sum(), threshold) == (125, 995, 38)
    assert hits.sum(axis=0).tolist() == [538, 647, 722, 716]
    assert sum(errors.values()) == 47
    return sizes, hits, errors


def bootstrap(sizes, hits):
    """Use identical whole-record resampling indices for all comparisons."""
    n = len(sizes)
    rng = np.random.default_rng(SEED)
    record_rates = hits / sizes[:, None]
    observed = np.stack([hits.sum(axis=0) / sizes.sum(), record_rates.mean(axis=0)])
    samples = np.empty((N_RESAMPLES, 2, hits.shape[1]))
    for start in range(0, N_RESAMPLES, 500):
        batch = samples[start:start + 500]
        draw = rng.integers(n, size=(len(batch), n))
        batch[:, 0] = hits[draw].sum(axis=1) / sizes[draw].sum(axis=1)[:, None]
        batch[:, 1] = record_rates[draw].mean(axis=1)
    return 100 * observed, 100 * samples


def interval(point, vals, diff=False):
    lo, hi = np.percentile(vals, [2.5, 97.5])
    fmt = "+.2f" if diff else ".2f"
    return f"{point:{fmt}} [{lo:{fmt}}, {hi:{fmt}}]"


def report():
    sizes, hits, errors = evaluate()
    obs, samples = bootstrap(sizes, hits)
    anchors = check_anchors()
    lines = [
        "# V1 导联 P 峰定位的记录级配对分析", "",
        "在 LUDB140 中，有 125 条记录的 995 拍具备完整 V1 参考。以 ±20 ms 为容差，"
        "同时要求预测落在人工 P 区间和评分域内。单阈值规则与逻辑回归只在 LUDB60 上拟合，"
        "参数和候选沿用[首轮实验](v1_gate.md)。", "",
        "每拍等权时，拍数较多的记录贡献更大。每记录等权时，先算各记录的命中率再取均值。"
        "方括号给出 95% 百分位区间。", "",
        "| 方法 | 命中数 | 每拍等权（%） | 每记录等权（%） |",
        "|---|---:|---:|---:|",
    ]
    for i, name in enumerate(METHODS):
        values = [interval(obs[j, i], samples[:, j, i]) for j in range(2)]
        lines.append(f"| {name} | {hits[:, i].sum()} | {values[0]} | {values[1]} |")
    lines += ["", "## 配对命中率差", "",
              "正数表示前者命中率更高。每一轮都在同一批抽到的记录中求差。", "",
              "| 前者减后者 | 每拍等权（百分点） | 每记录等权（百分点） |",
              "|---|---:|---:|"]
    for i, k in [(1, 0), (2, 0), (3, 0), (2, 1), (3, 1), (3, 2)]:
        values = [interval(obs[j, i] - obs[j, k], samples[:, j, i] - samples[:, j, k], True)
                  for j in range(2)]
        lines.append(f"| {METHODS[i]} − {METHODS[k]} | {values[0]} | {values[1]} |")
    total = sum(errors.values())
    top = sorted(errors.items(), key=lambda pair: (-pair[1], int(pair[0])))[:5]
    n_top = sum(count for _, count in top)
    lines += [
        "",
        "取每拍等权或每记录等权时，单阈值相对 p2 的区间均在零以上。"
        "逻辑回归与单阈值的差值区间均跨过零，当前记录不足以判断两者谁更好。"
        "后续实验可先保留计算更简单的单阈值作为对照。",
        "", "## 误改是否集中", "",
        f"原本 p2 命中、经 38 ms 规则后未命中的 {total} 拍分布在 {len(errors)} 条记录中。"
        f"误改最多的 5 条记录合计 {n_top} 拍（{n_top / total:.1%}）。"
        "同一记录中可能同时存在改对和改错，故此处按误改总数计。并列时按记录号升序。", "",
        "、".join(f"记录 {rid}（{count} 拍）" for rid, count in top) + "。", "",
        "## 输入来源与解释边界", "",
        "- 训练用人工 P 标注定义选择标签。推理仅用两个导联的 p2 预测及 V1 候选的位置、类型、显著度。"
        "候选表中另有参考衍生列，本脚本和原选择函数均未将它们作为特征。完整 P 标注决定哪些拍计分，故无法据此估计无 P 误报。",
        "- LUDB140 的预注册协议指定专家 QRS 锚点。将冻结输入与原始 .ii、.v1 文件逐条对照，"
        + "，".join(f"{ds} 的 II 和 V1 锚点分别有 {c['ii']}、{c['v1']} 个" for ds, c in anchors.items())
        + "，均与对应专家标记一致。这是给定 QRS 锚点后的离线选点分析。p2 会使用未来邻拍。",
        f"- 随机种子 {SEED}，有放回抽取 125 条记录并保留每条记录全部可评分拍，共 {N_RESAMPLES:,} 轮。"
        "训练集和模型固定，区间仅反映评估记录组成的变化。既有记录已多次用于探索，未计入调参、训练和反复比较的不确定性。",
        "", "用项目根目录下的命令 `D:/Anaconda3/python.exe -B -X utf8 experiments/record_audit.py` 复算。",
    ]
    out = gate.ROOT / "results" / "record_audit.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    report()
