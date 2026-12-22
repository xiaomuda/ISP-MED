"""从项目根目录运行 python experiments/v1_gate.py [候选表目录]，生成 results/v1_gate.md。"""
import csv
import gzip
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "data" / "frozen"
TRAIN, CHECK = "LUDB60", "LUDB140"
FEATURES = ["建议为波谷", "建议与原峰的显著度对数比", "建议相对原峰的有符号时移",
            "建议距 II 的绝对时差", "原峰距 II 的绝对时差"]


def rows(path, leads):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            if r["dataset"] in (TRAIN, CHECK) and r["lead"] in leads:
                yield (r["dataset"], r["unit"], r["context"]), r


def propose(p, guide, candidates):
    """返回 V1 原点、II 引导建议、门控特征。LUDB 每个采样点为 2 ms。"""
    ordered = sorted(candidates)  # 同极性按显著度降序，再按时间升序
    peaks = [c for c in ordered if c[0] == "peak"][:3]
    valleys = [c for c in ordered if c[0] == "trough"][:1]
    if guide < 0 or not (peaks or valleys):
        return p, p, None
    kind, neg, q = min(peaks + valleys, key=lambda c: abs(c[2] - guide))
    # [G1] 500 Hz 下时差乘 2 换算为 ms。候选是 V1 的局部极值，II 只提供时间。
    d_new = 2 * abs(q - guide)
    d_old = 2 * abs(p - guide)
    if d_new > 40 or (p >= 0 and d_old - d_new < 10):
        return p, p, None
    if p < 0:  # 无原峰可比较，保留固定规则的补检
        return p, q, None
    original = next(-v for _, v, pos in peaks if pos == p)
    ratio = math.log((-neg + 0.001) / (original + 0.001))
    return p, q, [int(kind == "trough"), ratio, 2 * (q - p), d_new, d_old]


def prepare(folder):
    # 先为所有窗口算建议，再读取参考。II 的时间只取 p2 输出。
    windows = defaultdict(dict)
    for key, r in rows(folder / "all_target_windows.csv", {"V1", "II"}):
        windows[key][r["lead"]] = int(r["extended_final"])
    pool = defaultdict(list)
    for key, r in rows(folder / "candidates.csv.gz", {"V1"}):
        if r["extended_prominence_mv"]:
            pool[key].append((r["kind"], -float(r["extended_prominence_mv"]), int(r["sample"])))
    return {k: propose(w["V1"], w.get("II", -1), pool[k]) for k, w in windows.items()}


def hit(ref, pos, ms):
    lo = max(375, int(ref["reference_on"]), int(ref["reference_peak_lo"]) - ms // 2)
    hi = min(4625, int(ref["reference_off"]), int(ref["reference_peak_hi"]) + ms // 2)
    return lo <= pos <= hi


def fit(keys, proposals, refs):
    # 只有一方命中时才有明确的优劣标签。两边同对或同错仍进入最终统计。
    x, y = [], []
    for k in keys:
        p, q, features = proposals[k]
        if features is not None and hit(refs[k], p, 20) != hit(refs[k], q, 20):
            x.append(features)
            y.append(int(hit(refs[k], q, 20)))
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500))
    model.fit(x, y)
    return model, len(y), sum(y)


def choose(model, keys, proposals):
    result = {}
    for k in keys:
        p, q, x = proposals[k]
        result[k] = q if x is None or model.decision_function([x])[0] > 0 else p
    return result


def threshold_choice(proposal, threshold):
    # [G2] II 与 V1 的原预测时差不足阈值时保留原点，无原点时允许补检。
    p, q, features = proposal
    return q if features is None or features[-1] >= threshold else p


def fit_threshold(keys, proposals, refs):
    # 第二排序键让同分时优先选较大的阈值。无穷大表示从不替换已有原峰。
    def score(t):
        return sum(hit(refs[k], threshold_choice(proposals[k], t), 20) for k in keys), t

    return max([*range(0, 201, 2), math.inf], key=score)


def describe(t):
    return "永不替换已有峰" if math.isinf(t) else f"{t} ms"


def main(folder):
    proposals = prepare(folder)
    refs = dict(rows(folder / "complete_beats.csv", {"V1"}))
    train = sorted(k for k in refs if k[0] == TRAIN)
    check = sorted(k for k in refs if k[0] == CHECK)
    assert {k[1] for k in train}.isdisjoint(k[1] for k in check)
    assert (len(train), len(check)) == (399, 995)
    for keys, expected in [(train, [214, 238]), (check, [538, 647])]:
        assert [sum(hit(refs[k], proposals[k][i], 20) for k in keys) for i in (0, 1)] == expected

    gated, simple, fold_ts = {}, {}, []
    for a, b in GroupKFold(5).split(train, groups=[k[1] for k in train]):
        learning, held_out = [train[i] for i in a], [train[i] for i in b]
        model, _, _ = fit(learning, proposals, refs)
        gated.update(choose(model, held_out, proposals))
        t = fit_threshold(learning, proposals, refs)
        fold_ts.append(describe(t))
        simple.update({k: threshold_choice(proposals[k], t) for k in held_out})
    model, n, yes = fit(train, proposals, refs)
    threshold = fit_threshold(train, proposals, refs)
    simple.update({k: threshold_choice(proposals[k], threshold) for k in check})
    gated.update(choose(model, check, proposals))
    assert set(gated) == set(simple) == set(refs)

    lines = [
        "# 何时让 II 导联帮助 V1 选择 P 峰？", "",
        "使用冻结的 p2 左扩版离线输出。上游使用专家 QRS 锚点和前后邻拍。II 导联仅提供算法预测时间，V1 从本导联显著度前三的波峰和最显著波谷中找最近点。"
        "固定规则要求新点距 II 不超过 40 ms，且比原点至少近 10 ms。原点缺失时只检查 40 ms 条件。", "",
        "逻辑回归只做一个决定，是否采纳固定规则提议的替换。没有原点时沿用补检结果。"
        "训练时只用 ±20 ms 下恰有一个点命中的替换样本。门控得分大于零时接受，两个容差共用同一份预测。", "",
        "LUDB60 按记录做五折交叉验证，表中每一拍均由未见该记录的模型预测。"
        f"再用 LUDB60 全部 {n} 个有明确优劣的替换样本拟合一次，其中 {yes} 个应接受。"
        "权重和标准化参数固定后用于 LUDB140。两组记录号无交集。", "",
        "单阈值对照也从固定规则出发。仅当 V1 原峰距 II 预测的绝对时差 ≥ T 时才接受替换，缺失原峰时保留补检。"
        "每折只用该折训练记录，在 0 至 200 ms（步长 2 ms）及永不替换已有峰之间选择 ±20 ms 命中数最高者，同分取更大阈值。"
        f"五折依次选出 {'、'.join(fold_ts)}。用全部 LUDB60 选出的 **T 为 {describe(threshold)}**，用于 LUDB140。", "",
        "下表的记录比较均以 p2 为基准，按每条记录的命中总数判断改善或退步。", "",
        "| 数据 | 容差 | 方法 | 命中 / 总数 | 命中率 | 比 p2 新增 | 比 p2 丢失 | 改善 / 退步 / 持平记录数 |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for keys in (train, check):
        for tol in (20, 40):
            for method, label in enumerate(("p2 左扩版", "固定 II 引导", "单阈值", "逻辑回归门控")):
                wins = losses = hits = 0
                changes = Counter()
                for k in keys:
                    p, q, _ = proposals[k]
                    base = hit(refs[k], p, tol)
                    assert base == int(refs[k][f"final{tol}"])
                    good = hit(refs[k], (p, q, simple[k], gated[k])[method], tol)
                    hits += good
                    wins += good and not base
                    losses += base and not good
                    changes[k[1]] += good - base
                signs = Counter((v > 0) - (v < 0) for v in changes.values())
                lines.append(f"| {keys[0][0]} | ±{tol} ms | {label} | {hits} / {len(keys)} | "
                             f"{hits / len(keys):.2%} | {wins} | {losses} | {signs[1]} / {signs[-1]} / {signs[0]} |")

    lines.extend(["", "## 逻辑回归与单阈值的直接比较", ""])
    for keys in (train, check):
        for tol in (20, 40):
            delta = Counter()
            for k in keys:
                delta[k[1]] += hit(refs[k], gated[k], tol) - hit(refs[k], simple[k], tol)
            better = sum(v > 0 for v in delta.values())
            worse = sum(v < 0 for v in delta.values())
            lines.append(f"- {keys[0][0]} ±{tol} ms，逻辑回归相对单阈值净变化 {sum(delta.values()):+d} 拍，"
                         f"{better} 条记录改善、{worse} 条退步、{len(delta) - better - worse} 条持平。")
    lr = model[-1]
    lines.extend(["", "## LUDB60 全量拟合的标准化权重", "",
                  f"截距 {lr.intercept_[0]:.3f}。其余条件相同时，正权重倾向接受建议。", ""])
    lines.extend(f"- {feature}　{weight:+.3f}" for feature, weight in zip(FEATURES, lr.coef_[0]))
    lines.extend(["", "只统计有完整 P 波三点参考的 V1 心拍。命中还要求坐标位于人工 P 区间和采样点 375 至 4625 内。"
                  "同一记录可含多拍。两个数据集已用于前期分析，需另找独立记录验证。"
                  "本实验无法评估无 P 时的误报，既有 p2 使用前后邻拍，也不能据此声称实时。", "",
                  "复算命令为 `python experiments/v1_gate.py`，需要 scikit-learn。可把冻结候选表目录作为第一个参数。"])
    output = ROOT / "results" / "v1_gate.md"
    output.parent.mkdir(exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT)
