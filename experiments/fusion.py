"""Ablation: can an unmasked U-Net segment or past signed lag protect a V1 peak?"""
from collections import defaultdict, deque
import csv
import json
from statistics import median, mean
from pathlib import Path
import v1_gate as gate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
METHODS = ("p2", "38 ms", "38 ms + 区间", "38 ms + 历史", "38 ms + 区间 + 历史")


def predict(proposals, guides, p_intervals, threshold):
    """No expert P-wave coordinates. Keep a per-record buffer of raw lags."""
    prior = defaultdict(lambda: deque(maxlen=3))
    results = {}
    for k in sorted((k for k in proposals if k[0] == gate.CHECK),
                    key=lambda k: (int(k[1]), int(k[2]))):
        original, suggestion, _ = proposals[k]
        choice = gate.threshold_choice(proposals[k], threshold)
        guide = guides[k]
        # [G3] The U-Net time base is 1 kHz, frozen p2 coordinates are 500 Hz.
        supported = any(a <= min(guide, choice)*2 and max(guide, choice)*2 < b
                        for a, b in p_intervals[k[1]])
        # [G4] Only previous raw decisions update this history. A corrected point
        # must never become evidence in favor of the next replacement.
        history = prior[k[1]]
        stable = False
        if original >= 0 and guide >= 0:
            lag = (original - guide) * 2
            if len(history) == 3:
                center = median(history)
                stable = max(abs(v-center) for v in [*history, lag]) <= 10
            history.append(lag)
        else:
            history.clear()
        results[k] = (original, choice, choice if supported else original,
                      original if stable else choice, choice if supported and not stable else original)
    return results


def boundary_metrics(pred, target, tol):
    # Six separate, one-to-one matches, original metric_utils order and strict tolerance.
    f1 = []
    for kind in range(3):
        for side in (1, 2):
            nt = npred = correct = 0
            for p, y in zip(pred, target):
                refs = [i[side] for i in y if i[0] == kind]
                nt += len(refs)
                for label, a, b in p:
                    if label != kind:
                        continue
                    point = a if side == 1 else b
                    npred += 1
                    pos = next((i for i, t in enumerate(refs) if point and abs(point-t) < tol), None)
                    if pos is not None:
                        refs.pop(pos)
                        correct += 1
            f1.append(2*correct/(nt+npred))
    return f1


def main():
    batch = json.loads((OUT / "unet_segments.json").read_text(encoding="utf-8"))
    assert len(batch["records"]) == len(set(batch["records"])) == len(batch["whole"]) == 140
    intervals = {rid: [(a, b) for c, a, b in pred if c == 0]
                 for rid, pred in zip(batch["records"], batch["whole"])}
    proposals = gate.prepare(gate.DEFAULT)
    guides = {k: int(r["extended_final"]) for k, r in gate.rows(gate.DEFAULT / "all_target_windows.csv", {"II"})}
    dev = {k: r for k, r in gate.rows(gate.DEFAULT / "complete_beats.csv", {"V1"}) if k[0] == gate.TRAIN}
    threshold = gate.fit_threshold(sorted(dev), proposals, dev)
    assert threshold == 38 and {k[1] for k in dev}.isdisjoint(intervals)
    decisions = predict(proposals, guides, intervals, threshold)
    refs = {k: r for k, r in gate.rows(gate.DEFAULT / "complete_beats.csv", {"V1"}) if k[0] == gate.CHECK}
    assert len(decisions) == 1286 and len(refs) == 995 and set(refs) <= decisions.keys()
    with (OUT / "fusion_points.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["record", "context", "II_sample", "V1_original", "base38", "support", "prior", "both",
                         "expert_peak", "onset", "offset"])
        for k, choices in decisions.items():
            if k in refs:
                r = refs[k]
                writer.writerow([k[1], k[2], guides[k], *choices, r["reference_peak_lo"], r["reference_on"], r["reference_off"]])
    md = ["# 冻结 U-Net 与信号处理的联合检验", "",
          "## 复核六边界评价对容差的敏感性", "",
          "同一批 140 条记录、同一组 U-Net 权重。单位为 F1。比较均为严格小于所列容差的匹配，六类单独计算再作等权平均。", "",
          "| 测试输入 | 容差 | P 起 | P 止 | QRS 起 | QRS 止 | T 起 | T 止 | 均值 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for policy, name in [("masked", "按标注首尾置零"), ("whole", "完整 10 s")]:
        for tol in (40, 75, 150):
            rates = boundary_metrics(batch[policy], batch["targets"], tol)
            md.append(f"| {name} | {tol} ms | " + " | ".join(f"{v:.2%}" for v in rates+[mean(rates)]) + " |")
    md.extend(["", "## II 导联分割能否保护 V1 的原坐标？", "",
            "从 38 ms 规则出发，单独加入两种否决条件，并检验二者合用。先在 1,286 个窗口计算全部决策，再对有完整 P 波参考的 995 拍评分。", "",
            "- 区间条件要求 II 预测峰和 V1 拟换点落在同一段 U-Net 预测的 P 波区间内。网络读取完整 10 秒，未经人工标注首尾置零。区间为左闭右开。条件不满足时仍保留原值，原来缺失则继续缺失。",
            "- 历史条件取同一记录前三个连续有效的 V1 原峰减 II 预测峰的有符号时差。若这三拍和当前拍相对前三拍中位数的偏差均不超过 10 ms，就保留原点。原峰或引导峰缺失时清空历史。只写入原始时差，避免修改过的点强化下一拍的决策。",
            "- 3 拍和 10 ms 是探索性取值，没有在 LUDB140 上寻优。后处理只查看过去的时差，但 p2 上游会使用未来邻拍和专家 QRS，网络也看完整记录。", "",
            "| 容差 | 方法 | 命中 / 995 | 命中率 | 比 p2 新增 | 比 p2 丢失 | 相对 38 ms 净变化 |",
            "|---|---|---:|---:|---:|---:|---:|"])
    for tol in (20, 40):
        hits = [{k for k, r in refs.items() if gate.hit(r, decisions[k][i], tol)}
                for i in range(len(METHODS))]
        assert [len(a) for a in hits[:2]] == {20: [538, 722], 40: [626, 827]}[tol]
        for name, s in zip(METHODS, hits):
            md.append(f"| ±{tol} ms | {name} | {len(s)} | {len(s)/len(refs):.2%} | "
                      f"{len(s-hits[0])} | {len(hits[0]-s)} | {len(s)-len(hits[1]):+d} |")
    md.extend(["", "新增和丢失以 p2 原点逐拍配对统计。保留原点可能阻止误改，也可能放弃纠错。"
               "本表只在已标注的 V1 P 波样本上比较选点，不估计无 P 误检或设备运行时延。"
               "这些记录经过探索分析，后续需要独立验证。", "",
               "用 " + chr(96) + "python experiments/fusion.py" + chr(96) +
               " 从仓库中的分割区间与冻结候选复算。逐拍输出见 [坐标表](fusion_points.csv)，时间单位为 500 Hz 样点，-1 表示无预测。"])
    (OUT / "fusion.md").write_text("\n".join(md)+"\n", encoding="utf-8")
    print("\n".join(row for row in md if row.startswith("| ")))


if __name__ == "__main__":
    main()
