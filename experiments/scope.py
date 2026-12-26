"""Score predictions under an explicit domain, leaving both model inputs unchanged."""
import json
from pathlib import Path
from statistics import mean
from fusion import boundary_metrics
from unet_snapshot import is_course_snapshot

OUT = Path(__file__).resolve().parents[1] / "results"
TOL = 150


def score(predictions, targets):
    totals, excluded = [], []
    for wave in range(3):
        for edge in (1, 2):
            n_ref = n_pred = tp = outside = 0
            for pred, truth in zip(predictions, targets):
                if not truth:
                    raise ValueError("A recording without a reference envelope needs a separate policy.")
                a = min(t[1] for t in truth) - TOL
                b = max(t[2] for t in truth) + TOL
                pool = [t[edge] for t in truth if t[0] == wave]
                n_ref += len(pool)
                for t in pred:
                    if t[0] != wave:
                        continue
                    point = t[edge]
                    if not a <= point <= b:
                        outside += 1
                        continue
                    n_pred += 1
                    pos = next((j for j, ref in enumerate(pool) if point and abs(point-ref) < TOL), None)
                    if pos is not None:
                        tp += 1
                        pool.pop(pos)
            totals.append(2*tp/(n_ref+n_pred))
            excluded.append(outside)
    return totals, excluded


if __name__ == "__main__":
    data = json.loads((OUT/"unet_segments.json").read_text(encoding="utf-8"))
    lines = ["# 首尾置零与评分范围的影响", "",
             "固定 140 条记录、相同权重和原始预测，容差取 150 ms。宽范围计入整条 10 秒的全部预测。"
             "受限范围采用后处理后最早参考起点至最晚参考终点，两侧各加 150 ms，闭区间内的预测边界参与计分。只改变评分范围，网络不重新推理。", "",
             "| 测试输入 | 评分范围 | P 起 | P 止 | QRS 起 | QRS 止 | T 起 | T 止 | 六类均值 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for policy, name in [("masked","按标注置零"), ("whole","完整输入")]:
        unrestricted = boundary_metrics(data[policy], data["targets"], TOL)
        restricted, drop = score(data[policy], data["targets"])
        # Every prediction removed here was outside the tolerance of every reference.
        assert all(0 <= a <= b <= 1 for a, b in zip(unrestricted, restricted, strict=True))
        for scope, vals in [("全段", unrestricted), ("受限", restricted)]:
            lines.append(f"| {name} | {scope} | " + " | ".join(f"{s:.2%}" for s in vals+[mean(vals)]) + " |")
        if policy == "masked":
            masked_drop = sum(drop)
            if is_course_snapshot():
                assert drop == [0]*6
    masked_note = (f"按标注置零时有 {masked_drop} 个预测边界落在该范围外。" if masked_drop
                   else "按标注置零时没有预测落在该范围外。")
    lines.extend(["",f"完整输入下，按列依次有 {'、'.join(map(str,drop))} 个预测边界落在受限范围外，共 {sum(drop)} 个。"
                  "这些边界距全部参考均超出匹配容差，所以排除它们只减少计入的 FP，不能增加 TP。"
                  + masked_note, "",
                  "这个补充分析在看过两组差异后设计，旨在区分输入处理和计分口径。参考边界之外的信号可能包含未标注的正常波形，"
                  f"也可能确有误检。{mean(restricted):.2%} 不能作为全自动检测性能，更不能把排除项一律认作正确检出。"])
    result = "\n".join(lines)+"\n"
    (OUT/"scope.md").write_text(result, encoding="utf-8")
    print(result)
