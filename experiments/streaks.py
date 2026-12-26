"""Check consecutive p2 hits spoiled by each method, with gaps breaking runs."""
import csv
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "results"
METHODS = {"base38": "38 ms", "support": "加区间", "prior": "加历史", "both": "两者同时使用"}


def hit(row, method, tolerance):
    p = row[method]
    return (375 <= p <= 4625 and row["onset"] <= p <= row["offset"]
            and 2 * abs(p - row["expert_peak"]) <= tolerance)


def spans(keys):
    """Input keys are unique (record ID, within-record beat index) pairs."""
    runs = []
    for rid, index in sorted(keys):
        if runs and runs[-1][0] == rid and runs[-1][-1] + 1 == index:
            runs[-1][-1] = index
        else:
            runs.append([rid, index, index])
    return runs


def main():
    with (OUT / "fusion_points.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(handle)]
    assert len({(r["record"], r["context"]) for r in rows}) == len(rows) == 995
    text = ["# 哪些改错的点会连成一串？", "",
            "以 p2 命中而新方法未命中为一次误改。只有同一记录中拍索引连续递增，才把两次误改连在一起。"
            "缺少参考、没有误改或换到下一条记录都会中断计数。连续至少两拍的误改才计入连续段。"
            "单个记录可能有多段。此项分析是在观察到误改集中后增加的描述性检查。", "",
            "| 容差 | 方法 | 误改总拍数 | 连续段数 | 涉及记录数 | 连续段内拍数 | 最长连续误改（拍） |",
            "|---|---|---:|---:|---:|---:|---:|"]
    details = ["", "## 连续误改位置", "", "方括号给出从 0 开始的首、末拍索引，两端均计入。", ""]
    for ms in (20, 40):
        masks = {}
        for key, caption in METHODS.items():
            wrong = {(r["record"], r["context"]) for r in rows
                     if hit(r, "V1_original", ms) and not hit(r, key, ms)}
            masks[key] = wrong
            intervals = spans(wrong)
            multi = [s for s in intervals if s[2] > s[1]]
            n = sum(b - a + 1 for _, a, b in multi)
            assert len(wrong) == n + len(intervals) - len(multi)
            longest = max((b - a + 1 for _, a, b in intervals), default=0)
            records = len({rid for rid, _, _ in multi})
            text.append(f"| ±{ms} ms | {caption} | {len(wrong)} | {len(multi)} | {records} | {n} | {longest} |")
            where = "、".join(f"{rid} [{a}, {b}]" for rid, a, b in multi) or "无"
            details.append(f"- ±{ms} ms，{caption}组的连续段为 {where}。")
        assert masks["both"] == masks["support"] & masks["prior"]
        assert masks["support"] | masks["prior"] <= masks["base38"]
    details.extend(["", "仅使用[已评分坐标表](fusion_points.csv)。最长连续段对个别记录敏感。"
                    "减少换点总数本身也会减少误改，须同时看[新增命中与丢失](fusion.md)。"])
    (OUT / "streaks.md").write_text("\n".join(text + details) + "\n", encoding="utf-8")
    print("\n".join(text[4:10]))


if __name__ == "__main__":
    main()
