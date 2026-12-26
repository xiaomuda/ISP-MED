"""Paired comparison of changes in V1 hit rate and damage, resampling whole records."""
import csv
from collections import defaultdict
import numpy as np
from record_audit import bootstrap, interval, N_RESAMPLES, SEED
from unet_snapshot import is_course_snapshot
from v1_gate import ROOT

RESULTS = ROOT / "results"
NAMES = ("base38", "support", "prior", "both")
LABELS = ("单阈值", "区间", "历史", "区间和历史")


def paired(rows, tol):
    groups = defaultdict(list)
    for row in rows:
        original, proposal = row["V1_original"], row["base38"]
        assert all(row[key] in (original, proposal) for key in ("support", "prior"))
        assert row["both"] == (proposal if row["support"] == row["prior"] == proposal else original)
        lo = max(row["onset"], 375, row["expert_peak"]-tol//2)
        hi = min(row["offset"], 4625, row["expert_peak"]+tol//2)
        base = lo <= row["V1_original"] <= hi
        hit = [int(lo <= row[n] <= hi) for n in NAMES]
        lost = [int(base and not good) for good in hit]
        groups[row["record"]].append(hit+lost)
    sizes = np.array([len(groups[r]) for r in sorted(groups)])
    sums = np.vstack([np.sum(groups[r], axis=0) for r in sorted(groups)])
    assert len(sizes) == 125 and sizes.sum() == 995
    # Only support and both depend on the trained U-Net.
    totals = sums.sum(axis=0)
    assert totals[[0,2,4,6]].tolist() == {20: [722,721,47,31], 40: [827,824,43,28]}[tol]
    if tol == 20 and is_course_snapshot():
        assert totals.tolist() == [722,727,721,720,47,30,31,20]
    point, draws = bootstrap(sizes, sums)
    lines = []
    for i,j in ((1,0), (2,0), (3,0), (3,1)):
        def difference(a, b):
            return interval(point[0,a]-point[0,b], draws[:,0,a]-draws[:,0,b], True)
        lines.append(f"| ±{tol} ms | {LABELS[i]} − {LABELS[j]} | {difference(i, j)} | "
                     f"{difference(i+4, j+4)} |")
    return lines


if __name__ == "__main__":
    with (RESULTS / "fusion_points.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [{k: int(v) for k,v in r.items()} for r in csv.DictReader(f)]
    assert len({(r["record"], r["context"]) for r in rows}) == len(rows)
    md = ["# 两种保护条件的配对不确定性", "",
          "所有方法使用同一组 V1 目标拍。区间和历史均在原 38 ms 规则之上添加。表中为前者减后者，单位为百分点，方括号内为 95% 百分位区间。", "",
          "误改占比的分母与命中率相同，均为全部 995 个可评分心拍。误改特指 p2 原本命中而新方法未命中。误改变化为负表示保护了更多原有命中。", "",
          "| 容差 | 配对差 | 命中率变化 | 误改占比变化 |", "|---|---|---:|---:|",
          *paired(rows,20), *paired(rows,40), "",
          f"按记录有放回抽取 125 条记录并保留全部拍，先汇总计数再计算比例。每次抽取对所有方法共用，种子 {SEED}，共 {N_RESAMPLES:,} 次。"
          "冻结所有模型和阈值。既有数据反复用于探索，未计入方案选择和重新训练带来的不确定性。"]
    (RESULTS/"paired_fusion.md").write_text("\n".join(md)+"\n", encoding="utf-8")
    print("\n".join(md[6:16]))
