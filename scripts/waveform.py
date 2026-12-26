"""Plot two public LUDB examples directly from the measured 500 Hz signals."""
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from review_cases import raw_uv


def setup():
    names = {font.name for font in font_manager.fontManager.ttflist}
    family = next((n for n in ["Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
                               "PingFang SC", "SimHei", "DengXian"] if n in names), None)
    if not family:
        raise RuntimeError("A Chinese font such as Noto Sans CJK SC is required.")
    plt.rcParams.update({"font.family": family, "font.size": 13, "axes.unicode_minus": False,
                         "savefig.facecolor": "white", "path.simplify": False})


def load():
    with (ROOT / "results" / "fusion_points.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = {(int(r["record"]), int(r["context"])): {k: int(v) for k, v in r.items()}
                for r in csv.DictReader(f)}
    batch = json.loads((ROOT / "results" / "unet_segments.json").read_text(encoding="utf-8"))
    intervals = {int(i): [(a, b) for kind, a, b in segments if kind == 0]
                 for i, segments in zip(batch["records"], batch["whole"], strict=True)}
    return rows, intervals


def hit(row, key):
    t = row[key]
    return (375 <= t <= 4625 and row["onset"] <= t <= row["offset"]
            and abs(t - row["expert_peak"]) * 2 <= 20)


INK = "#142e42"
MUTED = "#476175"
GREEN = "#00756b"
CANDIDATE = "#b74e06"
BLUE = "#2464ab"
PINK = "#a3256c"
REGION = "#ceeee6"


def draw(fig, column, row, segments, left_ms):
    # Raw LUDB points are 2 ms apart. U-Net interval endpoints already use ms.
    rid, ctx = row["record"], row["context"]
    leads = raw_uv(ROOT / "data" / "LUDB140" / "data" / f"{rid}.hea")
    guide, p, q, final, expert = [2 * row[k] for k in
                                ("II_sample", "V1_original", "base38", "support", "expert_peak")]
    end_ms = left_ms + 360
    times = np.arange(left_ms, end_ms + 1, 2)
    visible = [(a, b) for a, b in segments if left_ms < b and a < end_ms]
    assert len(visible) == 1
    a, b = visible[0]
    accepts = a <= min(guide, q) and max(guide, q) < b
    assert accepts == (column == 0) and abs(p-guide) >= 38 and abs(q-guide) <= 40
    assert hit(row, "V1_original") != hit(row, "base38") and hit(row, "support")
    assert (q if accepts else p) == final
    assert left_ms <= min(guide, p, q, expert, a) < max(guide, p, q, expert, b) <= end_ms
    x0 = 0.076 + 0.492 * column
    width = 0.404
    title = "A   采用拟换点，纠正原定位" if accepts else "B   拒绝替换，保留正确原点"
    fig.text(x0, 0.940, title, fontsize=19, color=INK, weight="bold", va="center")
    fig.text(x0, 0.880, f"记录 {rid}  ·  窗口 {ctx}      预测 P 区间 [{a}, {b}) ms",
             fontsize=12.6, color=MUTED, va="center")
    for lead, bottom in (("ii", 0.613), ("v1", 0.355)):
        ax = fig.add_axes((x0, bottom, width, 0.215))
        samples = leads[lead][times // 2]
        pad = max(1, np.ptp(samples) * 0.19)
        ax.set(xlim=(left_ms, end_ms), ylim=(min(samples) - pad, max(samples) + pad))
        ax.set_xticks(np.arange(left_ms, end_ms + 1, 60))
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10], integer=True))
        ax.set_axisbelow(True)
        ax.grid(True, color="#dce6ea", lw=0.8)
        ax.axvspan(a, b, color=REGION, zorder=0, lw=0)
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both", labelsize=11, length=0, pad=6, colors=MUTED)
        ax.set_ylabel(("II" if lead == "ii" else "V1") + "  (μV)", fontsize=12,
                      color=INK, weight="bold", labelpad=5)
        ax.plot(times, samples, color=INK, lw=1.9, solid_capstyle="round")
        if lead == "ii":
            ax.tick_params(labelbottom=False)
            points = [(guide, "D", GREEN)]
        else:
            ax.set_xlabel("距记录起点的时间（ms）", color=MUTED, fontsize=12, labelpad=6)
            ax.axvline(expert, lw=2, color=PINK, ls=(0, (4, 3)), zorder=3)
            points = [(p, "o", BLUE), (q, "^", CANDIDATE)]
        for pos, marker, color in points:
            ax.scatter(pos, leads[lead][pos // 2], marker=marker, s=120,
                       facecolor=color, edgecolor="white", lw=1.4, zorder=5)
    fig.text(x0, 0.222, f"II 引导 {guide}    原点 {p}    拟换点 {q}    专家 {expert} ms",
             fontsize=12.4, color=INK, va="center")
    fig.text(x0, 0.160, f"绝对误差    原点 {abs(p-expert)} ms    拟换点 {abs(q-expert)} ms"
             f"    最终 {abs(final-expert)} ms", color=GREEN, fontsize=13, weight="bold",
             va="center")
    print(title, f"record={rid} context={ctx} guide={guide} p={p} q={q} final={final} "
          f"expert={expert} predicted=[{a},{b}) ms")


def main():
    setup()
    rows, intervals = load()
    fig = plt.figure(figsize=(15.2, 8.35), dpi=130)
    for col, (rid, ctx, start) in enumerate(((183, 1, 1500), (89, 5, 5180))):
        draw(fig, col, rows[rid, ctx], intervals[rid], start)
    def dot(shape, color, label):
        return Line2D([], [], marker=shape, color=color, linestyle="none", markersize=9, label=label)
    keys = [dot("D", GREEN, "II 引导点"), dot("o", BLUE, "V1 原点"),
            dot("^", CANDIDATE, "38 ms 规则拟换点"),
            Line2D([], [], ls="--", lw=2, color=PINK, label="V1 专家 P 峰"),
            Patch(facecolor=REGION, label="U-Net 预测的 II 导联 P 区间")]
    fig.legend(handles=keys, loc="center", bbox_to_anchor=(0.51, 0.067), frameon=False,
               labelcolor=INK, ncol=len(keys), handletextpad=0.4, columnspacing=1.5, fontsize=13)
    out = ROOT / "docs" / "images" / "waveforms.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    main()
