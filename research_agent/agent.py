"""Evidence-driven ECG prior-art agent. Python 3.10+, standard library only."""
import argparse
import csv
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import unicodedata

from europepmc import search as online_search, refresh

HERE = Path(__file__).resolve().parent
POINTS = HERE.parent / "results" / "fusion_points.csv"
CARD_FILE = HERE / "evidence.json"
CACHE = HERE / "europepmc.json"
METHODS = {"V1_original": "p2 原点", "base38": "38 ms", "support": "38 ms + 区间",
           "prior": "38 ms + 历史", "both": "38 ms + 区间 + 历史"}
TERMS = {
    "multilead": "多导联 跨导联 双导联 同拍 multilead multi-lead cross-lead interlead fusion",
    "ii_v1": "II导联 II-V1 V1 lead-II Ⅱ导联",
    "candidate": "候选 极值 选点 candidate extrema",
    "polarity": "波谷 峰谷 极性 正负 倒置 双相 polarity trough biphasic negative",
    "threshold": "门槛 阈值 门限 threshold gate gating",
    "time": "时间 时差 同步 时序 timing lag alignment",
    "prominence": "显著度 prominence",
    "history": "历史 既往 邻拍 前拍 连续 跨拍 history previous temporal tracking",
    "template": "模板 template",
    "amplitude": "幅值 振幅 amplitude",
    "keep": "保留 原点 keep preserve",
    "reject": "拒绝 剔除 否决 丢弃 reject rejection veto",
    "boundary": "起止点 边界 界限 delineation onset offset boundary",
    "window": "搜索窗 窗口 window",
    "segmentation": "分割 区间 mask segmentation U-Net UNet",
    "quality": "质量 可靠度 信噪比 quality confidence",
    "reference": "专家 标注 LUDB annotation PhysioNet",
    "ii_label": "II标注 ISP-MED 标注转换",
    "lag_guard": "持续偏移 原始时差 interlead-lag-guard",
    "rollback": "原点回退 两次距离差 baseline-rollback",
    "mask_veto": "同一区间否决 same-mask-veto",
}


def norm(text):
    return unicodedata.normalize("NFKC", text).casefold().replace("−", "-")


def infer(text):
    # Keep English terms as words. Substrings suffice for Chinese technical phrases.
    text = norm(text)
    found = set()
    for tag, aliases in TERMS.items():
        for alias in aliases.split():
            a = norm(alias)
            if (a.isascii() and re.search(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", text)
                    or not a.isascii() and a in text):
                found.add(tag)
                break
    return found


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def title_index(bundle):
    rows = {}
    for search in bundle["queries"].values():
        for hit in search["hits"]:
            uid = hit["doi"].lower() or hit["id"]
            rows.setdefault(uid, hit)
    return list(rows.values())


def rank(query, docs, required=(), kind=None):
    """Rank source-backed evidence cards and unreviewed title hits separately."""
    tags = infer(query) | set(required)
    tokens = set(re.findall(r"[a-z0-9][a-z0-9.-]+|[\u4e00-\u9fff]{2,}", norm(query)))
    ranking = []
    for doc in docs:
        if kind and doc.get("kind") != kind:
            continue
        haystack = norm(doc["title"] + " " + doc.get("finding", ""))
        features = set(doc["tags"]) if "tags" in doc else infer(haystack)
        shared = sorted(features & tags)
        matched = [t for t in tokens if t in haystack]
        score = (4 * len(set(required) & features) + 2 * len(shared) + len(matched))
        if score:
            ranking.append(dict(id=doc["id"], score=score, features=shared,
                                title=doc["title"], url=doc["url"]))
    return sorted(ranking, key=lambda d: (-d["score"], d["id"]))


def inspect_claim(required, docs):
    """Never merge multiple documents into a single anticipation finding."""
    req = set(required)
    if not req or req - set(TERMS):
        raise ValueError("Expected one or more known claim features.")
    matches = [d["id"] for d in docs if req <= set(d["tags"])]
    represented = set().union(*(set(d["tags"]) for d in docs))
    return {"matching_ids": matches, "not_indexed": sorted(req - represented)}


def challenge(query, docs):
    """Decompose a new claim, then find the least-documented part to look up next."""
    features = infer(query)
    if not features:
        return {"features": [], "decision": "无法可靠解析。可先用 search 查题名或增加关键词。"}
    result = inspect_claim(features, docs)
    ranked = rank(query, docs, features)
    nearest = ranked[:3]
    seen = set(TERMS) - set(result["not_indexed"])
    by_id = {d["id"]: d for d in docs}
    gaps = features - set(by_id[nearest[0]["id"]]["tags"]) if nearest else features
    if result["matching_ids"]:
        next_step = "在原文核对操作顺序、输入和输出。宽泛要素已被同一来源覆盖。"
        search_for = features
    elif gaps - seen:
        next_step = "有要素尚未标引。先扩大词表，再核对专利实施例与论文方法节。"
        search_for = gaps - seen
    else:
        next_step = "要素分散在不同文献。追踪最相近工作的引证，单独核对差异。"
        search_for = gaps
    # These are inquiry terms, not invented publication titles.
    technical = {
        "lag_guard": "interlead time difference stability previous beats",
        "mask_veto": "segmentation interval candidate rejection",
        "rollback": "preserve original peak correction threshold",
        "ii_v1": "lead II V1 peak agreement",
        "ii_label": "lead II annotation segmentation",
        "polarity": "positive negative peak candidate",
    }
    followup = ["P wave ECG " + technical.get(t, TERMS[t].split()[-1]) for t in sorted(search_for)]
    return {"features": sorted(features), **result, "closest_evidence": nearest,
            "decision": next_step, "next_queries": followup}


def load_points(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        data = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(f)]
    if not data or len(data) != len({(r["record"], r["context"]) for r in data}):
        raise ValueError("Empty table or duplicate (record, context)")
    for r in data:
        if not r["onset"] <= r["expert_peak"] <= r["offset"]:
            raise ValueError("Unexpected annotation order")
        for method in ["support", "prior", "both"]:
            if r[method] not in (r["base38"], r["V1_original"]):
                raise ValueError("A veto must keep the old point or take the proposal")
        if r["both"] != (r["base38"] if r["support"] == r["prior"] == r["base38"]
                          else r["V1_original"]):
            raise ValueError("Combined decision is inconsistent")
    return data


def hit(r, method, ms):
    p = r[method]
    return (375 <= p <= 4625 and r["onset"] <= p <= r["offset"]
            and 2 * abs(p - r["expert_peak"]) <= ms)


def audit(data, ms):
    stats = {}
    for name in METHODS:
        original = [hit(d, "V1_original", ms) for d in data]
        chosen = [hit(d, name, ms) for d in data]
        losses = [r["record"] for r, b, y in zip(data, original, chosen) if b and not y]
        gains = sum(y and not b for b, y in zip(original, chosen))
        assert sum(chosen) == sum(original) + gains - len(losses)
        stats[name] = dict(hits=sum(chosen), gains=gains, losses=len(losses),
                           affected_records=len(set(losses)),
                           top3_losses=sum(c for _, c in Counter(losses).most_common(3)))
    return stats


def utility(item, cost):
    return item["gains"] - cost * item["losses"]


def select(stats, cost):
    if not math.isfinite(cost) or cost < 0:
        raise ValueError("Cost must be finite and non-negative")
    return max(stats, key=lambda m: (utility(stats[m], cost), -stats[m]["losses"]))


def analyze(docs, bundle, data, cost):
    """Plan, retrieve, criticize, branch, test, and record bounded conclusions."""
    trace, review = [], []
    titles = title_index(bundle)
    def record(action, **details):
        trace.append(dict(step=len(trace)+1, tool=action, **details))

    def topic_titles(tasks):
        return title_index({"queries": {q: bundle["queries"][q] for q in tasks}})

    def probe(label, parent, claim, query, required, tasks):
        record("propose", node=label, parent=parent, claim=claim, test=required)
        matches = rank(query, docs, required)
        record("retrieve", node=label, query=query, selected=matches[:5],
               metadata_queries={q: bundle["queries"][q]["count"] for q in tasks},
               title_leads=rank(query, topic_titles(tasks))[:3])
        check = inspect_claim(required, docs)
        record("check_counterexample", node=label, **check)
        ids = check["matching_ids"]
        if ids:
            result = "已有单篇材料覆盖这些要素，撤回宽泛主张。"
        elif check["not_indexed"]:
            result = "有待核实的要素缺少正面标记，需阅读全文和扩展检索。"
        else:
            result = "多篇分别涉及，尚需核对单篇是否完整覆盖。"
        review.append([label, claim, ids, result, matches[:3]])
        return ids

    record("load", reviewed=len(docs), unique_titles=len(titles),
           records=len({r["record"] for r in data}), beats=len(data))
    broad = probe("A", None, "用多导联时间信息辅助 P 峰定位",
                  "多导联 P 峰 timing cross-lead candidate", ["multilead", "time"], ["lead"])
    if broad:
        record("revise", node="A", reason="宽泛思路已有来源，限定导联和候选极性。")
    else:
        record("widen", node="A", reason="提取不到直接反例，改用具体导联名检索。")
    pair = probe("B", "A", "以 II 的时间位置比对 V1 的极大值和极小值",
                 "V1 II导联 候选 峰谷 极性 时差", ["ii_v1", "polarity", "time", "candidate"], ["pair"])
    if pair:
        record("revise", node="B", reason="峰谷关联已有反例。以误改为代价，检查何时放弃替换。")
    else:
        record("review_needed", node="B", reason="核心导联对没有直接反例，保留人工复核。")
    scores = {ms: audit(data, ms) for ms in (20, 40)}
    record("score_existing_predictions", scoring="paired within record and beat", outcomes=scores)
    base = scores[20]["base38"]
    if base["losses"]:
        record("expand", node="B", reason="原来命中却被改错，拆开历史和分割两个限制。", losses=base["losses"])
        if base["top3_losses"] * 2 >= base["losses"]:
            record("prioritize", node="C", reason="误改至少一半集中在三条记录，先检查邻拍历史。")
        probe("C", "B", "使用历史时间信息筛选当前 P 波候选",
              "历史 既往 邻拍 PR PP candidate rejection", ["history", "time", "candidate"], ["history"])
        probe("D", "B", "用分割结果和阈值辅助波形定位",
              "U-Net ECG delineation segmentation threshold 分割", ["segmentation", "threshold"], ["mask"])
        probe("E", ["C", "D"], "仅在时差门槛通过、同一预测区间支持且无稳定历史偏移时换点，否则回退原坐标",
              "II导联 V1 时差 峰谷 原点回退 同一区间否决 持续偏移 history mask veto",
              ["ii_v1", "polarity", "time", "rollback", "mask_veto", "lag_guard"], ["veto", "combined"])
    if base["losses"] and not bundle["queries"]["combined"]["count"]:
        fallback = ["lead", "pair", "history", "mask"]
        record("relax_search", reason="联合检索过窄，拆为导联、历史与分割术语并集，避免将零命中当成首创。",
               fallback=fallback, title_queue=[r["id"] for r in topic_titles(fallback)])
    for ms, s in scores.items():
        for weight in sorted({1, 2, cost}):
            record("compare", tolerance=ms, loss_weight=weight, preferred=select(s, weight),
                   utility={m: utility(item, weight) for m, item in s.items()})
    record("stop", reason="已比较有限候选。需独立记录及人工全文复核，停止自动扩展。")
    return trace, review, scores


def render(docs, bundle, review, scores, n, cost):
    by_id = {d["id"]: d for d in docs}
    def link(k):
        return f"[{k}]({by_id[k]['url']})"

    s = scores[20]
    a, b = s["support"], s["both"]
    dfp, dtp = a["losses"] - b["losses"], a["gains"] - b["gains"]
    query_rows = bundle["queries"]
    lines = [
        "# V1 的 P 峰什么时候值得换点？", "",
        "## 一、先查最像的反例", "",
        f"**II 导联引导 V1 在峰谷间选择已有明确先例。** {link('CN1')} 的说明书 A2 和 B2 公开了这种比较。"
        "该文献中的 20 ms 用于导联间临近判断，本实验的 ±20 ms 用于对照专家参考评分，两者用途不同。"
        "不能把换导联、加波谷或把时间阈值取成 38 ms 单独作为原创依据。", "",
        "值得检验的问题是，**当一个替换建议更接近 II 的预测时，什么证据足以保留 V1 原点？** "
        "考察分割区间与原始时差历史能否减少误改，以及为此放弃多少次纠错。", "",
        "## 二、Agent 怎样修订假设", "",
        "| 节点 | 待查说法 | 同篇要素匹配 | 决策 |", "|---|---|---|---|"]
    for label, claim, ids, result, matches in review:
        refs = "、".join(link(k) for k in ids) or "未命中完整组合"
        lines.append(f"| {label} | {claim} | {refs} | {result} |")
    lines.extend(["", "单篇匹配要求同一份证据卡具备全部指定标签。标签依据公开原文、摘要或索引片段整理，"
                  "缺标签只代表未标引。节点 E 中三个专门条件没有据此获得新颖性证明。"
                  "查看[逐步日志](trace.jsonl)中的检索词、候选排名、未标引标签、打分及停止条件。", "",
                  "## 三、与最接近工作的差异", "",
                  "| 对照 | 对方已做 | 还要区分什么 |", "|---|---|---|"])
    for k in ["CN1", "CN6", "CN5", "WO1", "L1", "L3", "L5", "C2"]:
        d = by_id[k]
        lines.append(f"| {link(k)} | {d['finding']} | {d['contrast']} |")
    lines.extend(["", "## 四、回到代码和实验", "",
        "1. [候选生成与门槛](../experiments/v1_gate.py)保留 V1 的前三个局部极大值和一个最显著极小值。"
        "有原点时，最近的拟换点距 II 预测不超过 40 ms，且至少比原点近 10 ms。原点与 II 的差距还要达到训练所得 38 ms。"
        "无原点时按 40 ms 条件尝试补检。",
        "2. [区间与历史](../experiments/fusion.py)使用完整 10 秒输入的 U-Net 预测。"
        "区间条件检查 II 预测和 V1 拟换点是否同在一个 P 波段。历史条件检查前三拍原始 V1−II 时差及当前时差与前三拍中位数的偏差是否都不超过 10 ms。"
        "历史稳定或区间不支持时，双保护保留原点。修正坐标不写回历史。",
        f"3. Agent 独立读取[冻结坐标表](../results/fusion_points.csv)的 {n} 拍，按 V1 峰与人工峰相距不超过指定容差，且位于 P 区间、500 Hz 采样点 375 至 4625 内判定命中。"
        "下表新增和丢失均逐拍与 p2 比较。", "",
        "| 容差 | 策略 | 命中 | 新增 | 丢失 | 新增减丢失 | 新增减两倍丢失 |",
        "|---|---|---:|---:|---:|---:|---:|"])
    for ms, results in scores.items():
        for key, item in results.items():
            lines.append(f"| ±{ms} ms | {METHODS[key]} | {item['hits']} | {item['gains']} | {item['losses']} | "
                         f"{utility(item, 1):+} | {utility(item, 2):+} |")
    base = s["base38"]
    lines.extend(["", f"±20 ms 下，38 ms 规则丢失的 {base['losses']} 拍分布在 {base['affected_records']} 条记录，"
                  f"其中前三条合计 {base['top3_losses']} 拍。误改集中促使 Agent 检查记录内的稳定偏移。", "",
                  f"**把每次新增记作 1，把每次误改的代价设为 λ。** 当前 λ 取 {cost:g}，"
                  f"±20 ms 的最高分策略为 **{METHODS[select(s, cost)]}**。"])
    if dfp > 0:
        lines.extend(["",f"相比只用区间，双保护少误改 {dfp} 拍，也少救回 {dtp} 拍。两种策略得分相同的代价为 "
                      f"λ = {dtp}/{dfp} = {dtp/dfp:.2f}。这只是两条候选规则在这批记录上的交点。"
                      "λ 是敏感性分析假设，未按临床损失或独立数据校准。"])
    lines.extend(["", "结果基于专家 QRS 锚点、离线邻拍和有完整 P 波参考的样本。"
                  "不能由此估计实时性能、无 P 误报或处置风险。数据多次用于开发，不能把同批记录的最高分解释为独立验证。"
                  "同一记录内心拍相关，[记录级分析](../results/record_audit.md)只覆盖其中的基础方法。", "",
                  "## 五、检索范围和证据", "",
                  f"Europe PMC 题录快照时间为 {bundle['at_utc']}。每个查询最多保留前 8 条，"
                  f"共取回 {sum(len(r['hits']) for r in query_rows.values())} 条，按 DOI 或来源编号合并后有 {len(title_index(bundle))} 条。"
                  f"下方另外整理了 {len(docs)} 张带定位信息的证据卡，含摘要、论文、专利文本和源码。两部分有重合。", "",
                  "| 检索主题 | 服务返回总数 | 收录题录 |", "|---|---:|---:|"])
    for key, r in query_rows.items():
        lines.append(f"| [{key}]({r['url']}) | {r['count']} | {len(r['hits'])} |")
    lines.extend(["", "题名和摘要检索可能漏掉只在正文出现的实现细节。联合查询的零命中不能证明没有相同方案。"
                  "详见[原始检索式与返回标识](europepmc.json)、[网页补查记录](queries.md)和[证据卡](evidence.json)。", "",
                  "### 可逐条复核的依据", ""])
    for d in sorted(docs, key=lambda x: (x["kind"], x["id"])):
        lines.extend([f"- {link(d['id'])} · {d['title']}。{d['locator']}。{d['finding']}"])
    lines.extend(["", "## 六、保留什么，如何反驳", "",
        "可保留的研究假设是，在更换 V1 原点前同时检查预测区间和未经回写的导联时差历史，"
        "可能降低连续误改，但也可能持续保留错误峰。现有比较已经显示这种代价。"
        "如果分割区间错位或某条记录的 V1 持续选错，稳定性本身不能证明选对。", "",
        "下一步应先冻结门槛和代价，再用未参与设计的记录比较单阈值、区间、历史和双保护。"
        "比较按记录配对的增益、误改和连续误改最长长度，增设自动 QRS、无 P 标签和节律变化组。"
        "若独立样本未降低误改，或代价加权收益无改善，应放弃相应的保护条件。", "",
        "若需进一步评估专利潜力，应扩展到 CNIPA、PATENTSCOPE、Espacenet 的同族和引证，逐条核对中英文权利要求。"
        "这里仅提供技术比对，未对可专利性、权利范围或实施自由作法律判断。"])
    return "\n".join(lines) + "\n"


def run(args):
    if args.refresh:
        refresh(CACHE)
    docs, bundle, data = read_json(CARD_FILE), read_json(CACHE), load_points(POINTS)
    trace, review, scores = analyze(docs, bundle, data, args.cost)
    trace[0]["sha256"] = {p.name: sha256(p.read_bytes()).hexdigest() for p in (CARD_FILE, CACHE, POINTS)}
    body = render(docs, bundle, review, scores, len(data), args.cost)
    out = HERE
    out.mkdir(parents=True, exist_ok=True)
    (out / "trace.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in trace), encoding="utf-8")
    (out / "report.md").write_text(body, encoding="utf-8")
    print(f"证据卡 {len(docs)} 张，题录去重后 {len(title_index(bundle))} 条，决策日志 {len(trace)} 步。")
    for label, claim, ids, result, _ in review:
        print(f"{label}  {claim}  {', '.join(ids) or result}")
    for ms, items in scores.items():
        print(f"±{ms} ms，λ = {args.cost:g}，最高分策略 {METHODS[select(items, args.cost)]}")
    print("报告已写入", out.name + "/report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    exe = sub.add_parser("run", help="检索、反例核对和实测结果决策")
    exe.add_argument("--cost", type=float, default=1.0, help="一次误改相对于一次纠错的假设代价")
    exe.add_argument("--refresh", action="store_true", help="联网更新 Europe PMC 元数据")
    look = sub.add_parser("search", help="按中文或英文检索，默认离线")
    look.add_argument("query")
    look.add_argument("--live", action="store_true", help="将输入的公开检索词发给 Europe PMC")
    look.add_argument("--kind", choices=["论文", "专利", "数据", "代码"])
    trial = sub.add_parser("challenge", help="将自定义研究假设拆成要素、查找反例、提出下一轮问题")
    trial.add_argument("claim")
    args = parser.parse_args()
    if args.cmd == "run":
        run(args)
        return
    if args.cmd == "challenge":
        print(json.dumps(challenge(args.claim, read_json(CARD_FILE)), ensure_ascii=False, indent=2))
        return
    results = rank(args.query, read_json(CARD_FILE), kind=args.kind)
    print("证据卡，按匹配分排序")
    for hit_row in results[:5]:
        print(hit_row["id"], hit_row["title"], hit_row["url"], sep="  ")
    if args.kind not in ("专利", "代码", "数据"):
        if args.live:
            reply = online_search(args.query)
            print("Europe PMC 在线匹配总数", reply["count"])
            titles = reply["hits"]
        else:
            titles = rank(args.query, title_index(read_json(CACHE)))[:5]
        print("仅题录，需核实正文")
        for row in titles:
            print(row["id"], row["title"], row["url"], sep="  ")


if __name__ == "__main__":
    main()
