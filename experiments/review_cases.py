"""Export only LUDB60 out-of-fold examples for a first review of P-peak choices."""
import csv
import json
from pathlib import Path
import re

import numpy as np
from sklearn.model_selection import GroupKFold

from v1_gate import (DEFAULT, ROOT, TRAIN, choose, fit, fit_threshold, hit,
                     prepare, rows, threshold_choice)

DATA = ROOT / "data" / "LUDB60"


def raw_uv(header):
    """Read only the two public LUDB leads. Display original microvolt amplitudes."""
    lines = header.read_text(encoding="utf-8").splitlines()
    if lines[0].split()[1:4] != ["12", "500", "5000"]:
        raise ValueError("Expected a 10 s LUDB recording.")
    x = np.fromfile(header.with_suffix(".dat"), dtype="<i2").reshape(5000, 12)
    leads = {}
    for i, line in enumerate(lines[1:13]):
        cells = line.split()
        if cells[-1] in ("ii", "v1"):
            gain = re.fullmatch(r"([0-9.]+)\((-?\d+)\)/mV", cells[2])
            if cells[1] != "16" or not gain or int(x[0, i]) != int(cells[5]):
                raise ValueError(header)
            scale, zero = map(float, gain.groups())
            leads[cells[-1]] = np.rint(1000 * (x[:, i].astype(float) - zero) / scale).astype(int)
    return leads


def predictions():
    proposals = prepare(DEFAULT)
    refs = {k: r for k, r in rows(DEFAULT / "complete_beats.csv", {"V1"}) if k[0] == TRAIN}
    guide = dict(rows(DEFAULT / "all_target_windows.csv", {"II"}))
    keys = sorted(refs)
    records = []
    for fold, (a, b) in enumerate(GroupKFold(5).split(keys, groups=[k[1] for k in keys]), 1):
        tr, val = [keys[i] for i in a], [keys[i] for i in b]
        assert not {k[1] for k in tr}.intersection(k[1] for k in val)
        model, _, _ = fit(tr, proposals, refs)
        t = fit_threshold(tr, proposals, refs)
        lr = choose(model, val, proposals)
        for k in val:
            ref = refs[k]
            p, q, _ = proposals[k]
            selected = [p, q, threshold_choice(proposals[k], t), lr[k]]
            ok = [int(hit(ref, s, 20)) for s in selected]
            assert ref["reference_peak_lo"] == ref["reference_peak_hi"]
            records.append(dict(record=int(k[1]), context=int(k[2]), fold=fold, threshold_ms=t,
                                II=int(guide[k]["extended_final"]), p2=p, suggested=q,
                                threshold=selected[2], logistic=lr[k], R=int(ref["r"]),
                                onset=int(ref["reference_on"]), expert=int(ref["reference_peak_lo"]),
                                offset=int(ref["reference_off"]), p2_hit=ok[0], suggested_hit=ok[1],
                                threshold_hit=ok[2], logistic_hit=ok[3]))
    assert len(records) == 399
    assert [sum(row[m + "_hit"] for row in records)
            for m in ["p2", "suggested", "threshold", "logistic"]] == [214, 238, 253, 258]
    return sorted(records, key=lambda r: (r["record"], r["context"]))


def examples(records):
    # Illustrate decisions in both directions. This selection is not an accuracy sample.
    pool = {}
    headers = {int(h.stem): h for h in DATA.rglob("*.hea")}
    for r in records:
        if r["p2"] == r["suggested"] or min(r["p2"], r["suggested"], r["II"]) < 0:
            continue
        codes = "".join(str(r[n + "_hit"]) for n in ["p2", "suggested", "threshold", "logistic"])
        left = min(r["II"], r["p2"], r["suggested"], r["onset"]) - 25
        right = max(r["II"], r["p2"], r["suggested"], r["offset"]) + 18
        if left < 0 or right >= r["R"] or right - left > 165:
            continue
        leads = raw_uv(headers[r["record"]])
        data = {name: wave[left:right+1].tolist() for name, wave in leads.items()}
        display = dict(**r, start=left, **data)
        # Favor clear raw traces at the two competing points, and a distinct guide.
        amp = abs(int(leads["v1"][r["p2"]]) - int(leads["v1"][r["suggested"]]))
        quality = (r["threshold_ms"] == 38, 1.0 * amp / max(1, np.ptp(data["v1"])), amp)
        pool.setdefault(codes, []).append((quality, display))
    cases, used = [], set()
    for code in ("0111", "1000", "1011", "0100", "0101", "0110", "1001", "1010", "0000", "1111"):
        options = sorted(pool.get(code, []), key=lambda item: item[0], reverse=True)
        if options:
            case = next((v for _, v in options if v["record"] not in used), options[0][1])
            used.add(case["record"])
            cases.append(case)
    return cases


if __name__ == "__main__":
    records = predictions()
    output = ROOT / "results" / "ludb60_review.csv"
    output.parent.mkdir(exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    chosen = examples(records)
    cache = ROOT / ".local" / "review_examples.json"
    cache.parent.mkdir(exist_ok=True)
    cache.write_text(json.dumps(chosen, separators=(",", ":")), encoding="utf-8")
    template = (ROOT / "scripts" / "review-template.html").read_text(encoding="utf-8")
    (ROOT / "docs" / "review.html").write_text(
        template.replace("__CASES__", cache.read_text(encoding="utf-8")), encoding="utf-8")
    print(f"LUDB60: {len(records)} scores, {len(chosen)} review examples. {output}")
