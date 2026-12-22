"""Local one-epoch check of ISP-MED's U-Net, restricted to the LUDB60 folder."""
import argparse
import csv
from collections import Counter
import hashlib
from pathlib import Path
import re
import sys

import numpy as np
from scipy.signal import resample
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "LUDB60"
SRC = ROOT / "delineation_code"
REV = "812c52eac07e600720519dc263bf0af6c8d5e805"
LEADS = "i ii iii avr avl avf v1 v2 v3 v4 v5 v6".split()
LABEL = {24: 0, 1: 1, 27: 2}  # p, N, t


def load_source(src):
    # Confirm the two source files match the Git blobs including on CRLF checkouts.
    for file, blob in {
        "models/unet_ludb.py": "bf937bffc18df491e97b0bbf407ef9dbbd04abcc",
        "utils/preprocessing.py": "0eb761ee1e29f2fbfbb9373d8e3afb97a29286eb",
    }.items():
        data = (src / file).read_bytes().replace(b"\r\n", b"\n")
        # Compare against the upstream blob after removing only our formula comments.
        data = b"".join(line for line in data.splitlines(True) if not line.lstrip().startswith(b"# [ECG-"))
        if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != blob:
            raise ValueError(f"Expected ISP-MED {REV} for {file}")
    sys.path[:0] = [str(src / "models"), str(src / "utils")]
    from unet_ludb import UNetECG, BCEWithLogitsLoss
    from preprocessing import preprocess_ecg_record
    return UNetECG, BCEWithLogitsLoss, preprocess_ecg_record


def read_wave(path):
    # Local adapter for the interleaved format-16 records in this subset only.
    lines = path.read_text(encoding="utf-8").splitlines()
    leads = [line.split() for line in lines[1:13]]
    if lines[0].split()[1:4] != ["12", "500", "5000"] or [r[-1] for r in leads] != LEADS:
        raise ValueError(f"Unsupported header: {path.name}")
    raw = np.fromfile(path.with_suffix(".dat"), dtype="<i2").reshape(5000, 12)
    mv = np.empty((12, 5000), dtype=np.float64)
    for i, r in enumerate(leads):
        gain = re.fullmatch(r"([0-9.]+)\((-?\d+)\)/mV", r[2])
        if r[1] != "16" or not gain or raw[0, i] != int(r[5]) or np.any(raw[:, i] == -32768):
            raise ValueError(f"Unsupported signal: {path.name}, {r[-1]}")
        scale, zero = map(float, gain.groups())
        mv[i] = (raw[:, i].astype(np.float64) - zero) / scale
    return mv


def read_ii(path):
    # This subset uses ordinary WFDB time deltas and one long SKIP.
    words = np.fromfile(path.with_suffix(".ii"), dtype="<u2").tolist()
    i = time = 0
    marks = []
    while i < len(words):
        word = words[i]
        i += 1
        if word == 0 and i == len(words):
            return marks
        code = word >> 10
        if code == 59:
            delta = (words[i] << 16) | words[i + 1]
            time += delta if delta < 2**31 else delta - 2**32
            i += 2
        elif code in (39, 40, 1, 24, 27):
            time += word & 1023
            if not 0 <= time < 5000:
                raise ValueError(path)
            marks.append((code, time))
        else:
            raise ValueError(f"Unexpected annotation {code} in {path.name}")
    raise ValueError(f"No end marker in {path.name}")


def triples(marks, stride):
    # Stride 3 reproduces utils/unet_dataloader.py. Stride 1 is for auditing only.
    result = []
    for i in range(0, len(marks) - 2, stride):
        (left, start), (code, peak), (right, end) = marks[i:i + 3]
        if left == 39 and right == 40 and code in LABEL:
            result.append((LABEL[code], start, peak, end))
    return result


def dataset(data, preprocess):
    paths = sorted(data.rglob("*.hea"), key=lambda p: int(p.stem))
    if len(paths) != 60 or len({p.stem for p in paths}) != 60:
        raise ValueError("Expected LUDB60 with 60 unique records")
    expected, actual = Counter(), Counter()
    with (data / "专家位置参考.csv").open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            if r["lead"] == "II" and r["field"] in ("P", "T", "R_on"):
                expected[r["record"], r["field"], int(r["sample"])] += 1
    xs, ys, audit = [], [], []
    for path in paths:
        marks = read_ii(path)
        fixed, scanned = triples(marks, 3), triples(marks, 1)
        for k, start, peak, end in scanned:
            field = ["P", "R_on", "T"][k]
            actual[path.stem, field, start if k == 1 else peak] += 1
        if fixed != scanned:
            audit.append((path.stem, len(fixed), len(scanned)))
        x = preprocess(resample(read_wave(path), 10000, axis=1), ecg_length=10, frequency=1000)
        y = np.zeros((4, 10000), dtype=np.float32)
        for label, start, _, end in fixed:
            y[label, 2 * start:2 * end] = 1
        y[3] = (y[:3].max(axis=0) == 0)
        # Match the upstream LUDB option set_to_zero_ends. Offline only.
        if fixed:
            x[:, :2 * fixed[0][1]] = 0
            x[:, 2 * fixed[-1][3]:] = 0
        xs.append(x)
        ys.append(y)
    if actual != expected:
        raise ValueError(f"II lead audit failed: {sum((actual-expected).values())} extra, "
                         f"{sum((expected-actual).values())} missing")
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys)), [p.stem for p in paths], audit


def main(args):
    net, loss, preprocess = load_source(args.source.resolve())
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    if device == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    x, y, ids, audit = dataset(args.data, preprocess)
    # Same split procedure as train.py on a numerically sorted list of IDs.
    perm = np.random.RandomState(42).permutation(len(ids))
    train = perm[12:]
    val = perm[:12][np.random.RandomState(42).permutation(12)[6:]]
    loader = DataLoader(TensorDataset(x[train], y[train]), batch_size=2, shuffle=True)
    model = net(in_channels=12, out_channels=4).to(device)
    criterion = loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    losses = []
    model.train()
    for signals, masks in loader:
        optimizer.zero_grad(set_to_none=True)
        logits = model(signals.to(device))
        objective = criterion(logits, masks.to(device))
        if not torch.isfinite(objective):
            raise ValueError("Non-finite loss")
        objective.backward()
        optimizer.step()
        losses.append(objective.item())

    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(x[[i]].to(device)).cpu() for i in val])
    validation = criterion(pred, y[val]).item()
    if not np.isfinite(validation) or pred.shape != (6, 4, 10000):
        raise ValueError("Invalid validation run")
    hw = torch.cuda.get_device_name() if device == "cuda" else "CPU"
    audit_text = "、".join(f"记录 {i} 按三项分组得到 {n} 段，逐项扫描得到 {m} 段" for i, n, m in audit)
    lines = [
        "# ISP-MED 的 U-Net 单轮训练检查", "",
        f"已在 {hw} 上完成 1 轮训练，共 {len(loader)} 次参数更新。"
        f"训练平均 BCE 为 {np.mean(losses):.5f}，验证平均 BCE 为 {validation:.5f}。"
        "这两个数只用于确认程序运行和损失有限，不能代表论文精度或 P 峰命中率。", "",
        "## 本次运行", "",
        f"- 使用 [ISP-MED 源码](https://github.com/AvetisyanAram/ISP-MED/tree/{REV}/delineation_code) 的原始 UNetECG、BCEWithLogitsLoss 和标准化函数，文件版本已校验。",
        f"- PyTorch {torch.__version__}。模型有 {sum(p.numel() for p in model.parameters()):,} 个参数。"
        "Adam 学习率 0.003，批量大小 2，随机种子 42。",
        "- 输入是 12 导联、10 秒的公开 LUDB 波形，从 500 Hz 重采样到 1000 Hz。"
        "输出为 P、QRS、T、背景四通道，单批形状为 2 × 4 × 10000。",
        "- LUDB60 按记录号升序排列再拆分，48 条训练、6 条验证、6 条未参与训练验证。未在此模型上评测 LUDB140。",
        "- 本次验证记录为 " + "、".join(ids[i] for i in val) + "。", "",
        "## 与完整复现的区别", "",
        "使用轻量本地读取脚本代替官方 WFDB 和 Hydra 入口，按原项目规则提取 II 导联三元组生成区间掩码，"
        "沿用人工标注首尾之外置零的离线设置。实际部署不能依赖这些人工边界。"
        "未运行原论文全套训练、后处理和六个边界的评价，没有保存模型权重。", "",
        "逐项扫描的 II 导联 P 峰、T 峰和 QRS 起点已经逐点对照本地专家参考表。"
        f"对比原项目按三项分组的结果，{audit_text or '没有差异'}。"
        "训练检查保留原分组方式。标注读取差异应单列对照，避免误计为算法改进。", "",
        "从课程项目根目录运行 D:/Anaconda3/envs/pytorch/python.exe -B -X utf8 experiments/unet_smoke.py。"
    ]
    out = ROOT / "results" / "unet_smoke.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(lines[2], audit_text, out, sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--source", type=Path, default=SRC)
    parser.add_argument("--cpu", action="store_true")
    main(parser.parse_args())
