"""Course run of ISP-MED's UNetECG. Use LUDB60 for fitting, LUDB140 for scoring."""
import argparse
import csv
import json
import statistics
import sys
from types import SimpleNamespace

import numpy as np
from scipy.signal import resample
import torch
from torch.utils.data import DataLoader, TensorDataset

from unet_smoke import (ROOT, DATA, SRC, REV, dataset, load_source, read_ii,
                        read_wave, triples)
from unet_curve import evaluate

sys.path.insert(0, str(ROOT / "delineation_code"))
from postprocessing import calculate_mask, remove_overlaps

OUT = ROOT / "results"
LOCAL = ROOT / ".local" / "unet_eval"
WEIGHTS = LOCAL / "best_unet.pt"
HISTORY = OUT / "unet_history.csv"
HISTORY_KEYS = ["epoch", "lr", "train_bce", "val_bce", "p_dice", "qrs_dice", "t_dice"]
CFG = SimpleNamespace(
    model_params=SimpleNamespace(model_name="UNetECG"),
    eval_params=SimpleNamespace(gap_to_fill_dist=300, interval_len_to_remove=50),
)


def train(net, criterion, device, x, y, ids):
    # Same order as train.py on the 60 sorted IDs. No test records enter this function.
    indices = np.random.RandomState(42).permutation(60)
    fit = indices[12:]
    split = indices[:12][np.random.RandomState(42).permutation(12)]
    valid = split[6:]
    loader = DataLoader(TensorDataset(x[fit], y[fit]), batch_size=2, shuffle=True)
    model = net(in_channels=12, out_channels=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.4, patience=3)
    best, stale = float("inf"), 0
    history = []
    with HISTORY.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(HISTORY_KEYS)
        for epoch in range(1, 51):
            lr = optimizer.param_groups[0]["lr"]
            model.train()
            losses = []
            for signals, masks in loader:
                optimizer.zero_grad(set_to_none=True)
                value = criterion(model(signals.to(device)), masks.to(device))
                if not torch.isfinite(value):
                    raise ValueError("Non-finite loss")
                value.backward()
                optimizer.step()
                losses.append(value.item())
            metrics = evaluate(model, x[valid], y[valid], criterion, device)
            validation = metrics[0]
            if not np.isfinite(validation):
                raise ValueError("Non-finite validation loss")
            history.append([epoch, lr, float(np.mean(losses)), *metrics])
            writer.writerow(history[-1])
            f.flush()
            print(f"Epoch {epoch:2d}  lr {lr:.6f}  train {history[-1][2]:.5f}  "
                  f"val {validation:.5f}  P Dice {metrics[1]:.2%}", flush=True)
            scheduler.step(validation)
            if validation < best:
                best, stale = validation, 0
                torch.save({"state_dict": model.state_dict(), "epoch": epoch, "val_bce": best,
                            "fit": [ids[i] for i in fit], "valid": [ids[i] for i in valid],
                            "reserve": [ids[i] for i in split[:6]]}, WEIGHTS)
            else:
                stale += 1
                if stale >= 8:
                    break
    return history


def test_records(paths, preprocess, audit):
    for path in paths:
        marks = read_ii(path)
        fixed, scanned = triples(marks, 3), triples(marks, 1)
        if fixed != scanned:
            audit.append((path.stem, len(fixed), len(scanned)))
        x = preprocess(resample(read_wave(path), 10000, axis=1), 10, 1000)
        y = np.zeros((4, 10000), dtype=np.float32)
        for label, start, _, end in fixed:
            y[label, 2 * start:2 * end] = 1
        y[3] = y[:3].max(axis=0) == 0
        # The baseline uses the reference span at inference. Also test without it.
        masked = x.copy()
        if fixed:
            masked[:, :2 * fixed[0][1]] = 0
            masked[:, 2 * fixed[-1][3]:] = 0
        yield torch.from_numpy(masked), torch.from_numpy(x), torch.from_numpy(y)


@torch.no_grad()
def infer(model, paths, preprocess, device):
    model.eval()
    audit, targets, masked, whole = [], [], [], []
    for clipped, raw, target in test_records(paths, preprocess, audit):
        batch = torch.stack([clipped, raw]).to(device)
        predictions = model(batch).cpu()
        if not torch.isfinite(predictions).all():
            raise ValueError("Non-finite logits")
        # engine.eval_fn merges both predicted segments and references, but only
        # the predictions are filtered with the QRS > P > T overlap priority.
        targets.append(calculate_mask(target, CFG)[0])
        for logits, result in zip(predictions, [masked, whole]):
            result.append(remove_overlaps(calculate_mask(logits, CFG)[0]))
    return targets, masked, whole, audit


def scores(predictions, targets, tolerance=150):
    """Replicate metric_utils.check_label and collect its otherwise print-only metrics."""
    results = []
    for label, wave in enumerate(("P", "QRS", "T")):
        for side, kind in [(1, "起点"), (2, "终点")]:
            errors, fp, fn = [], 0, 0
            for pred, target in zip(predictions, targets):
                # New pool per record, class and boundary. Match the first eligible
                # reference in chronological order, then remove it for this boundary.
                pool = [t[side] for t in target if t[0] == label]
                for p in (s[side] for s in pred if s[0] == label):
                    found = next((i for i, t in enumerate(pool) if p and abs(t-p) < tolerance), None)
                    if found is None:
                        fp += 1
                    else:
                        errors.append(pool.pop(found) - p)  # 1 sample = 1 ms at 1 kHz
                fn += len(pool)
            tp = len(errors)
            if tp < 2:
                raise ValueError(f"Insufficient matches for {wave}{kind}")
            results.append([wave + kind, tp, fp, fn, tp / (tp + fn), tp / (tp + fp),
                            2 * tp / (2 * tp + fp + fn), statistics.mean(errors),
                            statistics.stdev(errors)])
    return results


def table(records):
    lines = [
        "| 边界 | TP | FP | FN | Se | PPV | F1 | 平均误差 (ms) | 样本标准差 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for wave, tp, fp, fn, se, ppv, f1, mu, sd in records:
        lines.append(f"| {wave} | {tp} | {fp} | {fn} | {se:.2%} | {ppv:.2%} | "
                     f"{f1:.2%} | {mu:+.2f} | {sd:.2f} |")
    return lines


def report(best, history, hw, audit, masked, whole):
    row = history[best["epoch"] - 1]
    labels = "、".join(f"记录 {i} 从 {n} 段变为 {m} 段" for i, n, m in audit)
    lines = [
        "# ISP-MED 一维 U-Net 的 LUDB 六边界实验", "",
        f"模型在 LUDB60 中的 48 条记录上训练，限定 50 轮，实际运行 {len(history)} 轮。"
        f"按 6 条验证记录的平均二元交叉熵选择第 {best['epoch']} 轮，验证损失为 {row[3]:.5f}。"
        "冻结模型后在另外 140 条记录上评测 II 导联的波形边界。全部数值来自本次课程实验。", "",
        "## 沿用原代码的首尾置零设置", "",
        "原项目用 II 导联标注的首个起点和末个终点确定有效信号范围，范围以外的 12 导联输入均置零。"
        "这个操作依赖专家提供的边界，结果限于离线条件。", "",
        *table(masked), "",
        "## 取消测试输入的首尾置零", "",
        "下表使用同一份权重和同一批参考标签。推理保留完整的 10 秒信号，不用专家标注决定何处置零。"
        "预测若落在未标注的首尾区域，也可能被计为误报。两表的差异含标注覆盖范围的影响。", "",
        *table(whole), "",
        "## 如何复算", "",
        f"- 使用 [ISP-MED 原始实现](https://github.com/AvetisyanAram/ISP-MED/tree/{REV}/delineation_code)，"
        f"硬件为 {hw}，PyTorch {torch.__version__}。用本地读取器替代 WFDB 和 Hydra，"
        "保留原网络、BCE、逐导联标准化、后处理和 II 导联监督。12 导联信号从 500 Hz 重采样到 1000 Hz。",
        "- 训练集按记录号升序后使用随机种子 42 划分，验证号为 " + "、".join(best["valid"]) +
        "。另外保留 " + "、".join(best["reserve"]) + "，这 6 条没有用于训练、验证或以上两表的统计。"
        "固定 LUDB140 全部记录评测，跳过原 pred.py 对输入清单再次抽取 10% 的过程。",
        "- Adam 初始学习率 0.003，训练批量从 16 调为 2，使用单记录验证。"
        "按验证损失调整学习率，ReduceLROnPlateau 的 patience 为 3，系数为 0.4。"
        "连续 8 轮验证损失未严格下降则停止。每轮损失与验证分割 Dice 见 [训练记录](unet_history.csv)。",
        "- 原读取方式每三个符号读取一组。改为逐符号扫描时，" + (labels or "完整区间数未变") +
        "。本实验保留原方式，不用人工修正结果替换参考。",
        "- 预测和参考掩码均按原逻辑转成区间，按时间顺序合并相邻同类且相距不超过 300 ms 的片段，"
        "去除短于 50 ms 的区间。仅预测区间执行重叠剔除，优先级依次为 QRS、P、T。", "",
        "### 统计口径", "",
        "按记录、波形和起止点分别做一对一匹配。沿用原代码对时间为 0 的预测不匹配，"
        "其余按时间顺序选取首个绝对误差小于 150 个重采样点的参考并移出候选池，"
        "即严格小于 150 ms。先在 140 条记录汇总匹配数 TP、误报数 FP、漏检数 FN，再计算"
        " Se = TP/(TP+FN)、PPV = TP/(TP+FP)、F1 = 2TP/(2TP+FP+FN)。"
        "仅在匹配成功的点上计算时间误差，定义为参考减预测，正值表示预测偏早。"
        "样本标准差分母为 TP−1。区间边界指标和另一个实验的 V1 峰值命中率不能直接比较。", "",
        "从项目根目录运行以下命令。第二行适用于已保留同一次训练权重与历史 CSV 的情况。", "",
        "~~~powershell",
        "D:/Anaconda3/envs/pytorch/python.exe -B -X utf8 experiments/unet_eval.py",
        "D:/Anaconda3/envs/pytorch/python.exe -B -X utf8 experiments/unet_eval.py --eval-only",
        "~~~",
    ]
    (OUT / "unet_eval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:24]), flush=True)


def main(eval_only):
    OUT.mkdir(exist_ok=True)
    LOCAL.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    net, criterion, preprocess = load_source(SRC.resolve())
    x, y, ids, train_audit = dataset(DATA, preprocess)
    if eval_only:
        with HISTORY.open(encoding="utf-8", newline="") as f:
            history = [[float(v) for v in row] for row in list(csv.reader(f))[1:]]
    else:
        history = train(net, criterion(), device, x, y, ids)
    best = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    if not (best["epoch"] == int(min(history, key=lambda r: r[3])[0])
            and best["val_bce"] == history[best["epoch"] - 1][3]
            and sorted(best["fit"] + best["valid"] + best["reserve"]) == sorted(ids)):
        raise ValueError("Mismatched checkpoint, split or training history")
    model = net(in_channels=12, out_channels=4)
    model.load_state_dict(best.pop("state_dict"))
    paths = sorted((DATA.parent / "LUDB140").rglob("*.hea"), key=lambda p: int(p.stem))
    if len(paths) != 140 or len(set(ids + [p.stem for p in paths])) != 200:
        raise ValueError("Expected 60 + 140 unique LUDB records")
    targets, masked, whole, test_audit = infer(model.to(device), paths, preprocess, device)
    details = {"records": [p.stem for p in paths], "targets": targets, "masked": masked, "whole": whole}
    (LOCAL / "segments.json").write_text(json.dumps(details), encoding="utf-8")
    # For exact offline replay without a GPU. Only complete-window predictions
    # can inform the V1 extension. Expert-masked predictions are kept separate.
    (OUT / "unet_segments.json").write_text(json.dumps(details, separators=(",", ":")), encoding="utf-8")
    report(best, history, torch.cuda.get_device_name() if device == "cuda" else "CPU",
           train_audit + test_audit, scores(masked, targets), scores(whole, targets))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-only", action="store_true", help="Reuse saved weights and matching history")
    main(parser.parse_args().eval_only)
