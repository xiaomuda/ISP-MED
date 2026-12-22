"""Recheck eight epochs on the LUDB60 split, with a separate BN diagnosis."""
from copy import deepcopy
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from unet_smoke import ROOT, SRC, DATA, REV, load_source, dataset


@torch.no_grad()
def evaluate(model, signals, targets, criterion, device):
    model.eval()
    logits = torch.cat([model(s.to(device)).cpu() for s in signals.split(1)])
    if logits.shape != targets.shape or not torch.isfinite(logits).all():
        raise ValueError("Invalid validation predictions")
    # Threshold each foreground channel independently (sigmoid > 0.5).
    mask, label = logits[:, :3] > 0, targets[:, :3].bool()
    tp = (mask & label).sum((0, 2))
    size = mask.sum((0, 2)) + label.sum((0, 2))
    if (size == 0).any():
        raise ValueError("Undefined Dice for an empty channel")
    return criterion(logits, targets).item(), *(2 * tp / size).tolist()


@torch.no_grad()
def recalibrated(model, signals, device):
    # Fresh running statistics at fixed first-epoch weights. No held-out signals,
    # no optimizer steps, and no shuffled loader that could affect later epochs.
    backup = deepcopy(model).eval()
    layers = [m for m in backup.modules() if isinstance(m, torch.nn.BatchNorm1d)]
    if not layers:
        raise ValueError("Missing batch normalization")
    for bn in layers:
        bn.reset_running_stats()
        bn.momentum = None  # cumulative average over equal-size batches
        bn.train()
    for batch in signals.split(2):
        backup(batch.to(device))
    assert all(torch.equal(p, q) for p, q in zip(model.parameters(), backup.parameters()))
    assert all(bn.num_batches_tracked.item() == len(signals) // 2 for bn in layers)
    return backup.eval()


def run():
    net, loss, preprocess = load_source(SRC.resolve())
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    x, y, ids, audit = dataset(DATA, preprocess)
    perm = np.random.RandomState(42).permutation(len(ids))
    train = perm[12:]
    val = perm[:12][np.random.RandomState(42).permutation(12)[6:]]
    assert len(train) == 48 and len(val) == 6 and not set(train).intersection(val)
    loader = DataLoader(TensorDataset(x[train], y[train]), batch_size=2, shuffle=True)
    model = net(in_channels=12, out_channels=4).to(device)
    criterion = loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    history = []
    for epoch in range(1, 9):
        model.train()
        losses = []
        for signals, masks in loader:
            optimizer.zero_grad(set_to_none=True)
            objective = criterion(model(signals.to(device)), masks.to(device))
            if not torch.isfinite(objective):
                raise ValueError("Non-finite loss")
            objective.backward()
            optimizer.step()
            losses.append(objective.item())
        metrics = evaluate(model, x[val], y[val], criterion, device)
        history.append((np.mean(losses), *metrics))
        print(epoch, *[f"{v:.5f}" for v in history[-1]], flush=True)
        if epoch == 1:
            with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device == "cuda" else []):
                copy_model = recalibrated(model, x[train], device)
                calibrated = evaluate(copy_model, x[val], y[val], criterion, device)
                del copy_model
            print("Epoch 1, BN diagnostic", calibrated, flush=True)
    hw = torch.cuda.get_device_name() if device == "cuda" else "CPU"
    return history, calibrated, [ids[i] for i in val], hw, audit


def report(history, calibrated, ids, hw, audit):
    first = history[0][1]
    final = history[-1][1]
    bn_loss, p, qrs, t = calibrated
    lines = [
        "# ISP-MED 一维 U-Net 的八轮训练与首轮诊断", "",
        f"原始训练路径的首轮验证损失为 {first:.5f}，第 8 轮为 {final:.5f}。"
        f"第 8 轮验证集的 P 波、QRS 波群和 T 波分割 Dice 分别为 "
        + "、".join(f"{v:.2%}" for v in history[-1][2:]) + "。", "",
        "## 原始训练路径", "",
        "| 轮次 | 训练 BCE | 验证 BCE | P Dice | QRS Dice | T Dice |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for i, (tr, va, a, b, c) in enumerate(history, 1):
        lines.append(f"| {i} | {tr:.5f} | {va:.5f} | {a:.2%} | {b:.2%} | {c:.2%} |")
    lines += [
        "", "BCE 是 P、QRS、T 和背景四个通道的平均二元交叉熵，越小越好。训练 BCE 是每轮 24 个批次更新前的平均值，"
        "验证 BCE 使用该轮结束时的模型。每个前景通道按概率大于 0.5 判为阳性，"
        "汇总六条验证记录的全部采样点，逐类计算 Dice = 2TP / (2TP + FP + FN)。"
        "Dice 越高代表区间重叠越多，不能由此推断峰值时间误差。", "",
        "## 首轮批归一化诊断", "",
        "复制第 1 轮结束时的模型，冻结所有权重，仅在副本中重置批归一化层的运行均值与方差。"
        "用同一批 48 条训练信号按每批 2 条重新累计统计量，校准过程未读取验证信号或标签。"
        "随后对同样的 6 条验证记录执行推理。副本结果没有参与后续训练。", "",
        f"仅更新这些统计量后，验证 BCE 由 {first:.5f} 变为 {bn_loss:.5f}，"
        f"P、QRS、T 的 Dice 分别为 {p:.2%}、{qrs:.2%}、{t:.2%}。"
        + ("这表明首轮验证损失偏高有一部分可归因于批归一化统计量与此时的权重不匹配。"
           if bn_loss < first else "本次校准未能降低首轮验证损失。")
        + "单次运行无法判断其他批量大小或患者群体是否也会出现相同现象。", "",
        "## 数据与复算", "",
        f"- 使用 {hw}，PyTorch {torch.__version__}，Adam 学习率 0.003，批量大小 2，随机种子 42。"
        "共更新 192 次，未按验证结果选轮次。",
        f"- 复用[单轮检查](unet_smoke.md)的 [ISP-MED 源码](https://github.com/AvetisyanAram/ISP-MED/tree/{REV}/delineation_code)校验、"
        "本地 LUDB60 读取与划分。48 条训练、6 条验证、6 条保留，未使用 LUDB140。验证记录为 "
        + "、".join(ids) + "。",
        "- 输入为 12 导联，监督来自 II 导联。保留按三项分组和标注首尾之外置零的离线设置。"
        + "".join(f"记录 {i} 按三项分组取 {n} 段，逐项扫描取 {m} 段。" for i, n, m in audit)
        + "该实验没有复现整篇论文的后处理或边界测评，也未保存权重。",
        "", "在课程项目根目录执行以下命令。", "", "~~~powershell",
        "D:/Anaconda3/envs/pytorch/python.exe -B -X utf8 experiments/unet_curve.py", "~~~",
    ]
    out = ROOT / "results" / "unet_curve.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    report(*run())
