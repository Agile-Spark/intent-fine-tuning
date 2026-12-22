"""从 logs/train.log 解析训练/验证损失并绘制曲线 -> logs/train_curve.png（SwanLab 看板之外的静态快照，可放进 README）。

用法: uv run python scripts/plot_training.py [--log logs/train.log] [--out logs/train_curve.png]
"""

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import ROOT  # noqa: E402

ANSI = re.compile(r"\x1b\[[0-9;]*m")
TRAIN = re.compile(r"^\s*(\d+)\s+([\d.]+)\s*[▲▼]?\s+(\d+)\s+([\d.]+)k")
VAL = re.compile(r"^\s*(\d+)\s+val\s+([\d.]+)\s+([\d.]+)s")


def parse(path: Path):
    train, val = [], {}
    for line in ANSI.sub("", path.read_text(encoding="utf-8", errors="ignore")).splitlines():
        if m := VAL.match(line):
            val[int(m[1])] = float(m[2])  # 同一步可能打印两次，取最后一次
        elif m := TRAIN.match(line):
            train.append((int(m[1]), float(m[2]), int(m[3])))
    return train, sorted(val.items())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, default=ROOT / "logs" / "train.log")
    parser.add_argument("--out", type=Path, default=ROOT / "logs" / "train_curve.png")
    args = parser.parse_args()

    train, val = parse(args.log)
    if not train:
        raise SystemExit(f"{args.log} 中没有解析到训练记录")

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot([t[0] for t in train], [t[1] for t in train], label="train loss", lw=1.5)
    ax[0].plot([v[0] for v in val], [v[1] for v in val], "o-", label="val loss", lw=1.5)
    ax[0].set(xlabel="iteration", ylabel="loss", title="Loss (linear)")
    ax[0].legend()
    ax[1].semilogy([t[0] for t in train], [max(t[1], 1e-4) for t in train], label="train loss", lw=1.5)
    ax[1].semilogy([v[0] for v in val], [max(v[1], 1e-4) for v in val], "o-", label="val loss", lw=1.5)
    ax[1].set(xlabel="iteration", title="Loss (log scale, floor 1e-4)")
    ax[1].legend()
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.out, dpi=140)
    print(f"train points={len(train)} val points={len(val)} avg tok/s={sum(t[2] for t in train) / len(train):.0f} -> {args.out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
