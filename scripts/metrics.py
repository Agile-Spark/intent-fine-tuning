"""基于 scikit-learn 的指标计算与混淆矩阵绘图。"""

from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 无界面后端，仅保存图片
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

INVALID = "<invalid>"  # 用 ASCII：matplotlib 默认字体不含中文，会导致图中乱码和 Glyph 警告


def compute_metrics(y_true: list[str], y_pred: list[str]) -> dict:
    """y_pred 中不在真实标签集合内的输出统一记为 INVALID（作为一个额外的预测列）。"""
    labels = sorted(set(y_true))
    pred_norm = [p if p in labels else INVALID for p in y_pred]
    cols = labels + ([INVALID] if INVALID in pred_norm else [])
    total = len(y_true)

    p, r, f1, support = precision_recall_fscore_support(
        y_true, pred_norm, labels=labels, average=None, zero_division=0
    )
    macro = precision_recall_fscore_support(
        y_true, pred_norm, labels=labels, average="macro", zero_division=0
    )
    weighted = precision_recall_fscore_support(
        y_true, pred_norm, labels=labels, average="weighted", zero_division=0
    )
    # 行=真实标签, 列=预测（含 INVALID 列）
    cm = confusion_matrix(y_true, pred_norm, labels=cols)[: len(labels)]

    confusions = Counter((t, q) for t, q in zip(y_true, pred_norm) if t != q)
    return {
        "accuracy": sum(t == q for t, q in zip(y_true, pred_norm)) / total,
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "weighted_f1": float(weighted[2]),
        "invalid_rate": sum(q == INVALID for q in pred_norm) / total,
        "per_class": {
            lab: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, lab in enumerate(labels)
        },
        "labels": cols,
        "confusion_matrix": {
            t: {c: int(cm[i][j]) for j, c in enumerate(cols)} for i, t in enumerate(labels)
        },
        "top_confusions": [
            {"true": t, "pred": q, "count": n} for (t, q), n in confusions.most_common(10)
        ],
        "_report_text": classification_report(
            y_true, pred_norm, labels=labels, digits=4, zero_division=0
        ),
    }


def save_confusion_png(metrics: dict, path: Path, title: str = "") -> None:
    """左: 计数; 右: 按行(真实类别)归一化的召回率热力图。"""
    rows, cols = sorted(metrics["per_class"]), metrics["labels"]
    cm = np.array([[metrics["confusion_matrix"][t][c] for c in cols] for t in rows], dtype=float)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, axes = plt.subplots(1, 2, figsize=(7 + 1.1 * len(cols), 3.5 + 0.55 * len(rows)))
    for ax, data, name, fmt in ((axes[0], cm, "Counts", "{:.0f}"), (axes[1], norm, "Row-normalized (recall)", "{:.0%}")):
        ax.imshow(data, cmap="Blues", vmin=0, vmax=data.max() or 1)
        ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
        ax.set_yticks(range(len(rows)), rows)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(name)
        for i in range(len(rows)):
            for j in range(len(cols)):
                v = data[i, j]
                ax.text(j, i, fmt.format(v), ha="center", va="center",
                        color="white" if v > data.max() * 0.6 else "black", fontsize=8)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
