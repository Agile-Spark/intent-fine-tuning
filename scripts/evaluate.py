"""在 test.jsonl 上评估意图分类效果，并把每次评估完整记录到 logs/，便于后续对比。

用法:
  uv run python scripts/evaluate.py --no-adapter                # 基线 A: 基座模型（不知道标签名，通常接近 0%）
  uv run python scripts/evaluate.py --no-adapter --with-labels  # 基线 B: 基座模型 + prompt 里列出标签集合（更公平）
  uv run python scripts/evaluate.py --name r16-600it            # 微调后（基座 + adapters）

每次运行产物:
  logs/runs/<时间>_<tag>[_name]/metrics.json       整体 + 各类指标、混淆矩阵、top 混淆对
  logs/runs/<时间>_<tag>[_name]/predictions.jsonl  逐条预测（用于错误分析、run 间对比、导入 Argilla 复核）
  logs/runs/<时间>_<tag>[_name]/classification_report.txt  scikit-learn 分类报告
  logs/runs/<时间>_<tag>[_name]/confusion_matrix.png       混淆矩阵（计数 + 行归一化）
  logs/runs/<时间>_<tag>[_name]/config.yaml        当时的 lora.yaml 快照（+ adapter_config.json）
  logs/results.csv                                 每次运行追加一行汇总
对比: uv run python scripts/compare.py
"""

import argparse
import csv
import hashlib
import json
import shutil
import time
from datetime import datetime
from pathlib import Path

from common import (
    CONFIG,
    ROOT,
    build_prompt,
    load_config,
    parse_output,
    resolve_adapter,
    resolve_model,
)
from metrics import INVALID, compute_metrics, save_confusion_png
from mlx_lm import generate, load

DEFAULT_TEST = ROOT / "data" / "processed" / "test.jsonl"
LABELS_FILE = ROOT / "data" / "processed" / "labels.json"
LOGS = ROOT / "logs"


def print_report(m: dict) -> None:
    labels, cols = sorted(m["per_class"]), m["labels"]
    width = max(len(s) for s in cols + ["intent"]) + 2
    print(
        f"\naccuracy={m['accuracy']:.2%}  macro_f1={m['macro_f1']:.4f}  weighted_f1={m['weighted_f1']:.4f}  "
        f"invalid_rate={m['invalid_rate']:.2%}"
    )
    print("\n=== 各类指标 ===")
    print(f"{'intent':<{width}}{'precision':>10}{'recall':>10}{'f1':>10}{'support':>10}")
    for lab in labels:
        c = m["per_class"][lab]
        print(f"{lab:<{width}}{c['precision']:>10.2%}{c['recall']:>10.2%}{c['f1']:>10.2%}{c['support']:>10}")
    print("\n=== 混淆矩阵 (行=真实, 列=预测) ===")
    print(f"{'':<{width}}" + "".join(f"{c:>{width}}" for c in cols))
    for t in labels:
        print(f"{t:<{width}}" + "".join(f"{m['confusion_matrix'][t][c]:>{width}}" for c in cols))
    if m["top_confusions"]:
        print("\n=== Top 混淆对 ===")
        for x in m["top_confusions"][:5]:
            print(f"  {x['true']} -> {x['pred']}: {x['count']}")


def save_run(run_dir: Path, cfg_path: Path, adapter: str | None, records: list[dict], metrics: dict) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics = dict(metrics)
    report_text = metrics.pop("_report_text", "")
    (run_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "classification_report.txt").write_text(report_text, encoding="utf-8")  # sklearn
    save_confusion_png(metrics, run_dir / "confusion_matrix.png", title=metrics.get("run_id", ""))
    with (run_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    shutil.copy(cfg_path, run_dir / "config.yaml")
    if adapter and (Path(adapter) / "adapter_config.json").exists():
        shutil.copy(Path(adapter) / "adapter_config.json", run_dir / "adapter_config.json")


def append_results_csv(row: dict) -> None:
    path = LOGS / "results.csv"
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-adapter", action="store_true", help="评估未微调的基座模型")
    parser.add_argument("--with-labels", action="store_true", help="基线专用: 在 system prompt 中列出可选标签")
    parser.add_argument("--name", default="", help="本次运行的备注，会出现在目录名和 results.csv 中")
    parser.add_argument("--test-file", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--limit", type=int, default=None, help="只评估前 N 条(调试用，不记录)")
    args = parser.parse_args()
    if args.with_labels and not args.no_adapter:
        parser.error("--with-labels 仅用于基线(需配合 --no-adapter)；微调模型必须使用与训练一致的 prompt")

    cfg = load_config()
    adapter = None if args.no_adapter else resolve_adapter(cfg)
    if not args.no_adapter and adapter is None:
        raise SystemExit("未找到 adapters/adapters.safetensors，请先训练，或使用 --no-adapter 评估基座模型")
    model, tokenizer = load(resolve_model(cfg["model"]), adapter_path=adapter)
    prompt_labels = json.loads(LABELS_FILE.read_text(encoding="utf-8")) if args.with_labels else None

    samples = [
        json.loads(line)["messages"]
        for line in args.test_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit:
        samples = samples[: args.limit]
    if not samples:
        raise SystemExit(f"{args.test_file} 为空")

    records, y_true, y_pred = [], [], []
    start = time.perf_counter()
    for messages in samples:
        query, expected = messages[1]["content"], messages[2]["content"]
        raw = generate(model, tokenizer, prompt=build_prompt(tokenizer, query, prompt_labels), max_tokens=32)
        pred = parse_output(raw)
        y_true.append(expected)
        y_pred.append(pred)
        records.append({"query": query, "expected": expected, "pred": pred, "raw": raw, "correct": pred == expected})
        if pred != expected:
            print(f"[错误] {query!r}: 预测={pred!r} 期望={expected!r}")
    latency = (time.perf_counter() - start) / len(samples)

    metrics = compute_metrics(y_true, y_pred)
    print_report(metrics)

    tag = "base-labels" if args.with_labels else ("base" if args.no_adapter else "lora")
    now = datetime.now()
    run_id = f"{now:%Y%m%d-%H%M%S}_{tag}" + (f"_{args.name}" if args.name else "")
    metrics.update(
        run_id=run_id,
        tag=tag,
        name=args.name,
        timestamp=now.isoformat(timespec="seconds"),
        model=cfg["model"],
        adapter=bool(adapter),
        n_samples=len(samples),
        avg_latency_s=round(latency, 3),
        test_file=str(args.test_file.relative_to(ROOT)) if args.test_file.is_relative_to(ROOT) else str(args.test_file),
        test_sha=hashlib.sha1(args.test_file.read_bytes()).hexdigest()[:12],
    )

    if args.limit:
        print("\n[提示] 使用了 --limit，本次结果不写入 logs/")
        return

    lp = cfg.get("lora_parameters", {})
    row = {
        "run_id": run_id,
        "time": metrics["timestamp"],
        "tag": tag,
        "name": args.name,
        "model": cfg["model"],
        "n_test": len(samples),
        "test_sha": metrics["test_sha"],
        "accuracy": round(metrics["accuracy"], 4),
        "macro_f1": round(metrics["macro_f1"], 4),
        "weighted_f1": round(metrics["weighted_f1"], 4),
        "invalid_rate": round(metrics["invalid_rate"], 4),
        "avg_latency_s": metrics["avg_latency_s"],
        "iters": cfg.get("iters") if adapter else "",
        "learning_rate": cfg.get("learning_rate") if adapter else "",
        "batch_size": cfg.get("batch_size") if adapter else "",
        "num_layers": cfg.get("num_layers") if adapter else "",
        "lora_rank": lp.get("rank") if adapter else "",
        **{f"f1_{k}": round(v["f1"], 4) for k, v in sorted(metrics["per_class"].items())},
    }
    run_dir = LOGS / "runs" / run_id
    save_run(run_dir, CONFIG, adapter, records, metrics)
    append_results_csv(row)
    print(f"\n已记录: {run_dir.relative_to(ROOT)}/  和  logs/results.csv")
    print("对比: uv run python scripts/compare.py")


if __name__ == "__main__":
    main()
