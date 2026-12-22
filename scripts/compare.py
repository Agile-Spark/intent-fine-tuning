"""对比 logs/runs/ 下的两次评估结果。

用法:
  uv run python scripts/compare.py --list              # 列出所有记录 (logs/results.csv)
  uv run python scripts/compare.py                     # 默认: 最新一次 base-labels(无则 base) vs 最新一次 lora
  uv run python scripts/compare.py A B                 # A、B 可为 run_id 或其前缀/子串（取最新匹配）
  uv run python scripts/compare.py A B --show 20       # 最多展示 20 条翻转样本
"""

import argparse
import csv
import json
from pathlib import Path

from common import ROOT

RUNS = ROOT / "logs" / "runs"
RESULTS = ROOT / "logs" / "results.csv"


def all_runs() -> list[Path]:
    return sorted(p for p in RUNS.glob("*") if (p / "metrics.json").exists()) if RUNS.exists() else []


def find_run(key: str) -> Path:
    matches = [p for p in all_runs() if key in p.name]
    if not matches:
        raise SystemExit(f"找不到匹配 {key!r} 的 run，可用 --list 查看")
    return matches[-1]


def latest_by_tag(*tags: str) -> Path | None:
    for tag in tags:
        runs = [p for p in all_runs() if json.loads((p / "metrics.json").read_text())["tag"] == tag]
        if runs:
            return runs[-1]
    return None


def load_run(path: Path):
    metrics = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
    preds = [json.loads(l) for l in (path / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if l]
    return metrics, preds


def fmt_delta(a: float, b: float, pct: bool = True) -> str:
    d = b - a
    return f"{d * 100:+.2f}pp" if pct else f"{d:+.4f}"


def list_runs() -> None:
    if not RESULTS.exists():
        raise SystemExit("还没有记录，请先运行 scripts/evaluate.py")
    with RESULTS.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print(f"{'run_id':<42}{'acc':>8}{'macro_f1':>10}{'invalid':>9}{'iters':>7}{'lr':>9}{'rank':>6}")
    for r in rows:
        print(
            f"{r['run_id']:<42}{float(r['accuracy']):>8.2%}{float(r['macro_f1']):>10.4f}"
            f"{float(r['invalid_rate']):>9.2%}{r['iters']:>7}{r['learning_rate']:>9}{r['lora_rank']:>6}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("a", nargs="?")
    parser.add_argument("b", nargs="?")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--show", type=int, default=10, help="展示的翻转样本条数")
    args = parser.parse_args()

    if args.list:
        return list_runs()

    if args.a and args.b:
        pa, pb = find_run(args.a), find_run(args.b)
    else:
        pa, pb = latest_by_tag("base-labels", "base"), latest_by_tag("lora")
        if not (pa and pb):
            raise SystemExit("需要至少一次基线和一次 lora 评估；或手动指定 A B")

    (ma, ra), (mb, rb) = load_run(pa), load_run(pb)
    print(f"A: {pa.name}\nB: {pb.name}\n")
    if (
        ma["n_samples"] != mb["n_samples"]
        or ma.get("test_file") != mb.get("test_file")
        or ma.get("test_sha") != mb.get("test_sha")
    ):
        print("[警告] 两次评估使用的测试集不一致(样本数/路径/内容哈希不同，可能是修订过标注)，对比可能不公平\n")

    print(f"{'指标':<14}{'A':>10}{'B':>10}{'Δ(B-A)':>12}")
    for key in ("accuracy", "macro_f1", "weighted_f1", "invalid_rate"):
        pct = key not in ("macro_f1", "weighted_f1")
        fa = f"{ma[key]:.2%}" if pct else f"{ma[key]:.4f}"
        fb = f"{mb[key]:.2%}" if pct else f"{mb[key]:.4f}"
        print(f"{key:<14}{fa:>10}{fb:>10}{fmt_delta(ma[key], mb[key], pct):>12}")
    print(f"{'avg_latency_s':<14}{ma['avg_latency_s']:>10}{mb['avg_latency_s']:>10}")

    print(f"\n{'各类 F1':<16}{'A':>9}{'B':>9}{'Δ':>10}")
    for lab in sorted(set(ma["per_class"]) | set(mb["per_class"])):
        fa = ma["per_class"].get(lab, {}).get("f1", 0.0)
        fb = mb["per_class"].get(lab, {}).get("f1", 0.0)
        print(f"{lab:<16}{fa:>9.2%}{fb:>9.2%}{fmt_delta(fa, fb):>10}")

    # 逐条样本翻转: 按 query 对齐
    by_q_a = {r["query"]: r for r in ra}
    fixed, regressed = [], []
    for r in rb:
        a = by_q_a.get(r["query"])
        if not a:
            continue
        if not a["correct"] and r["correct"]:
            fixed.append((r, a))
        elif a["correct"] and not r["correct"]:
            regressed.append((r, a))
    print(f"\nA→B 修复 {len(fixed)} 条，退化 {len(regressed)} 条")
    for title, items in (("退化样本 (A 对 → B 错)", regressed), ("仍可关注的修复样本 (A 错 → B 对)", fixed)):
        if items:
            print(f"\n--- {title} ---")
            for r, a in items[: args.show]:
                print(f"  {r['query']!r}\n    期望={r['expected']!r}  A={a['pred'][:30]!r}  B={r['pred'][:30]!r}")

    still_wrong = [r for r in rb if not r["correct"]]
    if still_wrong:
        print(f"\nB 中仍错误 {len(still_wrong)} 条，Top 混淆对:")
        for x in mb["top_confusions"][:5]:
            print(f"  {x['true']} -> {x['pred']}: {x['count']}")


if __name__ == "__main__":
    main()
