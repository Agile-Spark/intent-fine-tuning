"""将 data/raw/queries.csv 转换为 mlx-lm 所需的 chat 格式 jsonl（按意图分层划分）。

CSV 需包含列: query, intent
用法: uv run python scripts/prepare_data.py [--input ...] [--output-dir ...]
"""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from common import ROOT, SYSTEM_PROMPT, load_config

SEED = 42
TRAIN_RATIO, VALID_RATIO = 0.8, 0.1  # 其余为 test
MIN_PER_CLASS = 10  # 低于该数量给出警告


def to_example(query: str, intent: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": query},
            {"role": "assistant", "content": intent},
        ]
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


CORRECTIONS = ROOT / "data" / "raw" / "corrections.csv"


def apply_corrections(pairs, path: Path = CORRECTIONS):
    """应用 Argilla 复核结果(argilla_review.py pull 生成)：action=fixed 改标签，drop 剔除。
    不修改原始 queries.csv，删除 corrections.csv 即可还原。"""
    if not path.exists():
        return pairs
    with path.open(encoding="utf-8-sig") as f:
        fixes = {r["query"].strip(): r for r in csv.DictReader(f)}
    known = {i for _, i, _ in pairs}
    out, n_fixed, n_drop = [], 0, 0
    for q, i, s in pairs:
        c = fixes.get(q)
        if c and c["action"] == "drop":
            n_drop += 1
            continue
        if c and c["action"] == "fixed" and c["new_intent"]:
            if c["new_intent"] not in known:
                print(f"[警告] 修订后的标签 {c['new_intent']!r} 不在原有标签集合中: {q[:30]!r}")
            i, n_fixed = c["new_intent"], n_fixed + 1
        out.append((q, i, s))
    print(f"应用人工复核 {path.name}: 修正标签 {n_fixed} 条, 剔除 {n_drop} 条")
    return out


def read_pairs(path: Path) -> list[tuple[str, str]]:
    """读取并清洗数据: 去空行、去完全重复、剔除同一 query 对应多个标签的冲突样本。"""
    with path.open(encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {"query", "intent"} <= set(reader.fieldnames):
            raise SystemExit(f"{path} 需要包含 query,intent 两列")
        pairs = [
            (
                (r["query"] or "").strip(),
                (r["intent"] or "").strip(),
                (r.get("split") or "").strip().lower(),
            )
            for r in reader
        ]
    pairs = [(q, i, s) for q, i, s in pairs if q and i]
    pairs = apply_corrections(pairs)

    labels_by_query = defaultdict(set)
    for q, i, _ in pairs:
        labels_by_query[q].add(i)
    conflicts = {q for q, labels in labels_by_query.items() if len(labels) > 1}
    if conflicts:
        print(f"[警告] {len(conflicts)} 条 query 对应多个标签，已剔除: {sorted(conflicts)[:5]} ...")

    seen, cleaned = set(), []
    for q, i, s in pairs:
        if q in conflicts or (q, i) in seen:
            continue
        seen.add((q, i))
        cleaned.append((q, i, s))
    if (dup := len(pairs) - len(conflicts) - len(cleaned)) > 0:
        print(f"[提示] 去除重复样本约 {dup} 条")
    return cleaned


SPLIT_ALIASES = {"train": "train", "valid": "valid", "validation": "valid", "dev": "valid", "test": "test"}


def split_by_column(pairs):
    """CSV 带有合法的 split 列时直接使用；否则返回 None。"""
    if not all(s in SPLIT_ALIASES for _, _, s in pairs):
        return None
    out = {"train": [], "valid": [], "test": []}
    for q, i, s in pairs:
        out[SPLIT_ALIASES[s]].append((q, i))
    return out["train"], out["valid"], out["test"]


def stratified_split(pairs, rng):
    by_intent = defaultdict(list)
    for q, i in pairs:
        by_intent[i].append((q, i))

    train, valid, test = [], [], []
    for intent, items in sorted(by_intent.items()):
        rng.shuffle(items)
        n = len(items)
        n_valid = max(1, round(n * VALID_RATIO)) if n >= 3 else 0
        n_test = max(1, round(n * (1 - TRAIN_RATIO - VALID_RATIO))) if n >= 3 else 0
        n_train = n - n_valid - n_test
        train += items[:n_train]
        valid += items[n_train : n_train + n_valid]
        test += items[n_train + n_valid :]
    for split in (train, valid, test):
        rng.shuffle(split)
    return train, valid, test


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "raw" / "queries.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "processed")
    args = parser.parse_args()

    pairs = read_pairs(args.input)
    if not pairs:
        raise SystemExit(f"{args.input} 中没有有效数据")

    counts = Counter(i for _, i, _ in pairs)
    small = {k: v for k, v in counts.items() if v < MIN_PER_CLASS}
    if small:
        print(f"[警告] 以下意图样本数少于 {MIN_PER_CLASS}，效果可能较差: {small}")

    by_column = split_by_column(pairs)
    if by_column:
        print("使用 CSV 中的 split 列划分数据 (train/validation/test)")
        train, valid, test = by_column
        rng = random.Random(SEED)
        for split in (train, valid, test):
            rng.shuffle(split)
    else:
        print("CSV 无有效 split 列，按意图分层随机划分 8:1:1")
        train, valid, test = stratified_split([(q, i) for q, i, _ in pairs], random.Random(SEED))

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    for name, split in (("train", train), ("valid", valid), ("test", test)):
        write_jsonl(out / f"{name}.jsonl", [to_example(q, i) for q, i in split])
    (out / "labels.json").write_text(
        json.dumps(sorted(counts), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"total={len(pairs)} train={len(train)} valid={len(valid)} test={len(test)}")
    batch_size = load_config().get("batch_size", 4)
    if len(valid) < batch_size or len(train) < batch_size:
        print(f"[警告] train/valid 条数需 >= batch_size({batch_size})，否则 mlx_lm.lora 会报错，请补充数据或调小 batch_size")
    print("意图分布:", dict(sorted(counts.items(), key=lambda kv: -kv[1])))


if __name__ == "__main__":
    main()
