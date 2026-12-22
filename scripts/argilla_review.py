"""用 Argilla 人工复核评估中的错误样本，并把修订结果回写到训练数据流程。

流程:
  1. 启动 Argilla:  docker compose -f configs/argilla/docker-compose.yaml up -d   (http://localhost:6900)
  2. 推送错误样本:  uv run python scripts/argilla_review.py push [--run <run_id 子串>]
  3. 浏览器打开 Argilla 复核(选择正确意图 / 标记 __drop__ 剔除 / 写备注)
  4. 拉取复核结果:  uv run python scripts/argilla_review.py pull
     -> 生成 data/raw/corrections.csv，prepare_data.py 会自动应用到 queries.csv 之上(不改动原文件)
  5. 重新生成数据 / 训练 / 评估 / 对比

环境变量: ARGILLA_API_URL(默认 http://localhost:6900)  ARGILLA_API_KEY(默认 argilla.apikey)
          ARGILLA_WORKSPACE(默认 default)
"""

import argparse
import csv
import hashlib
import json
import os
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path

from common import ROOT

RUNS = ROOT / "logs" / "runs"
LABELS_FILE = ROOT / "data" / "processed" / "labels.json"
CORRECTIONS = ROOT / "data" / "raw" / "corrections.csv"
DEFAULT_DATASET = "intent-error-review"
DROP_LABEL = "__drop__"  # 复核时选择该项 = 样本有歧义/无效，从数据集中剔除
QUESTION = "intent"
GUIDELINES = f"""\
## 任务
判断下面这条用户问题**应当归属的意图**。

- 「原标注」是当前数据集里的标签，「模型预测」是微调/基线模型的输出。
- 默认已预选「原标注」。若原标注正确（模型预测错了）→ 直接提交；若模型预测才对 / 都不对 → 改选正确意图。
- 问题本身有歧义、无法归类或质量差 → 选 `{DROP_LABEL}`，该样本会从数据集中剔除。
- 不确定时可在备注中说明；用 Discard 跳过的样本不会被回写。
"""


# ---------- 纯函数（便于离线测试） ----------

def record_id(query: str) -> str:
    return hashlib.md5(query.encode("utf-8")).hexdigest()


def build_items(predictions: list[dict], labels: list[str], run_id: str, source: str, only_errors: bool) -> list[dict]:
    items = []
    for p in predictions:
        if only_errors and p["correct"]:
            continue
        pred = p["pred"] if p["pred"] in labels else "<invalid>"
        items.append(
            {
                "id": record_id(p["query"]),
                "query": p["query"],
                "original": p["expected"],
                "pred": pred,
                "raw": p["raw"],
                "run_id": run_id,
                "source": source,
                "confusion": f"{p['expected']} -> {pred}",
            }
        )
    return items


def aggregate_reviews(reviews: list[dict]) -> tuple[list[dict], list[dict]]:
    """reviews: [{query, original, pred, run_id, responses:[{value,status,user,comment}]}]
    返回 (rows, conflicts)。仅 submitted 的回答参与；多人按多数票，平票记为冲突并跳过。"""
    rows, conflicts = [], []
    for r in reviews:
        votes = [x for x in r["responses"] if x["status"] == "submitted" and x["value"]]
        if not votes:
            continue
        counts = Counter(v["value"] for v in votes).most_common()
        if len(counts) > 1 and counts[0][1] == counts[1][1]:
            conflicts.append({"query": r["query"], "votes": dict(counts)})
            continue
        final = counts[0][0]
        if final == DROP_LABEL:
            action = "drop"
        elif final == r["original"]:
            action = "confirmed"
        else:
            action = "fixed"
        rows.append(
            {
                "query": r["query"],
                "original_intent": r["original"],
                "new_intent": "" if action == "drop" else final,
                "action": action,
                "model_pred": r["pred"],
                "run_id": r["run_id"],
                "n_reviewers": len(votes),
                "comment": " | ".join(c for c in (v.get("comment") for v in votes) if c),
            }
        )
    return rows, conflicts


# ---------- Argilla 交互 ----------

def get_client():
    import argilla as rg

    url = os.getenv("ARGILLA_API_URL", "http://localhost:6900")
    key = os.getenv("ARGILLA_API_KEY", "argilla.apikey")
    try:
        return rg.Argilla(api_url=url, api_key=key)
    except Exception as e:  # 连接失败给出明确提示
        raise SystemExit(
            f"无法连接 Argilla ({url}): {e}\n"
            "请先启动: docker compose -f configs/argilla/docker-compose.yaml up -d"
        )


def make_settings(labels: list[str], client):
    import argilla as rg

    return rg.Settings(
        guidelines=GUIDELINES,
        fields=[
            rg.TextField(name="query", title="用户问题", client=client),
            rg.TextField(name="context", title="标注 vs 模型预测", use_markdown=True, required=False, client=client),
        ],
        questions=[
            rg.LabelQuestion(name=QUESTION, title="该问题的正确意图是？", labels=labels + [DROP_LABEL], client=client),
            rg.TextQuestion(name="comment", title="备注（可选）", required=False, client=client),
        ],
        metadata=[
            rg.TermsMetadataProperty(name="original", title="原标注", client=client),
            rg.TermsMetadataProperty(name="predicted", title="模型预测", client=client),
            rg.TermsMetadataProperty(name="confusion", title="混淆对 (原标注 -> 预测)", client=client),
            rg.TermsMetadataProperty(name="run_id", title="评估 run", client=client),
            rg.TermsMetadataProperty(name="source", title="数据来源(test/train)", client=client),
        ],
    )


def make_records(items: list[dict]):
    import argilla as rg

    records = []
    for it in items:
        context = (
            f"**原标注**: `{it['original']}`\n\n**模型预测**: `{it['pred']}`\n\n"
            f"**模型原始输出**: {it['raw'].strip()[:200]!r}"
        )
        records.append(
            rg.Record(
                id=it["id"],
                fields={"query": it["query"], "context": context},
                metadata={
                    "original": it["original"],
                    "predicted": it["pred"],
                    "confusion": it["confusion"],
                    "run_id": it["run_id"],
                    "source": it["source"],
                },
                # 预选原标注，复核者只需修改有问题的样本
                suggestions=[rg.Suggestion(QUESTION, it["original"], agent="dataset-label")],
            )
        )
    return records


def pick_run(key: str | None) -> Path:
    runs = sorted(p for p in RUNS.glob("*") if (p / "predictions.jsonl").exists()) if RUNS.exists() else []
    if key:
        runs = [p for p in runs if key in p.name]
    else:
        runs = [p for p in runs if "_lora" in p.name] or runs
    if not runs:
        raise SystemExit("找不到可用的评估记录，请先运行 scripts/evaluate.py")
    return runs[-1]


def cmd_push(args) -> None:
    import argilla as rg

    run = pick_run(args.run)
    meta = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    preds = [json.loads(l) for l in (run / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if l]
    labels = json.loads(LABELS_FILE.read_text(encoding="utf-8"))
    source = Path(meta.get("test_file", "test")).stem
    items = build_items(preds, labels, run.name, source, only_errors=not args.all)
    if args.limit:
        items = items[: args.limit]
    if not items:
        raise SystemExit(f"{run.name} 没有需要复核的样本")

    client = get_client()
    workspace = os.getenv("ARGILLA_WORKSPACE", "default")
    dataset = client.datasets(args.dataset, workspace=workspace)
    if dataset is None:
        dataset = rg.Dataset(name=args.dataset, workspace=workspace, settings=make_settings(labels, client), client=client)
        dataset.create()
        print(f"已创建数据集 {workspace}/{args.dataset}")
    dataset.records.log(make_records(items))  # id 相同则更新，已有的复核结果不会丢
    print(f"已推送 {len(items)} 条样本 (来自 {run.name}, {'全部' if args.all else '仅错误'})")
    print(f"打开 {os.getenv('ARGILLA_API_URL', 'http://localhost:6900')} 进行复核 (默认账号 argilla / 12345678)")


def record_to_review(rec) -> dict:
    """把 Argilla Record 转成 aggregate_reviews 需要的结构。"""
    comments = {str(r.user_id): r.value for r in rec.responses["comment"]}
    return {
        "query": rec.fields["query"],
        "original": rec.metadata.get("original", ""),
        "pred": rec.metadata.get("predicted", ""),
        "run_id": rec.metadata.get("run_id", ""),
        "responses": [
            {
                "value": r.value,
                "status": getattr(r.status, "value", str(r.status)),
                "user": str(r.user_id),
                "comment": comments.get(str(r.user_id)),
            }
            for r in rec.responses[QUESTION]
        ],
    }


def cmd_pull(args) -> None:
    client = get_client()
    workspace = os.getenv("ARGILLA_WORKSPACE", "default")
    dataset = client.datasets(args.dataset, workspace=workspace)
    if dataset is None:
        raise SystemExit(f"找不到数据集 {workspace}/{args.dataset}，请先 push")

    reviews = [record_to_review(rec) for rec in dataset.records(with_responses=True)]
    total = len(reviews)

    rows, conflicts = aggregate_reviews(reviews)
    if not rows:
        raise SystemExit(f"共 {total} 条记录，但还没有已提交(submitted)的复核结果")

    if CORRECTIONS.exists():
        shutil.copy(CORRECTIONS, CORRECTIONS.with_suffix(f".{datetime.now():%Y%m%d-%H%M%S}.bak"))
    with CORRECTIONS.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    c = Counter(r["action"] for r in rows)
    print(f"共 {total} 条，已复核 {len(rows)} 条: 修正 {c['fixed']} / 确认原标注 {c['confirmed']} / 剔除 {c['drop']}")
    if conflicts:
        print(f"[警告] {len(conflicts)} 条多人意见平票，已跳过: {[x['query'][:20] for x in conflicts[:3]]}")
    print(f"已写入 {CORRECTIONS.relative_to(ROOT)}；重新运行 scripts/prepare_data.py 即可应用")
    if c["confirmed"]:
        print(f"提示: {c['confirmed']} 条为「原标注正确、模型预测错误」，属于真实的模型错误，应通过补数据/调参解决")


def cmd_status(args) -> None:
    client = get_client()
    workspace = os.getenv("ARGILLA_WORKSPACE", "default")
    dataset = client.datasets(args.dataset, workspace=workspace)
    if dataset is None:
        raise SystemExit(f"找不到数据集 {workspace}/{args.dataset}")
    print(dataset.progress(with_users_distribution=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name, fn, help_ in (("push", cmd_push, "推送评估错误样本"), ("pull", cmd_pull, "拉取复核结果"), ("status", cmd_status, "查看复核进度")):
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("--dataset", default=DEFAULT_DATASET)
        if name == "push":
            sp.add_argument("--run", help="评估 run_id 的子串；默认最新的 lora 评估")
            sp.add_argument("--all", action="store_true", help="推送全部样本而不仅是错误样本")
            sp.add_argument("--limit", type=int)
        sp.set_defaults(func=fn)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
