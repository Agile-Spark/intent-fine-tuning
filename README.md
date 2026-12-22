# Intent Fine-tuning

**English** | [简体中文](README.zh-CN.md)

LoRA fine-tuning of **Qwen3-1.7B** for intent classification on Apple Silicon, built on [mlx-lm](https://github.com/ml-explore/mlx-lm): input one sentence, output exactly one intent label.

[Goals & Expectations](#goals--expectations) · [Parameters](#parameters) · [Results](#results) · [Documentation](#documentation)

> **Setup, step-by-step training workflow and project layout:** [docs/guide.md](docs/guide.md)

| Test accuracy | Macro-F1 | Gain vs. zero-shot baseline | Latency | Adapter size |
|:---:|:---:|:---:|:---:|:---:|
| **100%** | **1.00** | **+59.6 pts** | **0.14 s** | **38 MB** |

> 100% on a largely template-generated test set is **not** a production accuracy estimate. See [How to read the 100%](#how-to-read-the-100-important-caveat).

---

## Goals & Expectations

### Goal

Route employee questions about company policies and processes (reimbursement, leave, approvals, ...) into 8 intents, so that each can be handled by a suitable strategy (e.g. retrieval vs. a direct reply). The classifier should be small, local and fast, and output a clean label: no free text, no reasoning trace.

| Intent | Meaning | Example query |
|---|---|---|
| `factual` | A specific fact or number | 公司病假的标准是什么？ |
| `policy` | Look up a rule / regulation | 公司关于数据权限的管理办法在哪里？ |
| `procedural` | Steps to get something done | 在OA系统里如何提交差旅申请？ |
| `summary` | Summarize / extract key points of documents | 提炼管理制度中关于培训的核心要求。 |
| `comparative` | Compare regions, versions, groups | 成都和苏州的差旅报销标准有什么区别？ |
| `multi_hop` | Several chained questions or conditions | 如果采购申请被拒绝，但业务已经发生，能否申诉或补充材料？ |
| `chitchat` | Greetings and small talk | 你好 |
| `out_of_scope` | Unrelated to the business | 帮我预测一下明天A股的走势 |

### Expectations

> The targets are proposed defaults. Adjust them to your requirements.

| # | Expectation | Target | Actual |
|:---:|---|---|---|
| 1 | Accuracy / macro-F1 on the test set | ≥ 0.90 | **1.00 / 1.00** (see [caveat](#how-to-read-the-100-important-caveat)) |
| 2 | Clearly beats the zero-shot baseline (base model + label list) | ≥ +30 pts accuracy | **+59.6 pts** (40.38% → 100%) |
| 3 | Output is always a valid label | invalid rate ≤ 1% | **0%** |
| 4 | Fast enough for interactive use on a laptop | ≤ 0.5 s / query | **0.143 s** |
| 5 | Small, swappable artifact | adapter ≤ 100 MB | **38 MB** |
| 6 | Generalizes to real, human-written queries | macro-F1 ≥ 0.85 | not evaluated yet (needs a new held-out set) |

---

## Parameters

### Model & training

| Category | Item | Value |
|---|---|---|
| Model | Base model | [Qwen3-1.7B](https://huggingface.co/mlx-community/Qwen3-1.7B-bf16) (bf16, 28 layers) |
| | Method | LoRA, rank 16, scale 20, dropout 0.05, last 16 layers |
| | Trainable parameters | 9.96M / 1720.6M (0.579%) |
| | Adapter size | 38 MB |
| Training | Loss | Label tokens only (`mask_prompt: true`) |
| | Optimizer / learning rate | Adam / 1e-4 |
| | Batch size / iterations | 4 / 600 (≈ 3 epochs of 800 samples) |
| | Max sequence length | 256 |
| | Eval / checkpoint interval | every 100 steps |
| | Seed | 42 |
| | Throughput | ≈ 100 tokens/s |

### Data & inference

| Category | Item | Value |
|---|---|---|
| Data | Source | `data/raw/queries.csv`, 1000 samples, 8 intents × 125 |
| | Split | train 800 / valid 96 / test 104 (from the CSV `split` column) |
| | Format | Chat messages: system prompt → user query → assistant label |
| | Note | Largely template-generated, see the [caveat](#how-to-read-the-100-important-caveat) |
| Inference | Decoding | Greedy, `max_tokens=32` |
| | Thinking | Disabled (`enable_thinking=False`) |
| | Scoring | Exact string match against the 8 labels, anything else is `<invalid>` |

### Environment

| Item | Version |
|---|---|
| Hardware | Apple Silicon Mac (arm64, 32 GB) |
| Python | 3.12 |
| Training / inference | mlx 0.33.0 · mlx-lm 0.32.2 · transformers 5.27.1 |
| Analysis / tracking | scikit-learn 1.10.0 · SwanLab 0.10.7 · Argilla 2.8.0 |

### Config reference (`configs/lora.yaml`)

| Parameter | Default | Description |
|---|---|---|
| `model` | `model/Qwen3-1.7B-bf16` | Local path or HF repo id |
| `batch_size` | 4 | Larger uses more memory |
| `iters` | 600 | Total training steps |
| `learning_rate` | 1e-4 | 1e-4 ~ 2e-4 is common for LoRA |
| `num_layers` | 16 | Number of layers with LoRA applied (28 in total, `-1` for all) |
| `max_seq_length` | 256 | Intent classification inputs are short |
| `mask_prompt` | true | Compute loss on the label part only |
| `lora_parameters.rank` | 16 | 8~16 is usually enough for classification |

---

## Results

> Qwen3-1.7B-bf16 + LoRA (rank 16, 16 layers, 600 iters, batch 4, lr 1e-4), evaluated on the 104-sample test set (13 per intent). All numbers come from `logs/results.csv`; every run is reproducible from `logs/runs/<run_id>/`.

### Inference pipeline

```text
query  →  build_prompt()  →  mlx_lm.generate  →  parse_output()  →  intent label
```

| Step | Where | What happens |
|:---:|---|---|
| 1. Build prompt | `scripts/common.py::build_prompt` | System prompt + user query rendered with Qwen3's chat template and `enable_thinking=False`, so the prompt already ends with an empty `<think></think>` block |
| 2. Generate | `mlx_lm.generate` | Base weights + `adapters/` (LoRA, 38 MB), greedy decoding, at most 32 new tokens (a label is 1-4 tokens) |
| 3. Parse | `scripts/common.py::parse_output` | Strip any leftover `<think>` block and whitespace; the string must equal one of the 8 labels exactly, otherwise it counts as `<invalid>` |

Average latency is about **0.14 s per query** (Apple Silicon, bf16).

The rendered prompt for the query "公司病假的标准是什么？":

```text
<|im_start|>system
你是一个意图分类器。根据用户输入，只输出对应的意图标签。<|im_end|>
<|im_start|>user
公司病假的标准是什么？<|im_end|>
<|im_start|>assistant
<think>

</think>

```

The three systems compared (same test set, same decoding):

| System | How it is prompted | Command |
|---|---|---|
| A. Base model | Prompt above; the model does not know the label names | `evaluate.py --no-adapter` |
| B. Base model + labels | Adds `可选标签: chitchat, comparative, ...` to the system prompt (zero-shot) | `evaluate.py --no-adapter --with-labels` |
| C. **LoRA fine-tuned** | Same prompt as A (labels are learned, not listed) | `evaluate.py --name r16-600it` |

### Training

![training curve](logs/train_curve.png)

- Validation loss: 10.054 (step 1) → 0.022 (step 100) → ~0.000 (step 200+). It is already near zero after 200 steps, so 600 iterations is more than needed.
- Regenerate the figure with `uv run python scripts/plot_training.py`. The interactive version is in the SwanLab dashboard (`scripts/dashboard.sh`).

### Comparison

| Metric | A. Base | B. Base + labels | C. LoRA |
|---|:---:|:---:|:---:|
| Accuracy | 0.00% | 40.38% | **100.00%** |
| Macro-F1 | 0.000 | 0.361 | **1.000** |
| Invalid-output rate | 100.00% | 0.00% | **0.00%** |
| Avg. latency / query | 0.197 s | 0.136 s | 0.143 s |

- **A is not a meaningful baseline.** The base model answers with free text ("合同审批", "未知") instead of a label, so everything is invalid. B is the fair baseline.
- **B → C: fixed 62 errors, regressed 0.** B's main failure mode is collapsing business questions into `out_of_scope` (recall 92%, precision only 21%) and never getting `policy`, `procedural` or `multi_hop` right.

**Per-class F1**

| Intent | A | B | C |
|---|:---:|:---:|:---:|
| `chitchat` | 0.00 | 1.00 | 1.00 |
| `comparative` | 0.00 | 0.60 | 1.00 |
| `factual` | 0.00 | 0.34 | 1.00 |
| `multi_hop` | 0.00 | 0.00 | 1.00 |
| `out_of_scope` | 0.00 | 0.34 | 1.00 |
| `policy` | 0.00 | 0.00 | 1.00 |
| `procedural` | 0.00 | 0.00 | 1.00 |
| `summary` | 0.00 | 0.60 | 1.00 |

**Confusion matrices** (rows = true, columns = predicted)

<table>
  <tr>
    <th align="center">B. Base + labels</th>
    <th align="center">C. LoRA</th>
  </tr>
  <tr>
    <td><img src="logs/runs/20261222-140333_base-labels_qwen3-1.7b-bf16/confusion_matrix.png" alt="Confusion matrix of B"></td>
    <td><img src="logs/runs/20261222-141742_lora_r16-600it/confusion_matrix.png" alt="Confusion matrix of C"></td>
  </tr>
</table>

### Sample-level comparison

From `predictions.jsonl` of the three runs.

| Query (test set) | Expected | A. Base (raw output) | B. Base + labels | C. LoRA |
|---|---|---|---|---|
| 线上申请和线下申请项目立项，哪种流程更简单（补充场景27） | `comparative` | 项目立项流程的复杂程度因具体情况而异… | `out_of_scope` | **`comparative`** |
| 第一次办理合同审批，能按步骤说明一下吗（补充场景59） | `procedural` | 合同审批 | `comparative` | **`procedural`** |
| 最新的发票制度有没有明确适用范围？ | `policy` | 发票制度的适用范围通常由国家税务总局… | `out_of_scope` | **`policy`** |
| 提炼管理制度中关于培训的核心要求。 | `summary` | 培训 | `factual` | **`summary`** |
| 病假最多可以申请几天？ | `factual` | 病假最多可以申请几天？ | `out_of_scope` | **`factual`** |
| 员工办理差旅申请后发生变更，应该先撤回还是直接修改？后续审批怎么走？ | `multi_hop` | 撤回 | `out_of_scope` | **`multi_hop`** |
| 解释一下健身的历史背景（补充场景22） | `out_of_scope` | 健身的历史背景（补充场景22） | `summary` | **`out_of_scope`** |

### Inference on unseen queries

Queries that appear in none of train / valid / test, run through the same code path as `app.py` (`uv run python app.py "<query>"`).

| Query | Predicted | Check |
|---|---|:---:|
| 怎么申请调休？ | `procedural` | ✅ |
| 请对比一下总部和分公司的请假流程 | `comparative` | ✅ |
| 你好呀，今天过得怎么样 | `chitchat` | ✅ |
| 帮我写一首关于春天的诗 | `out_of_scope` | ✅ |
| 今天北京的天气怎么样 | `out_of_scope` | ✅ |
| 出差住宿的报销标准是多少 | `factual` | ✅ |
| 总结一下这份差旅管理办法的要点 | `summary` | ✅ |
| 公司对加班餐补有什么规定 | `policy` | ✅ |
| 新员工入职第一天需要办哪些手续？找谁办？办完后怎么领电脑？ | `procedural` | ⚠️ arguably `multi_hop` (three chained questions) |

### How to read the 100% (important caveat)

The data set is largely template-generated (many queries differ only by a "（补充场景N）" suffix), so the test set overlaps heavily with the training set.

| Check | Result |
|---|---|
| Test queries that exactly duplicate a training query | 0 / 104 |
| Test queries that duplicate a training query once the "（补充场景N）" suffix is removed | **78 / 104** (valid: 74 / 96) |
| Distinct training queries after normalization | 431 / 800 |
| Accuracy on the 26 test queries with no near-duplicate in training | C: **26 / 26**, B: 7 / 26 |

The 26 / 26 is encouraging, but 26 samples is small. Validation loss reaching 0.000 within 200 steps points the same way: the task, as currently constructed, is easy for the model.

Treat 100% as "learns this label scheme well", **not** as a production accuracy estimate. Before relying on it:

1. Build a held-out set of **real, human-written queries** (not from the same templates) and evaluate on it with `evaluate.py --test-file ...`.
2. De-duplicate near-duplicates across splits in `prepare_data.py`.
3. Use Argilla to audit labels (`argilla_review.py`), especially ambiguous multi-intent queries like the last row of the table above.

---

## Documentation

- [Setup & training guide](docs/guide.md): project layout, environment, data preparation, baselines, training, evaluation, comparison, Argilla review, inference, deployment.
- Records: [`logs/results.csv`](logs/results.csv) (one row per evaluation) and `logs/runs/<run_id>/` (metrics, confusion matrix, per-sample predictions).

## License

[MIT](LICENSE)
