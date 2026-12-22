# Intent Fine-tuning

[English](README.md) | **简体中文**

基于 [mlx-lm](https://github.com/ml-explore/mlx-lm) 在 Apple Silicon 上对 **Qwen3-1.7B** 做 **LoRA** 微调，用于意图分类（输入一句话，输出一个意图标签）。

## 项目结构

```
├── configs/
│   ├── lora.yaml            # 训练配置（模型、LoRA、超参）
│   └── argilla/docker-compose.yaml  # 本地 Argilla 服务
├── data/
│   ├── raw/queries.csv      # 原始数据（query,intent，可选 split 列）
│   ├── raw/corrections.csv  # Argilla 复核结果（自动生成，prepare_data 会应用）
│   └── processed/           # prepare_data.py 生成: train/valid/test.jsonl, labels.json
├── scripts/
│   ├── common.py            # 共用: system prompt、关闭 thinking 的 prompt 构造、输出解析
│   ├── prepare_data.py      # 清洗 + 划分 + 转 chat 格式
│   ├── metrics.py           # 基于 scikit-learn 的指标计算 + 混淆矩阵绘图
│   ├── evaluate.py          # 评估并完整记录（指标 / 混淆矩阵图 / 逐条预测）
│   ├── compare.py           # 对比任意两次评估
│   └── argilla_review.py    # Argilla 人工复核: push 错误样本 / pull 修订结果
├── model/                   # 本地基座模型（不入库）
├── adapters/                # LoRA 适配器权重（不入库）
├── logs/                    # train.log（不入库）、runs/ 与 results.csv（评估记录，入库）
└── app.py                   # 推理 demo
```

## 环境准备

依赖用 [uv](https://docs.astral.sh/uv/) 管理，Python 3.12。

```bash
uv sync
```

下载基座模型到本地（约 3.2GB）：

```bash
uv run hf download mlx-community/Qwen3-1.7B-bf16 --local-dir model/Qwen3-1.7B-bf16
```

> 内存紧张可改用 4bit 版本 `mlx-community/Qwen3-1.7B-4bit`（相当于 QLoRA），并同步修改 `configs/lora.yaml` 里的 `model`。

## 训练步骤

所有命令都在项目根目录执行。

### 1. 准备数据

在 `data/raw/queries.csv` 中放入数据，至少包含 `query`、`intent` 两列（需要表头），其余列会被忽略：

```csv
query,intent,split
公司培训的标准是什么？,factual,train
请概括实施细则的主要内容,summary,validation
帮我分析旅行的市场行情,out_of_scope,test
```

- `split` 列可选，取值 `train` / `validation`(或 `valid`) / `test`。**所有行都有合法 split 时按该列划分**；否则按意图分层随机划分 8:1:1。
- 当前数据共 8 个意图：`summary` `factual` `out_of_scope` `chitchat` `procedural` `comparative` `policy` `multi_hop`。
- 标签使用简短固定的英文 token，更容易稳定输出；建议保留 `out_of_scope` / `other` 这类兜底类。
- 每个意图至少 50~100 条；`train` / `valid` 条数必须 ≥ `batch_size`，否则训练会报错。

生成训练数据：

```bash
uv run python scripts/prepare_data.py
```

脚本会：去空行、去重、剔除「同一 query 多个标签」的冲突样本，生成 `train/valid/test.jsonl` 和 `labels.json`，并输出各类样本数（过少会给出警告）。

### 2. 评估基线（建议先做，作为对比参照）

```bash
# 基线 A: 基座模型，不告知标签集合。它不知道标签名，通常接近 0%，仅作参考
uv run python scripts/evaluate.py --no-adapter --name qwen3-1.7b-bf16

# 基线 B（更公平）: 基座模型 + system prompt 里列出标签集合，相当于 zero-shot
uv run python scripts/evaluate.py --no-adapter --with-labels --name qwen3-1.7b-bf16
```

### 3. 开始训练

```bash
mkdir -p logs
uv run mlx_lm.lora --config configs/lora.yaml 2>&1 | tee logs/train.log
```

- 适配器保存到 `adapters/`（`adapters.safetensors` 为最终权重，另有每 100 步的 checkpoint）。
- 关注 `Val loss`：train loss 持续下降而 val loss 回升说明过拟合，应减少 `iters` 或补充数据。
- 临时覆盖参数无需改文件，例如：`--iters 1000 --batch-size 8 --learning-rate 5e-5`。
- 内存不足：把 `grad_checkpoint` 设为 `true`、减小 `batch_size` 或 `num_layers`。
- 想看训练曲线（loss、吞吐、显存）可接入 [SwanLab](https://docs.swanlab.cn/en/guide_cloud/integration/integration-mlx-lm.html)（支持本地离线看板）或 W&B：
  `uv add swanlab` 后追加 `--report-to swanlab --project-name intent-ft`（mlx-lm 原生支持，无需改代码）。
- 加上 `--test` 可在训练后额外算 test loss / perplexity（`--adapter-path ""` 则测基座），仅反映拟合程度，**以分类指标为准**。

`iters` 的估算：`训练集条数 / batch_size × epoch 数`（通常 2~3 个 epoch），数据量变化后请相应调整。

### 4. 评估微调效果并记录

```bash
uv run python scripts/evaluate.py --name r16-600it   # --name 写本次实验的关键差异，便于区分
```

控制台输出准确率、macro/weighted-F1、各类 P/R/F1、混淆矩阵和错误样本（指标均由 scikit-learn 计算）。**每次评估都会自动记录**（目录名带时间戳，不会覆盖）：

| 产物 | 内容 |
|---|---|
| `logs/results.csv` | 每次运行一行：accuracy、macro-F1、invalid_rate、延迟、iters/lr/batch/rank、各类 F1 |
| `logs/runs/<run_id>/metrics.json` | 完整指标、混淆矩阵、top 混淆对 |
| `logs/runs/<run_id>/classification_report.txt` | scikit-learn `classification_report` |
| `logs/runs/<run_id>/confusion_matrix.png` | 混淆矩阵图（计数 + 按行归一化的召回率） |
| `logs/runs/<run_id>/predictions.jsonl` | 逐条 query / 期望 / 预测 / 原始输出，用于错误分析 |
| `logs/runs/<run_id>/config.yaml` | 当时的 `lora.yaml` 快照（含 `adapter_config.json`） |

> `--limit N` 仅用于调试，不会写入记录。

### 5. 对比实验

```bash
uv run python scripts/compare.py --list      # 列出全部记录
uv run python scripts/compare.py             # 默认: 最新基线 vs 最新 lora
uv run python scripts/compare.py A B         # A、B 为 run_id 的任意子串，取最新匹配
```

输出指标差值、各类 F1 差值，以及**逐条翻转**样本（A 对 B 错的退化样本、A 错 B 对的修复样本）和 B 中 top 混淆对。

分析微调结果时建议关注：

- **macro-F1 与各类 F1**，而不只是 accuracy，类别不均衡或某类整体崩掉时更容易暴露问题。
- **invalid_rate**：输出不在标签集合内的比例，微调后应接近 0。
- **混淆矩阵 / top 混淆对**：错误通常集中在语义相近的意图（如 `factual` vs `policy`、`procedural` vs `multi_hop`），这类往往需要补数据或修正标注，而不是调超参。
- **退化样本**：对比不同超参/数据版本时，看哪些原本对的样本变错了。
- 每次改数据后要重新跑基线，保证对比用的是同一份 `test.jsonl`（`compare.py` 会检查样本数和测试集路径）。

### 6. 人工复核错误样本（Argilla）

模型「错」不一定是模型的问题，也可能是标注有噪声（社区同类项目的剩余错误大多属于此类）。用 [Argilla](https://docs.argilla.io) 复核错误样本，把修订结果回写到数据流程中。

```bash
# 1) 启动 Argilla (需要 Docker；首次会拉取 ES/Postgres/Redis 镜像，约 2GB)
docker compose -f configs/argilla/docker-compose.yaml up -d
#    打开 http://localhost:6900   账号 argilla / 12345678

# 2) 把某次评估的错误样本推送过去（默认取最新的 lora 评估；--run 可指定，--all 推全部）
uv run python scripts/argilla_review.py push --run r16-600it

# 3) 在浏览器里逐条复核:
#    - 已预选「原标注」；原标注正确(模型错了) → 直接 Submit
#    - 模型预测才对 / 都不对 → 改选正确意图再 Submit
#    - 问题有歧义、无法归类 → 选 __drop__（会从数据集中剔除）
#    - 可按 original / predicted / confusion 等元数据过滤，集中处理某个混淆对（如 factual -> policy）

# 4) 拉取已提交的复核结果 → data/raw/corrections.csv
uv run python scripts/argilla_review.py pull
uv run python scripts/argilla_review.py status          # 查看复核进度

# 5) 重新生成数据（自动应用 corrections.csv，不改动原始 queries.csv）
uv run python scripts/prepare_data.py
```

`corrections.csv` 的 `action` 含义：

| action | 含义 | 后续动作 |
|---|---|---|
| `fixed` | 原标注错误，已修正 | 自动改写标签 |
| `drop` | 样本有歧义/无效 | 自动剔除 |
| `confirmed` | 原标注正确，是**真实的模型错误** | 不改数据；靠补数据 / 调参解决 |

注意：

- 修订的是测试集标注时，**测试集内容会变化**。之后请重新跑基线和微调评估；`compare.py` 通过 `test_sha` 检测到两次评估的测试集不一致会给出警告。
- 想排查**训练集**里的标注噪声：`uv run python scripts/evaluate.py --test-file data/processed/train.jsonl --name train-audit`，再对该 run 执行 `argilla_review.py push --run train-audit`（模型在训练集上仍判错的样本多半是标注问题）。
- 多人复核按多数票，平票的样本会被跳过并提示；用 Discard 跳过的样本不会被回写。
- 服务地址/密钥可用环境变量覆盖：`ARGILLA_API_URL`、`ARGILLA_API_KEY`、`ARGILLA_WORKSPACE`。
- 停止服务：`docker compose -f configs/argilla/docker-compose.yaml stop`；彻底清除数据：`down -v`。

### 7. 推理 demo

```bash
uv run python app.py "我的订单到哪了"   # 单次识别
uv run python app.py                    # 交互模式
uv run python app.py --no-adapter       # 对比未微调模型
```

### 8. 合并适配器（可选，用于部署）

将 LoRA 适配器合并回基座，得到独立完整模型：

```bash
uv run mlx_lm.fuse \
  --model model/Qwen3-1.7B-bf16 \
  --adapter-path adapters \
  --save-path model/Qwen3-1.7B-intent-fused
```

## Qwen3 的 thinking 模式

Qwen3 默认会先输出 `<think>...</think>`。本项目的处理方式：

- 推理/评估时 `apply_chat_template(..., enable_thinking=False)`，prompt 以空的 `<think></think>` 结尾，模型直接输出标签。
- 训练时 mlx-lm 使用 Qwen3 自带模板，最后一条 assistant 会自动带上空 think 块，与推理格式一致。
- `parse_output()` 会再去掉可能残留的 `<think>` 内容，保证标签可直接比对。

## 配置说明（`configs/lora.yaml`）

| 参数 | 默认值 | 说明 |
|---|---|---|
| `model` | `model/Qwen3-1.7B-bf16` | 本地路径或 HF repo id |
| `batch_size` | 4 | 越大越占内存 |
| `iters` | 600 | 总训练步数 |
| `learning_rate` | 1e-4 | LoRA 常用 1e-4 ~ 2e-4 |
| `num_layers` | 16 | 应用 LoRA 的层数（共 28 层，`-1` 为全部） |
| `max_seq_length` | 256 | 意图分类输入很短 |
| `mask_prompt` | true | 只对标签部分计算 loss |
| `lora_parameters.rank` | 16 | 分类任务 8~16 通常足够 |

## License

[MIT](LICENSE)
