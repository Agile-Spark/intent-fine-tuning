# Intent Fine-tuning

[English](README.md) | **简体中文**

基于 [mlx-lm](https://github.com/ml-explore/mlx-lm) 在 Apple Silicon 上对 **Qwen3-1.7B** 做 **LoRA** 微调，用于意图分类：输入一句话，只输出一个意图标签。

[目标与期望](#目标与期望) · [参数信息](#参数信息) · [实验结果](#实验结果) · [文档](#文档)

> **环境准备、分步训练流程和项目结构：** [docs/guide.zh-CN.md](docs/guide.zh-CN.md)

| 测试集 Accuracy | Macro-F1 | 相对 zero-shot 基线提升 | 延迟 | 适配器大小 |
|:---:|:---:|:---:|:---:|:---:|
| **100%** | **1.00** | **+59.6 个百分点** | **0.14 秒** | **38 MB** |

> 在大量由模板生成的测试集上得到 100%，**不能**当作线上准确率。见[如何看待这个 100%](#如何看待这个-100重要说明)。

---

## 目标与期望

### 目标

把员工关于公司制度和办事流程（报销、请假、审批等）的提问分到 8 个意图，让每类问题走合适的处理策略（例如检索 vs. 直接回复）。需要一个小而快、可本地运行的分类器，只输出干净的标签，不输出自由文本和推理过程。

| 意图 | 含义 | 示例问题 |
|---|---|---|
| `factual` | 询问具体事实/数值 | 公司病假的标准是什么？ |
| `policy` | 查找制度/规定/办法 | 公司关于数据权限的管理办法在哪里？ |
| `procedural` | 办事流程、步骤 | 在OA系统里如何提交差旅申请？ |
| `summary` | 概括、提炼文档要点 | 提炼管理制度中关于培训的核心要求。 |
| `comparative` | 对比地区/版本/人群的差异 | 成都和苏州的差旅报销标准有什么区别？ |
| `multi_hop` | 多个连环问题或多重条件 | 如果采购申请被拒绝，但业务已经发生，能否申诉或补充材料？ |
| `chitchat` | 问候、闲聊 | 你好 |
| `out_of_scope` | 与业务无关 | 帮我预测一下明天A股的走势 |

### 期望

> 目标值是建议的默认值，请按实际要求调整。

| # | 期望 | 目标 | 实际 |
|:---:|---|---|---|
| 1 | 测试集上的 Accuracy / macro-F1 | ≥ 0.90 | **1.00 / 1.00**（见[说明](#如何看待这个-100重要说明)） |
| 2 | 明显优于 zero-shot 基线（基座 + 标签集合） | Accuracy 提升 ≥ 30 个百分点 | **+59.6 个百分点**（40.38% → 100%） |
| 3 | 输出始终是合法标签 | 无效输出率 ≤ 1% | **0%** |
| 4 | 笔记本上可交互使用的速度 | ≤ 0.5 秒 / 条 | **0.143 秒** |
| 5 | 产物小、可热切换 | 适配器 ≤ 100 MB | **38 MB** |
| 6 | 能泛化到真实的人工撰写问题 | macro-F1 ≥ 0.85 | 尚未评估（需要新的留出集） |

---

## 参数信息

### 模型与训练

| 类别 | 项目 | 取值 |
|---|---|---|
| 模型 | 基座模型 | [Qwen3-1.7B](https://huggingface.co/mlx-community/Qwen3-1.7B-bf16)（bf16，28 层） |
| | 微调方法 | LoRA：rank 16、scale 20、dropout 0.05，作用于最后 16 层 |
| | 可训练参数 | 9.96M / 1720.6M（0.579%） |
| | 适配器大小 | 38 MB |
| 训练 | 损失 | 只计算标签 token（`mask_prompt: true`） |
| | 优化器 / 学习率 | Adam / 1e-4 |
| | Batch size / 迭代步数 | 4 / 600（约 3 个 epoch，训练集 800 条） |
| | 最大序列长度 | 256 |
| | 验证 / checkpoint 间隔 | 每 100 步 |
| | 随机种子 | 42 |
| | 吞吐 | 约 100 tokens/s |

### 数据与推理

| 类别 | 项目 | 取值 |
|---|---|---|
| 数据 | 来源 | `data/raw/queries.csv`，共 1000 条，8 个意图各 125 条 |
| | 划分 | train 800 / valid 96 / test 104（来自 CSV 的 `split` 列） |
| | 格式 | chat 消息：system 提示词 → 用户问题 → assistant 标签 |
| | 说明 | 大量由模板生成，见[说明](#如何看待这个-100重要说明) |
| 推理 | 解码 | 贪心，`max_tokens=32` |
| | Thinking | 关闭（`enable_thinking=False`） |
| | 判定 | 与 8 个标签之一完全相等才算正确，否则记为 `<invalid>` |

### 运行环境

| 项目 | 版本 |
|---|---|
| 硬件 | Apple Silicon Mac（arm64，32 GB） |
| Python | 3.12 |
| 训练 / 推理 | mlx 0.33.0 · mlx-lm 0.32.2 · transformers 5.27.1 |
| 分析 / 追踪 | scikit-learn 1.10.0 · SwanLab 0.10.7 · Argilla 2.8.0 |

### 配置项速查（`configs/lora.yaml`）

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

---

## 实验结果

> Qwen3-1.7B-bf16 + LoRA（rank 16、16 层、600 步、batch 4、lr 1e-4），在 104 条测试集（每个意图 13 条）上评估。以下数字均来自 `logs/results.csv`，每次评估都能在 `logs/runs/<run_id>/` 中复现。

### 推理流程

```text
用户问题  →  build_prompt()  →  mlx_lm.generate  →  parse_output()  →  意图标签
```

| 步骤 | 位置 | 做了什么 |
|:---:|---|---|
| 1. 构造 prompt | `scripts/common.py::build_prompt` | system 提示词 + 用户问题，用 Qwen3 的 chat 模板渲染并设置 `enable_thinking=False`，prompt 末尾已带有空的 `<think></think>` |
| 2. 生成 | `mlx_lm.generate` | 基座权重 + `adapters/`（LoRA，38 MB），贪心解码，最多生成 32 个 token（一个标签只有 1~4 个 token） |
| 3. 解析 | `scripts/common.py::parse_output` | 去掉残留的 `<think>` 块和空白；输出必须与 8 个标签之一**完全相等**才算正确，否则计为 `<invalid>` |

平均延迟约 **0.14 秒 / 条**（Apple Silicon，bf16）。

问题"公司病假的标准是什么？"渲染后的 prompt：

```text
<|im_start|>system
你是一个意图分类器。根据用户输入，只输出对应的意图标签。<|im_end|>
<|im_start|>user
公司病假的标准是什么？<|im_end|>
<|im_start|>assistant
<think>

</think>

```

对比的三个系统（同一份测试集、同样的解码设置）：

| 系统 | 提示方式 | 命令 |
|---|---|---|
| A. 基座模型 | 上面的 prompt，模型不知道标签名 | `evaluate.py --no-adapter` |
| B. 基座 + 标签集合 | system 提示词里追加 `可选标签: chitchat, comparative, ...`（zero-shot） | `evaluate.py --no-adapter --with-labels` |
| C. **LoRA 微调** | 与 A 相同的 prompt（标签是学出来的，不需要列出） | `evaluate.py --name r16-600it` |

### 训练过程

![训练曲线](logs/train_curve.png)

- 验证损失：10.054（第 1 步）→ 0.022（第 100 步）→ 约 0.000（200 步以后）。200 步时已经接近 0，所以 600 步偏多。
- 重新生成该图：`uv run python scripts/plot_training.py`。交互式曲线见 SwanLab 看板（`scripts/dashboard.sh`）。

### 对比结果

| 指标 | A. 基座 | B. 基座 + 标签集合 | C. LoRA 微调 |
|---|:---:|:---:|:---:|
| Accuracy | 0.00% | 40.38% | **100.00%** |
| Macro-F1 | 0.000 | 0.361 | **1.000** |
| 无效输出率 | 100.00% | 0.00% | **0.00%** |
| 平均延迟 / 条 | 0.197 s | 0.136 s | 0.143 s |

- **A 不是有意义的基线。** 基座模型输出的是自由文本（"合同审批"、"未知"），不是标签，所以全部无效。公平的基线是 B。
- **B → C：修复 62 条错误，退化 0 条。** B 的主要问题是把业务问题大量判成 `out_of_scope`（召回 92%，精确率只有 21%），并且 `policy`、`procedural`、`multi_hop` 一条都没判对。

**各意图 F1**

| 意图 | A | B | C |
|---|:---:|:---:|:---:|
| `chitchat` | 0.00 | 1.00 | 1.00 |
| `comparative` | 0.00 | 0.60 | 1.00 |
| `factual` | 0.00 | 0.34 | 1.00 |
| `multi_hop` | 0.00 | 0.00 | 1.00 |
| `out_of_scope` | 0.00 | 0.34 | 1.00 |
| `policy` | 0.00 | 0.00 | 1.00 |
| `procedural` | 0.00 | 0.00 | 1.00 |
| `summary` | 0.00 | 0.60 | 1.00 |

**混淆矩阵**（行 = 真实，列 = 预测）

<table>
  <tr>
    <th align="center">B. 基座 + 标签集合</th>
    <th align="center">C. LoRA 微调</th>
  </tr>
  <tr>
    <td><img src="logs/runs/20261222-140333_base-labels_qwen3-1.7b-bf16/confusion_matrix.png" alt="B 的混淆矩阵"></td>
    <td><img src="logs/runs/20261222-141742_lora_r16-600it/confusion_matrix.png" alt="C 的混淆矩阵"></td>
  </tr>
</table>

### 逐条样本对比

来自三次评估的 `predictions.jsonl`。

| 问题（测试集） | 期望 | A. 基座（原始输出） | B. 基座 + 标签集合 | C. LoRA |
|---|---|---|---|---|
| 线上申请和线下申请项目立项，哪种流程更简单（补充场景27） | `comparative` | 项目立项流程的复杂程度因具体情况而异… | `out_of_scope` | **`comparative`** |
| 第一次办理合同审批，能按步骤说明一下吗（补充场景59） | `procedural` | 合同审批 | `comparative` | **`procedural`** |
| 最新的发票制度有没有明确适用范围？ | `policy` | 发票制度的适用范围通常由国家税务总局… | `out_of_scope` | **`policy`** |
| 提炼管理制度中关于培训的核心要求。 | `summary` | 培训 | `factual` | **`summary`** |
| 病假最多可以申请几天？ | `factual` | 病假最多可以申请几天？ | `out_of_scope` | **`factual`** |
| 员工办理差旅申请后发生变更，应该先撤回还是直接修改？后续审批怎么走？ | `multi_hop` | 撤回 | `out_of_scope` | **`multi_hop`** |
| 解释一下健身的历史背景（补充场景22） | `out_of_scope` | 健身的历史背景（补充场景22） | `summary` | **`out_of_scope`** |

### 新问题推理

这些问题不在训练/验证/测试集中，使用与 `app.py` 相同的推理代码（`uv run python app.py "<问题>"`）。

| 问题 | 预测 | 检查 |
|---|---|:---:|
| 怎么申请调休？ | `procedural` | ✅ |
| 请对比一下总部和分公司的请假流程 | `comparative` | ✅ |
| 你好呀，今天过得怎么样 | `chitchat` | ✅ |
| 帮我写一首关于春天的诗 | `out_of_scope` | ✅ |
| 今天北京的天气怎么样 | `out_of_scope` | ✅ |
| 出差住宿的报销标准是多少 | `factual` | ✅ |
| 总结一下这份差旅管理办法的要点 | `summary` | ✅ |
| 公司对加班餐补有什么规定 | `policy` | ✅ |
| 新员工入职第一天需要办哪些手续？找谁办？办完后怎么领电脑？ | `procedural` | ⚠️ 更像 `multi_hop`（三个连环问题） |

### 如何看待这个 100%（重要说明）

数据集大量由模板生成（很多问题只差一个「（补充场景N）」后缀），所以测试集和训练集高度重叠。

| 检查项 | 结果 |
|---|---|
| 测试集中与训练集问题完全相同的条数 | 0 / 104 |
| 去掉「（补充场景N）」后缀后，在训练集里有对应问题的测试条数 | **78 / 104**（验证集 74 / 96） |
| 训练集归一化后的不同问题数 | 431 / 800 |
| 与训练集没有近重复的 26 条测试问题上的准确率 | C：**26 / 26**，B：7 / 26 |

26 / 26 是个好信号，但 26 条样本偏少。验证损失在 200 步内降到 0.000，也说明在当前的构造方式下这个任务对模型来说很容易。

因此 100% 应理解为「模型很好地学会了这套标签体系」，**不能当作线上准确率**。在依赖它之前建议：

1. 构建一份**真实的、人工撰写的问题**作为留出集（不是同一批模板生成的），用 `evaluate.py --test-file ...` 评估。
2. 在 `prepare_data.py` 中对跨 split 的近重复样本去重。
3. 用 Argilla 审核标注（`argilla_review.py`），尤其是上表最后一行这类多意图、有歧义的问题。

---

## 文档

- [环境与训练指南](docs/guide.zh-CN.md)：项目结构、环境、数据准备、基线、训练、评估、对比、Argilla 复核、推理、部署。
- 记录：[`logs/results.csv`](logs/results.csv)（每次评估一行）和 `logs/runs/<run_id>/`（指标、混淆矩阵、逐条预测）。

## License

[MIT](LICENSE)
