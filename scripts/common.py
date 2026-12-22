"""prepare_data / evaluate / app 共用的工具函数。"""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "configs" / "lora.yaml"

SYSTEM_PROMPT = "你是一个意图分类器。根据用户输入，只输出对应的意图标签。"

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def load_config(path: Path = CONFIG) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def resolve_model(model: str) -> str:
    """本地相对路径(如 model/Qwen3-1.7B-bf16)按项目根目录解析，否则视为 HF repo id。"""
    local = ROOT / model
    return str(local) if local.exists() else model


def resolve_adapter(cfg: dict) -> str | None:
    """adapters/ 下没有权重(尚未训练)时返回 None。"""
    path = ROOT / cfg["adapter_path"]
    return str(path) if (path / "adapters.safetensors").exists() else None


def build_prompt(tokenizer, query: str, labels: list[str] | None = None) -> str:
    """构造推理 prompt。Qwen3 默认会先输出 <think>，这里关闭 thinking，
    让 prompt 以空的 <think></think> 结尾，模型直接输出标签。

    labels 仅用于「基座模型 + 标签集合」基线（未微调模型不知道标签名）；
    微调后的评估必须与训练时的 prompt 保持一致，不要传 labels。"""
    system = SYSTEM_PROMPT
    if labels:
        system += "\n可选标签: " + ", ".join(labels)
    return tokenizer.apply_chat_template(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": query},
        ],
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=False,
    )


def parse_output(text: str) -> str:
    """去掉可能残留的 <think>...</think>，返回干净的标签。"""
    text = _THINK_RE.sub("", text)
    text = text.replace("</think>", "").replace("<think>", "")
    return text.strip()
