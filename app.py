"""交互式意图识别 demo。

用法:
  uv run python app.py "我的订单到哪了"   # 单次识别
  uv run python app.py                    # 交互模式
  uv run python app.py --no-adapter       # 使用未微调的基座模型
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))

from common import build_prompt, load_config, parse_output, resolve_adapter, resolve_model  # noqa: E402
from mlx_lm import generate, load  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query", nargs="*", help="待识别的文本，省略则进入交互模式")
    parser.add_argument("--no-adapter", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    adapter = None if args.no_adapter else resolve_adapter(cfg)
    if adapter is None and not args.no_adapter:
        print("[提示] 未找到 adapters，使用未微调的基座模型", file=sys.stderr)
    model, tokenizer = load(resolve_model(cfg["model"]), adapter_path=adapter)

    def classify(query: str) -> str:
        raw = generate(model, tokenizer, prompt=build_prompt(tokenizer, query), max_tokens=32)
        return parse_output(raw)

    if args.query:
        print(classify(" ".join(args.query)))
        return

    print("输入文本进行意图识别，Ctrl+D 退出")
    while True:
        try:
            query = input("query> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if query:
            print(f"intent: {classify(query)}")


if __name__ == "__main__":
    main()
