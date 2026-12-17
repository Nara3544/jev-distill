"""プロンプト組み立て。教師と生徒で同じものを使う。

形式は SII-Decision の説明（元のチャットテンプレート、思考オフ、
最後が "The correct answer is (" で終わり、次の1トークンのラベル確率を読む）に合わせている。
SII-Decision-27B を教師として動かす場合は、本家リポジトリの prompt と
完全に一致させるのが理想。scripts/teacher_label.py --sanity で教師の正解率を
必ず確かめること（JEVal で 78% 前後が出なければテンプレートがずれている）。
"""
from __future__ import annotations

from .schema import LABELS

SYSTEM = ("You are a decision model. Read the state, then answer the question "
          "by picking exactly one option label.")
ANSWER_PREFIX = "The correct answer is ("


def user_text(rec: dict) -> str:
    lines = []
    if rec.get("state"):
        lines += ["State:", rec["state"].strip(), ""]
    q = rec.get("question", "").strip()
    if rec["type"] == "noul":
        lines += ["Statement / question (answer true or false):", q, ""]
    elif rec["type"] == "score":
        lines += ["Rate on the scale below:", q, ""]
    else:
        lines += ["Question:", q, ""]
    lines.append("Options:")
    for lab, opt in zip(LABELS, rec["options"]):
        lines.append(f"({lab}) {opt}")
    lines += ["", "Answer with the option label only."]
    return "\n".join(lines)


def build_prompt(rec: dict, tokenizer) -> str:
    """tokenizer は HF/mlx-lm のトークナイザ（apply_chat_template を持つもの）。"""
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": user_text(rec)}]
    try:
        head = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        head = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
    return head + ANSWER_PREFIX
