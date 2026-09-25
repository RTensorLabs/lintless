"""Prompt format shared by training, evaluation and the `fix` command.

Keeping one function for this is important: a model fine-tuned on one prompt layout and queried
with another silently loses most of its skill.
"""
from __future__ import annotations

import re

SYSTEM = (
    "You are Lintless, an assistant that explains Rust compiler errors and lints and fixes them. "
    "Reply with a short explanation of the problem, then the corrected code in a single ```rust block."
)


def user_message(rendered: str, code: str, location: str) -> str:
    return (
        "Fix this Rust code.\n\n"
        f"Compiler output:\n```\n{rendered.strip()}\n```\n\n"
        f"Code ({location}):\n```rust\n{code.rstrip()}\n```"
    )


def assistant_message(explanation: str, fixed: str) -> str:
    return f"{explanation.strip()}\n\n```rust\n{fixed.rstrip()}\n```"


def messages(sample: dict, with_answer: bool = True) -> list[dict]:
    msgs = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user_message(sample["rendered"], sample["broken"], sample["location"])},
    ]
    if with_answer:
        msgs.append({"role": "assistant", "content": assistant_message(sample["explanation"], sample["fixed"])})
    return msgs


def extract_code(reply: str) -> str | None:
    """The first ```rust (or plain ```) block in a model reply."""
    m = re.search(r"```(?:rust)?\s*\n(.*?)```", reply, re.S)
    return m.group(1).rstrip("\n") if m else None


def build_explanation(code: str, message: str, hint: str, explain_text: str) -> str:
    head = f"error[{code}]: {message}." if code else f"error: {message}."
    parts = [head]
    if explain_text:
        parts.append(explain_text)
    parts.append(f"Fix: {hint}")
    return " ".join(parts)
