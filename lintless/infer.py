"""Loading a fine-tuned model and generating fixes (used by `evaluate` and `fix`)."""
from __future__ import annotations

from .prompts import extract_code, messages


class Fixer:
    def __init__(self, base_model: str, adapter: str | None, load_in_4bit: bool = False):
        from .train import load_model_and_tokenizer

        self.model, self.tok, _ = load_model_and_tokenizer(base_model, load_in_4bit, for_training=False)
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()

    def reply(self, sample: dict, max_new_tokens: int = 768) -> str:
        import torch

        msgs = messages(sample, with_answer=False)
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        ids = {k: v.to(self.model.device) for k, v in ids.items()}
        with torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id)
        return self.tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)

    def fix(self, sample: dict, max_new_tokens: int = 768) -> tuple[str, str | None]:
        r = self.reply(sample, max_new_tokens)
        return r, extract_code(r)
