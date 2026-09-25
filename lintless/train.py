"""LoRA / QLoRA fine-tuning of a small instruct code model on Lintless data.

Why fine-tune an existing model instead of the FLAME base model? A pretrained 0.5–1.5 B code
model already knows Rust; teaching it the diagnostic → explanation → fix format takes a few
hours on an 8 GB laptop GPU. Training a Rust base model from scratch in FLAME takes weeks
(see FLAME/docs/hardware-and-time-estimates.md). Once the FLAME base model exists, the same
data and prompt format can be reused to fine-tune it.

Only the assistant's answer is trained on (prompt tokens get label -100).
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

from .config import TrainConfig
from .pause import PauseControl
from .prompts import messages


def load_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def tokenize_sample(tok, sample: dict, max_len: int):
    """→ dict(input_ids, labels) or None if too long."""
    msgs = messages(sample, with_answer=True)
    prompt_ids = tok.apply_chat_template(msgs[:-1], add_generation_prompt=True, tokenize=True)
    full_ids = tok.apply_chat_template(msgs, tokenize=True)
    if hasattr(prompt_ids, "input_ids"):  # some tokenizers return a BatchEncoding
        prompt_ids, full_ids = prompt_ids["input_ids"], full_ids["input_ids"]
    prompt_ids, full_ids = list(prompt_ids), list(full_ids)
    if full_ids[: len(prompt_ids)] != prompt_ids:
        # template renders the prompt differently when an answer follows; fall back to concat
        answer = tok(msgs[-1]["content"] + (tok.eos_token or ""), add_special_tokens=False)["input_ids"]
        full_ids = prompt_ids + list(answer)
    if len(full_ids) > max_len:
        return None
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return {"input_ids": full_ids, "labels": labels}


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch):
        import torch

        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), self.pad_id, dtype=torch.long)
        labels = torch.full((len(batch), n), -100, dtype=torch.long)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            ids[i, :k] = torch.tensor(b["input_ids"])
            labels[i, :k] = torch.tensor(b["labels"])
            mask[i, :k] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": mask}


def load_model_and_tokenizer(base_model: str, load_in_4bit: bool = False, for_training: bool = True):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cuda = torch.cuda.is_available()
    dtype = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else (torch.float16 if cuda else torch.float32)
    kwargs = {"dtype": dtype}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True
        )
        kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(base_model, **kwargs)
    if cuda and not load_in_4bit:
        model = model.to("cuda")
    return model, tok, dtype


def train(cfg: TrainConfig, max_minutes: float | None = None, fresh: bool = False) -> None:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import Trainer, TrainingArguments
    from transformers.trainer_utils import get_last_checkpoint

    out = Path(cfg.output_dir)
    if fresh and out.exists():
        bak = out.with_name(f"{out.name}.bak-{int(time.time())}")
        out.rename(bak)
        print(f"[lintless] --fresh: moved the old run to {bak}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "train_config.json").write_text(json.dumps(cfg.__dict__, indent=2, default=list))

    model, tok, dtype = load_model_and_tokenizer(cfg.base_model, cfg.load_in_4bit)
    if cfg.load_in_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=cfg.gradient_checkpointing)
    elif cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.target_modules), task_type="CAUSAL_LM",
    ))
    model.print_trainable_parameters()

    def prep(path, limit=None):
        rows = load_jsonl(path)
        if limit:
            rows = rows[:limit]
        data = [t for t in (tokenize_sample(tok, r, cfg.max_len) for r in rows) if t]
        skipped = len(rows) - len(data)
        print(f"[lintless] {path}: {len(data)} samples" + (f" ({skipped} longer than max_len skipped)" if skipped else ""))
        return data

    train_data = prep(cfg.train_file)
    eval_data = prep(cfg.eval_file, cfg.eval_samples) if cfg.eval_file and os.path.exists(cfg.eval_file) else None
    if not train_data:
        raise SystemExit("no training samples — run `python -m lintless collect-seeds` and `split` first")
    steps_per_epoch = math.ceil(len(train_data) / (cfg.batch_size * cfg.grad_accum))
    total_steps = math.ceil(steps_per_epoch * cfg.epochs)
    print(f"[lintless] {total_steps} optimizer steps ({steps_per_epoch}/epoch × {cfg.epochs} epochs)")

    use_bf16 = dtype == torch.bfloat16
    args = TrainingArguments(
        output_dir=str(out),
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        learning_rate=cfg.lr,
        num_train_epochs=cfg.epochs,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, math.ceil(total_steps * cfg.warmup_ratio)),  # int works on transformers 4.x and 5.x
        weight_decay=cfg.weight_decay,
        logging_steps=cfg.logging_steps,
        save_strategy="steps",
        save_steps=cfg.save_steps,
        save_total_limit=2,
        eval_strategy="steps" if eval_data else "no",
        eval_steps=cfg.eval_steps,
        bf16=use_bf16,
        fp16=dtype == torch.float16,
        seed=cfg.seed,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=0,
    )
    pause = PauseControl(str(out), max_minutes, cfg.checkpoint_minutes)
    trainer = Trainer(
        model=model, args=args, train_dataset=train_data, eval_dataset=eval_data,
        data_collator=Collator(tok.pad_token_id), callbacks=[pause],
    )
    last = get_last_checkpoint(str(out)) if out.exists() else None
    if last:
        print(f"[lintless] resuming from {last}")
    t0 = time.time()
    trainer.train(resume_from_checkpoint=last)
    hours = (time.time() - t0) / 3600
    with open(out / "sessions.log", "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M')} step {trainer.state.global_step}/{trainer.state.max_steps} "
                f"{hours:.2f}h {pause.stop_reason or 'finished'}\n")
    if pause.stop_reason and trainer.state.global_step < trainer.state.max_steps:
        print(f"[lintless] paused at step {trainer.state.global_step}/{trainer.state.max_steps} "
              f"({pause.stop_reason}). Checkpoint saved — run the same command again to resume.")
        return
    final = out / "final"
    trainer.save_model(str(final))
    tok.save_pretrained(str(final))
    (out / "DONE").write_text(json.dumps({"steps": trainer.state.global_step}))
    print(f"[lintless] training finished. LoRA adapter saved to {final}")
    print(f"[lintless] next: python -m lintless evaluate --adapter {final} --base {cfg.base_model}")
