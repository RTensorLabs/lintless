"""Training configuration (TOML). See configs/*.toml for commented examples."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, fields


@dataclass
class TrainConfig:
    base_model: str = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
    train_file: str = "data/train.jsonl"
    eval_file: str = "data/test.jsonl"
    output_dir: str = "runs/lintless-0.5b"
    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    load_in_4bit: bool = False          # QLoRA: needed for ≥ 3B models on 8 GB
    # optimisation
    max_len: int = 1024                 # longer samples are skipped
    batch_size: int = 4
    grad_accum: int = 4
    lr: float = 2e-4
    epochs: float = 2.0
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    gradient_checkpointing: bool = True
    # bookkeeping
    logging_steps: int = 10
    save_steps: int = 200
    eval_steps: int = 200
    eval_samples: int = 200             # cap on eval-loss samples (speed)
    checkpoint_minutes: float = 10.0
    seed: int = 42


def load(path: str) -> TrainConfig:
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    known = {f.name for f in fields(TrainConfig)}
    unknown = set(raw) - known
    if unknown:
        raise SystemExit(f"unknown keys in {path}: {sorted(unknown)}")
    if "target_modules" in raw:
        raw["target_modules"] = tuple(raw["target_modules"])
    return TrainConfig(**raw)
