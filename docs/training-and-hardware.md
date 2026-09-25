# Training and hardware

## Model choice

| config | base model | method | VRAM (8 GB card) | time (5 000 samples × 2 epochs) |
|---|---|---|---|---|
| `configs/qwen-0.5b.toml` | Qwen2.5-Coder-0.5B-Instruct | LoRA, bf16 | ≈ 3–4 GB | **1–2 h** |
| `configs/qwen-1.5b.toml` | Qwen2.5-Coder-1.5B-Instruct | QLoRA (4-bit base) | ≈ 5–6 GB | **3–6 h** |

Any Hugging Face causal LM with a chat template works: change `base_model`. Newer small code
models appear often, so try them against the same test set. For LoRA on non-Qwen/LLaMA
architectures, adjust `target_modules`.

## What is trained

LoRA adapters (rank 16) on all attention and MLP projections, ≈ 9 M trainable parameters
for 0.5 B. **Loss is computed on the assistant's answer only**; prompt tokens are masked with
-100. Samples longer than `max_len` (1 024 tokens) are skipped and counted.

## Estimates (RTX 3070 Ti Laptop)

LoRA training FLOPs ≈ 8 × params × tokens (forward, backward through activations, gradient
checkpointing). 5 000 samples × ~600 tokens × 2 epochs ≈ 6 M tokens:

- 0.5 B: 8 × 0.5e9 × 6e6 ≈ 2.4e16 FLOPs; at 8–15 TFLOP/s (bf16 tensor cores) → **0.5–1 h**
  of pure compute, **1–2 h** in practice.
- 1.5 B 4-bit: ≈ 7e16 FLOPs at 4–8 TFLOP/s → **3–6 h**.

With ~6 h of training per week: 0.5 B = one weekend session; 1.5 B = one to two weekends.
The progress bar shows the real ETA after a few steps.

## Out of memory?

Halve `batch_size`, double `grad_accum` (same effective batch). Keep
`gradient_checkpointing = true`. Lower `max_len` to 768. For 1.5 B+, use `load_in_4bit = true`.

## Pausing and resuming

Same behaviour as FLAME (see `FLAME/docs/pause-and-resume.md`):

- Ctrl+C once → finish step, save `checkpoint-<step>/`, exit. Twice → quit without saving.
- `--max-minutes N` → stops about a minute before the budget.
- Empty file `runs/<run>/PAUSE` → stops at the next step.
- Automatic save every `checkpoint_minutes` (10) and every `save_steps`.
- **Resume = the same command.** The Hugging Face trainer restores the adapter, optimizer,
  scheduler, RNG and data position from the newest checkpoint.
- `runs/<run>/sessions.log` records each session; `final/` and `DONE` appear when finished.

## Tips

- Train plugged in, with sleep disabled; watch `nvidia-smi -l 5`.
- Evaluate the base model first (`--no-adapter`) so you know what you're trying to beat.
- If exact match is high but compile rate is low, the model copies the code and misses the fix.
  You need more varied data.
