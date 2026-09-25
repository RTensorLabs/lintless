# Fine-tuning the FLAME base model

## What is trained

The base model is `FLAME/runs/rust-30m-stage2` (set by `base_run`). **All of its weights are
trained** (a full fine-tune). At 30 M parameters the optimizer
state is only ~0.5 GB, so parameter-efficient methods like LoRA buy nothing here. The model
architecture and tokenizer are exactly the base model's; they are read from the base run.

## The prompt format (`src/prompt.rs`)

~~~text
<|diagnostic|>
error[E0384]: cannot assign twice to immutable variable `count`
 --> main.rs:5:13
…                                        (at most 30 lines of compiler output)
<|code|> main.rs, lines 1-9
```rust
<the code window with the error>
```
<|fix|>
error[E0384]: … <rustc --explain summary> … Fix: <how to fix it>
```rust
<the corrected window>
```
<|endoftext|>
~~~

- The markers are plain text (FLAME's tokenizer only has `<|endoftext|>` as a special
  token); BPE learns them within a few steps.
- **Loss mask:** only the tokens after `<|fix|>` (plus `<|endoftext|>`) are trained. The model
  learns to write explanations and fixes, not to predict compiler output.
- **Generation** stops at `<|endoftext|>`; the first ```rust block is the fix.

## Settings (`configs/finetune-30m.toml`)

| setting | value | why |
|---|---|---|
| `lr` | 1e-4 (pre-training used 6e-4) | adapt the model without overwriting what pre-training learned |
| `epochs` | 3 | small datasets need several passes; watch val loss for over-fitting |
| `micro_batch_size × grad_accum_steps` | 8 × 4 | about 32 examples per step |
| `weight_decay` | 0 | common for short fine-tunes |
| `warmup_steps` | 50 | avoids a shock to the pre-trained weights at the start |

`max_steps` is computed as `ceil(train examples × epochs / (micro_batch × accumulation))`.

A deterministic ~5% of the training records (by id) becomes the **validation set**, used for
`best/` checkpoint selection. The **test set is never used during training**.

## Memory and time (RTX 3070 Ti Laptop, 8 GB)

- Batches are padded to the longest example *in the batch* (not to 1024), so most batches are
  500–700 tokens long.
- Memory: 0.5 GB weights + optimizer, plus attention activations ≈ 1.6 GB per 2 sequences
  of 1024 tokens. Micro-batch 8 of ~700 tokens fits. **If you run out of memory, halve
  `micro_batch_size` and double `grad_accum_steps`.**
- Time: 5 000 samples × ~500 tokens × 3 epochs ≈ 7.5 M tokens ≈ 1.5e15 FLOPs ⇒ **10–40 min**.

## Pausing and resuming

Lintless uses FLAME's trainer, so everything in `FLAME/docs/pause-and-resume.md` applies:
Ctrl+C, `--max-minutes`, `--steps`, the `PAUSE` file, automatic checkpoints every 10 minutes,
**resume by rerunning the same command**, and bit-exact resume (the order of examples is a
pure function of the step).

## What the run directory contains

```text
runs/lintless-30m/
  config.toml      FLAME RunConfig (base architecture + this fine-tune's [train]); `flame status` works on it
  tokenizer.json   copy of the base model's tokenizer (the run is self-contained)
  finetune.toml    frozen Lintless config (base_run and train_file may not change on resume)
  checkpoints/ best/ metrics.jsonl sessions.log     (FLAME trainer)
  eval/            eval.jsonl + summary.md (after `lintless eval`)
```

## Using a different base model

Any FLAME run works: set `base_run` to its directory. Its context length limits the sample
size; samples that don't fit are skipped and counted at the start of training.
