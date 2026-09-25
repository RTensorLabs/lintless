# Lintless

A small model that **explains and fixes Rust compiler errors**, and the first practical
application of the [FLAME](https://github.com/RTensorLabs/FLAME) project.

~~~text
$ python -m lintless fix src/main.rs
error[E0384]: cannot assign twice to immutable variable `count`
 --> main.rs:5:13
  ...
error[E0384]: cannot assign twice to immutable variable `count`. ... Fix: `count` is modified
later, so it must be declared mutable: `let mut count`.

```rust
fn main() {
    let mut count = 0;
    ...
~~~

## How it works

1. **Data without labelling.** Take Rust code that compiles, break it the way people really
   do (drop `mut`, forget a `&`, remove a `.clone()`, typo a variable, wrong type annotation,
   missing `?`, missing `use`, …), and let `rustc` / `cargo check` produce the real
   diagnostic. The original code is the fix. Clippy lints with machine-applicable
   suggestions are a second source.
2. **Fine-tune a small code model with LoRA.** The default is Qwen2.5-Coder-0.5B-Instruct,
   which fits easily in 8 GB and trains in about 1–2 hours. A 1.5 B 4-bit (QLoRA) config is included too.
3. **Evaluate objectively.** For every held-out sample, splice the model's fix back into the
   file and **compile it**. Always compare against the base model without fine-tuning.
4. **Use it.** `lintless fix file.rs` explains the first error and optionally applies the fix.

Why not train from scratch with FLAME? A from-scratch Rust base model takes weeks on a laptop
(see `FLAME/docs/hardware-and-time-estimates.md`), while a pretrained code model already knows
Rust. Once the FLAME base model exists, the same data and prompt format fine-tune it too
(see [`docs/roadmap.md`](docs/roadmap.md)).

## Setup

Needs Python ≥ 3.11 and Rust (`rustc`/`cargo` on PATH, since they generate the data and check fixes).

```bash
git clone https://github.com/RTensorLabs/lintless && cd lintless
python3 -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu124   # PyTorch with CUDA
pip install -r requirements.txt
pip install bitsandbytes                                     # only for configs/qwen-1.5b.toml
python -m pytest tests -q                                    # fast tests, no GPU needed
```

## Step 1: collect data (CPU; seconds to hours)

```bash
# a) the bundled seed programs (15 files → ~110 samples, a few seconds)
python -m lintless collect-seeds --seeds seeds --out data/raw/seeds.jsonl

# b) MORE seeds = better model. Add standalone programs to seeds/ (any .rs that compiles
#    alone with `rustc --edition 2021`), e.g. your exercises or Rust by Example snippets.

# c) real projects: mutate a cargo project (1–5 s per sample; runs on the CPU, so you can do
#    this on weekday evenings while not training)
python -m lintless collect-project ~/code/FLAME --out data/raw/flame.jsonl --max-samples 1500
python -m lintless collect-project ~/code/some-other-crate --out data/raw/other.jsonl

# d) clippy lints with automatic fixes
python -m lintless collect-clippy ~/code/some-crate --out data/raw/clippy.jsonl

# merge + split into train/test BY FILE (test files never appear in training)
python -m lintless split data/raw/*.jsonl --out data
```

Aim for **2 000–10 000 samples** before training seriously; ~100 is only enough to check the pipeline.
Details: [`docs/data-pipeline.md`](docs/data-pipeline.md).

## Step 2: train (≈ 1–2 h for 0.5 B on an RTX 3070 Ti laptop)

```bash
python -m lintless train --config configs/qwen-0.5b.toml
```

**Pausing**, same as FLAME:

| you want to… | do this |
|---|---|
| stop now | **Ctrl+C** once (saves a checkpoint, then exits; twice = quit without saving) |
| train only for the time you have | `--max-minutes 45` |
| stop from elsewhere | create an empty file `runs/lintless-0.5b/PAUSE` |
| resume | **run the same command again** |
| start over | `--fresh` (old run renamed, not deleted) |

A checkpoint is also written every 10 minutes and every `save_steps` steps.

The first run downloads the base model (~1 GB for 0.5 B, ~3 GB for 1.5 B) from Hugging Face.

## Step 3: evaluate

```bash
# the baseline: the base model with no fine-tuning
python -m lintless evaluate --no-adapter --test data/test.jsonl --out runs/eval
# the fine-tuned model
python -m lintless evaluate --adapter runs/lintless-0.5b/final --test data/test.jsonl --out runs/eval
```

Metrics: **compiles** (the fix type-checks after splicing it back in), **exact** (it equals
the original code), **code named** (the explanation cites the right `E0xxx`), and has code.
They're reported overall and per error code. See [`docs/evaluation.md`](docs/evaluation.md).

## Step 4: use it

```bash
python -m lintless fix path/to/main.rs                          # explain + show the fix
python -m lintless fix path/to/main.rs --apply                  # write it (keeps main.rs.bak)
python -m lintless fix src/lib.rs --cargo-dir path/to/project   # use cargo check for crates
python -m lintless merge --adapter runs/lintless-0.5b/final --out runs/lintless-0.5b/merged
```

## Time on an RTX 3070 Ti laptop (≈ 6 h/week of training time)

| step | time |
|---|---|
| collect seeds | seconds |
| collect 2 000 project samples | 1–3 h CPU (no GPU needed) |
| train 0.5 B LoRA (5 000 samples × 2 epochs) | **1–2 h**, one weekend session |
| train 1.5 B QLoRA | **3–6 h**, 1–2 weekends |
| evaluate 500 samples | 15–30 min |

More in [`docs/training-and-hardware.md`](docs/training-and-hardware.md).

## Layout

Full explanation of the code and the reasons behind it: [`docs/developer-guide.md`](docs/developer-guide.md).

```text
lintless/diagnostics.py   run rustc / cargo, parse JSON diagnostics, rustc --explain
lintless/mutations.py     mutation operators (one line each, line count preserved)
lintless/collect.py       seeds / project / clippy collection, train-test split by file
lintless/prompts.py       the single prompt format (train = eval = fix)
lintless/train.py         LoRA/QLoRA fine-tuning (only answer tokens are trained)
lintless/pause.py         Ctrl+C / time budget / PAUSE file / periodic checkpoints
lintless/evaluate.py      compile-based evaluation
lintless/fix.py           the `fix` command
configs/                  training configs
seeds/                    standalone Rust programs used to generate data
docs/                     documentation
```
