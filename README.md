# Lintless

> **New to the project?** The universal guide for all three repositories is in FLAME:
> [`docs/universal/01-complete-guide.md`](https://github.com/RTensorLabs/FLAME/blob/main/docs/universal/01-complete-guide.md).
> How this repo is built (diagrams): [`docs/architecture.md`](docs/architecture.md).

**The FLAME Rust + English base model, fine-tuned to explain and fix Rust compiler errors.** It is the
first application of [FLAME](https://github.com/RTensorLabs/FLAME) and is written entirely in
Rust: data pipeline, fine-tuning (FLAME's trainer), evaluation and the `fix` tool.

~~~text
$ lintless fix src/main.rs
error[E0384]: cannot assign twice to immutable variable `count`
 --> main.rs:5:13
  ...
── Lintless ──
error[E0384]: cannot assign twice to immutable variable `count`. … Fix: `count` is modified
later, so it must be declared mutable: `let mut count`.
```rust
fn main() {
    let mut count = 0;
    ...
~~~

**Step-by-step: [`docs/end-to-end-guide.md`](docs/end-to-end-guide.md)** (build, test, data, fine-tune, evaluate, decide, use).

## How it works

```text
FLAME base model (FLAME/configs/rust-30m-stage1 → stage2: Rust code + English + Rust docs + rustc errors)
        │
        │  + Lintless data: compiling Rust → one-line mutation → real rustc error → original = fix
        ▼
lintless train   → full fine-tune with FLAME's trainer (pausable), loss only on the answer
lintless eval    → splice each fix back into the file and COMPILE it; compare with rustc's own suggestions
lintless fix     → explain + fix the first error in a file (optionally apply it)
```

1. **Data without labelling.** Take Rust that compiles, break one line the way people really
   do (drop `mut`, forget `&`, remove `.clone()`, typo a variable, wrong type, missing `?`,
   missing `use`, …), and let `rustc` / `cargo check` produce the real diagnostic. The
   original code is the fix. Clippy lints with machine-applicable fixes are a second source.
2. **Fine-tune the FLAME base model** on `diagnostic + code → explanation + fixed code`, using
   the base model's own tokenizer and FLAME's trainer (same pause/resume, checkpoints, ETA).
3. **Evaluate by compiling.** A fix counts only if the file type-checks afterwards. The
   baseline is rustc's own suggestions ("help: consider making this binding mutable"):
   Lintless is useful where it beats the compiler.

## Setup

Clone next to FLAME (Lintless depends on `../FLAME/crates/flame`):

```bash
mkdir -p ~/code && cd ~/code
git clone https://github.com/RTensorLabs/FLAME
git clone https://github.com/RTensorLabs/lintless
cd lintless
cargo build --release --features cuda      # or without --features cuda for CPU
cargo test --release                        # includes an end-to-end fine-tune test (~5 s)
```

The binary is `target/release/lintless` (written `lintless` below). Rust (`rustc`, `cargo`)
must be on PATH; it generates the data and checks the fixes. CUDA setup: `FLAME/docs/setup.md`.

## Step 0: the base model (in FLAME, the long part)

Lintless fine-tunes `FLAME/runs/rust-30m-stage2`: a 30 M model pre-trained in two stages on
Rust code, English, Rust documentation and rustc's error explanations. Training it is covered
step by step in `FLAME/docs/end-to-end-guide.md` (⑤ data → ⑧ stage 2): ≈ 13–50 GPU hours,
2–8 weeks of evenings and weekends. **Collect the Lintless data while it trains** (step 1
only uses the CPU).

To try the whole pipeline in minutes first, use the tiny smoke model; see
[`docs/end-to-end-guide.md`](docs/end-to-end-guide.md) step 3.

## Step 1: collect data (CPU; seconds to hours)

```bash
# a) the bundled seed programs (15 files → ~110 samples, a few seconds)
lintless collect-seeds --seeds seeds --out data/raw/seeds.jsonl

# b) MORE seeds = better model: add standalone programs to seeds/ (anything that compiles
#    alone with `rustc --edition 2021`): exercises, Rust by Example, your own small programs

# c) real projects: mutate a cargo project in a scratch copy (1–5 s per sample)
lintless collect-project ~/code/FLAME --out data/raw/flame.jsonl --max-samples 1500
lintless collect-project ~/code/flame-research --out data/raw/research.jsonl
git clone --depth 1 https://github.com/BurntSushi/ripgrep ~/code/extra/ripgrep
lintless collect-project ~/code/extra/ripgrep --out data/raw/ripgrep.jsonl --max-samples 1500

# d) clippy lints with automatic fixes
lintless collect-clippy ~/code/some-crate --out data/raw/clippy.jsonl

# merge + split train/test BY FILE (test files never appear in training)
lintless split data/raw/*.jsonl --out data
```

Aim for **2 000–10 000 samples**. Details: [`docs/data-pipeline.md`](docs/data-pipeline.md).

## Step 2: fine-tune (≈ 10–40 min on an RTX 3070 Ti laptop)

```bash
lintless train --config configs/finetune-30m.toml --run runs/lintless-30m
```

Pausing works exactly as in FLAME:

| you want to… | do this |
|---|---|
| stop now | **Ctrl+C** once (saves, then exits; twice = quit without saving) |
| train for the time you have | `--max-minutes 45` |
| stop from elsewhere | create an empty file `runs/lintless-30m/PAUSE` |
| resume | **run the same command again** |
| progress / time left | `flame status --run runs/lintless-30m` |
| start over | `--fresh` (the old run is renamed, never deleted) |

## Step 3: evaluate

```bash
lintless eval --run runs/lintless-30m --test data/test.jsonl
```

Prints, per error code: **Lintless compiles** (the fix type-checks), **rustc-suggestion
compiles** (the baseline), **exact** (identical to the original) and **code named** (the
explanation cites the right `E0xxx`). Saved to `runs/lintless-30m/eval/`. See
[`docs/evaluation.md`](docs/evaluation.md).

## Step 4: use it

```bash
lintless fix path/to/main.rs                              # explain + show the fix
lintless fix path/to/main.rs --apply                      # write it (keeps main.rs.bak)
lintless fix src/lib.rs --cargo-dir path/to/project       # use cargo check for crates
```

## Time on an RTX 3070 Ti laptop (≈ 6 h of training per week)

| step | time |
|---|---|
| FLAME base model (30 M, 2 stages, context 1024) | 13–50 h GPU ⇒ **2–8 weeks** |
| collect seeds | seconds (CPU) |
| collect 2 000 project samples | 1–3 h (CPU; run it while the base model trains) |
| fine-tune (5 000 samples × 3 epochs) | **10–40 min** GPU |
| evaluate 500 samples | 30–80 min (no KV cache in FLAME yet) |

## Documentation

- [`docs/developer-guide.md`](docs/developer-guide.md): code tour, data flow, **every design decision and why**, practices, how it was built and verified, how to extend.
- [`docs/data-pipeline.md`](docs/data-pipeline.md): how samples are made, the mutation operators, the record format.
- [`docs/finetuning.md`](docs/finetuning.md): the prompt format, fine-tuning settings, memory, pausing.
- [`docs/evaluation.md`](docs/evaluation.md): metrics and the rustc baseline.
- [`docs/roadmap.md`](docs/roadmap.md): what's next.
