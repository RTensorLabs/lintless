# Lintless end-to-end guide

From zero to `lintless fix` explaining and fixing errors in your own Rust code, written for
beginners. Every step says what to run, what you should see, and how long it takes on an
RTX 3070 Ti Laptop (8 GB). Commands are run from the `lintless/` folder unless stated otherwise.

> New to terms like *fine-tuning*, *loss* or *epoch*? Read `FLAME/docs/beginners-guide.md` first.

## What Lintless is, in one picture

```text
FLAME base model (knows Rust + English, but only continues text)
        +
thousands of examples:   compiler error + broken code  →  explanation + fixed code
        │  fine-tuning (≈ 10–40 min on the GPU)
        ▼
Lintless: given a new compiler error, writes an explanation and a fix
```

The **base model** is trained in FLAME (weeks). **Fine-tuning** teaches it one specific job
(an hour). Lintless is the fine-tuned model plus the tools around it: making training data,
fine-tuning, evaluating, and fixing your files.

## The whole plan

```text
1 build → 2 test → 3 smoke test (optional)
→ 4 collect training data (CPU; do it while FLAME trains the base model) → 5 split
→ [FLAME base model finished: runs/rust-30m-stage2]
→ 6 fine-tune → 7 evaluate → 8 decide → 9 use
```

| step | your time | computer time |
|---|---|---|
| 1–3 | 20 min | 15 min |
| 4–5 | 30 min | 1–5 h CPU (unattended, in the background) |
| 6 | 5 min | 10–40 min GPU |
| 7 | 15 min | 30–80 min GPU |

---

## 1. Build (~3 min)

FLAME must already be cloned at `~/code/FLAME` (Lintless uses its code). See
`FLAME/docs/end-to-end-guide.md` ①.

```bash
cd ~/code/lintless
cargo build --release --features cuda      # no NVIDIA GPU: cargo build --release
echo 'export PATH="$HOME/code/lintless/target/release:$PATH"' >> ~/.bashrc && source ~/.bashrc
lintless --help
```

Lintless runs `rustc` and `cargo` itself (to create data and to check fixes), so Rust must be
installed; it is if you followed the FLAME setup.

## 2. Test (~10 s)

```bash
cargo test --release
```

Every line should say `test result: ok`. The tests check that generated samples are real
compiler errors, that the reference fix gives back the exact original file, that train and
test data never share files, that the loss is only computed on the answer, and that a tiny
fine-tune can run, pause, resume, load and generate.

## 3. Smoke test (optional, ~10 min on a CPU)

Runs every stage with a tiny base model, so you can see the whole flow before the real base
model exists. The model's answers will be nonsense; the point is that every command works.

```bash
cd ~/code/FLAME
REG=$(ls -d ~/.cargo/registry/src/*/ | head -1)
flame tokenizer train --input $REG --ext rs --vocab-size 2048 --out data/tokenizers/rust-smoke-2k.json --sample-mb 5
flame prepare --input $REG --ext rs --tokenizer data/tokenizers/rust-smoke-2k.json --out data/rust-smoke
flame train --config configs/rust-smoke.toml --run runs/rust-smoke
cd ~/code/lintless
lintless collect-seeds
lintless split data/raw/seeds.jsonl --out data
lintless train --config configs/smoke.toml --run runs/smoke
lintless eval --run runs/smoke --limit 5
```

## 4. Collect training data (CPU; start while FLAME is pre-training)

**How a training example is made (no human labelling):**
1. take Rust code that compiles;
2. break one line the way people really do (remove `mut`, forget `&`, drop `.clone()`, typo a
   variable name, wrong type, forget `?` or a `use` line, … 13 kinds in total);
3. run the compiler: its real error message is the input;
4. the original line is the correct fix.

Every example is verified: the broken code really fails, and the fix really compiles. Details: [data-pipeline.md](data-pipeline.md).

**Goal: 2 000–10 000 examples from as many different files as possible.**

```bash
# a) the 15 bundled seed programs: ~110 examples in seconds
lintless collect-seeds --seeds seeds --out data/raw/seeds.jsonl

# b) real projects: mutates a copy of the project (your files are never touched).
#    1–5 s per example; start it and let it run in the background.
lintless collect-project ~/code/FLAME          --out data/raw/flame.jsonl    --max-samples 1500
lintless collect-project ~/code/flame-research --out data/raw/research.jsonl --max-samples 1500

# c) other open-source crates: clone a normal copy (the FLAME corpus copies only keep .rs
#    files, so they can't be built). Any crate that `cargo check`s cleanly works.
mkdir -p ~/code/extra
git clone --depth 1 https://github.com/dtolnay/anyhow      ~/code/extra/anyhow
git clone --depth 1 https://github.com/BurntSushi/ripgrep  ~/code/extra/ripgrep
lintless collect-project ~/code/extra/anyhow  --out data/raw/anyhow.jsonl
lintless collect-project ~/code/extra/ripgrep --out data/raw/ripgrep.jsonl --max-samples 1500

# d) clippy lints whose fix clippy can apply automatically
lintless collect-clippy ~/code/flame-research --out data/raw/clippy-research.jsonl
```

**Tip: more seeds.** Any single-file program that compiles with `rustc --edition 2021 file.rs`
can go into `seeds/`: your practice programs, Rustlings solutions, Rust by Example snippets.
Each gives 5–20 examples.

## 5. Split into train and test (seconds)

```bash
lintless split data/raw/*.jsonl --out data
```

It prints the sizes and which error codes are most common. The **test** set is kept aside to
measure the model honestly; its files never appear in training. If one code is more than
~30% of the data (usually E0425, typos), collect again with `--per-operator 3`.

## 6. Fine-tune (10–40 min GPU)

Needs the finished base model `FLAME/runs/rust-30m-stage2` (FLAME guide ⑦–⑧).

**What happens during fine-tuning:**
1. The base model's weights and tokenizer are loaded from `base_run` in
   `configs/finetune-30m.toml`.
2. Every example becomes one text: `<|diagnostic|> error… <|code|> broken code <|fix|> explanation + fixed code`.
3. The model trains on these texts with FLAME's trainer, but the loss is **only counted on
   the part after `<|fix|>`**. It learns to *answer*, not to predict the question.
4. The learning rate is lower than in pre-training (1e-4), so it adapts without forgetting
   what it knows.
5. About 5% of the training examples are held out as a validation set, to pick the best checkpoint.

```bash
lintless train --config configs/finetune-30m.toml --run runs/lintless-30m
```

At the start it prints how many examples it has, their average length in tokens, and how many
were too long for the 1 024-token context (skipped). More than ~5% skipped → collect with a
smaller window: `--context 6`.

Pausing works exactly as in FLAME: **Ctrl+C**, `--max-minutes 30`, or create the file
`runs/lintless-30m/PAUSE`. **Run the same command again to resume.**

```bash
flame status --run runs/lintless-30m       # progress and time left
```

**Healthy:** `val_loss` falls and levels off. If `val_loss` starts rising while `loss` keeps
falling, it's over-fitting: set `epochs = 2` and retrain with `--fresh`. The best checkpoint is
kept automatically either way. Settings explained: [finetuning.md](finetuning.md).

## 7. Evaluate (30–80 min for 500 examples)

```bash
lintless eval --run runs/lintless-30m --limit 50     # quick look (~5 min)
lintless eval --run runs/lintless-30m                # full test set
```

For every test example, Lintless writes a fix; the fix is put back into the file, and the
file is **compiled**. As a baseline, rustc's own suggested fix is applied and compiled too.

| column | meaning |
|---|---|
| Lintless compiles | the model's fix compiles |
| rustc-suggestion compiles | the compiler's own suggestion compiles (**the baseline to beat**) |
| exact | the fix is identical to the original code |
| code named | the explanation mentions the right error code (e.g. E0382) |

Read some actual replies too: `less runs/lintless-30m/eval/eval.jsonl`. Record the table in
`FLAME/docs/lab-notebook.md`. More: [evaluation.md](evaluation.md).

## 8. Decide: is the 30 M model good enough?

| result | meaning | next |
|---|---|---|
| compiles ≥ rustc overall, and clearly better on errors rustc can't fix (typos with no suggestion, moved values, type mismatches) | **good** | use it (step 9), keep adding data |
| below rustc, but replies are well-formed code | **needs more data** | double the data (step 4), 1–2 more epochs, re-evaluate |
| still below after doubling the data, or broken / missing code | **needs a bigger model** | FLAME guide ⑩: train 100 M, then set `base_run = "../FLAME/runs/rust-100m-stage2"` and redo steps 6–7 (the data is reused) |

## 9. Use it

```bash
lintless fix path/to/main.rs                           # explain + show the fix
lintless fix path/to/main.rs --apply                   # write the fix (backup: main.rs.bak)
lintless fix src/lib.rs --cargo-dir path/to/project    # files inside a cargo project
```

## Command reference

| task | command |
|---|---|
| build / test / lint | `cargo build --release --features cuda` · `cargo test --release` · `cargo clippy --all-targets` |
| make data | `lintless collect-seeds` · `collect-project DIR --out F` · `collect-clippy DIR --out F` |
| split | `lintless split data/raw/*.jsonl --out data` |
| fine-tune / resume | `lintless train --config C --run R [--max-minutes N]` |
| pause | Ctrl+C · create `R/PAUSE` · `--max-minutes` |
| progress | `flame status --run R` |
| evaluate | `lintless eval --run R [--limit N]` |
| use | `lintless fix FILE [--apply] [--cargo-dir DIR]` |

## Folder layout

```text
lintless/
  seeds/                    single-file programs used to make data
  data/raw/*.jsonl          collected examples (git-ignored)
  data/train.jsonl, test.jsonl
  runs/lintless-30m/        the fine-tuned model: config.toml, tokenizer.json, checkpoints/, best/, eval/
```
