# Lintless end-to-end guide

From zero to `lintless fix` working on your code: build, test, data, fine-tune, evaluate,
decide, use. Commands are run from `lintless/` unless stated otherwise. Times are for an
RTX 3070 Ti Laptop (8 GB) with ~6 h of training per week.

Lintless depends on the FLAME base model; the FLAME side is in `FLAME/docs/end-to-end-guide.md`.

```text
1 build → 2 test → 3 smoke pipeline (optional) → 4 collect data (CPU, while FLAME trains)
→ 5 split → [FLAME base model finished] → 6 fine-tune → 7 evaluate → 8 decide → 9 use
```

---

## 1. Build (~3 min)

```bash
cd ~/code/lintless            # FLAME must be at ~/code/FLAME
cargo build --release --features cuda      # CPU-only: cargo build --release
echo 'export PATH="$HOME/code/lintless/target/release:$PATH"' >> ~/.bashrc && source ~/.bashrc
lintless --help
```

`rustc` and `cargo` must be on PATH; Lintless calls them to create data and check fixes.

## 2. Test (~10 s)

```bash
cargo test --release
```

Expect every `test result: ok`. The tests check that samples are real compiler errors, that
the reference fix restores the exact original file, that train/test never share files, the
loss mask, deterministic batching, and a complete tiny fine-tune → pause → resume → load →
generate. Details: [developer-guide.md](developer-guide.md#5-practices).

## 3. Smoke pipeline (optional, ~10 min on CPU)

Runs every stage with a tiny base model, to see the whole flow before the real base model exists:

```bash
cd ~/code/FLAME
REG=$(ls -d ~/.cargo/registry/src/*/ | head -1)
flame tokenizer train --input $REG --ext rs --vocab-size 2048 --out data/tokenizers/rust-smoke-2k.json --sample-mb 5
flame prepare --input $REG --ext rs --tokenizer data/tokenizers/rust-smoke-2k.json --out data/rust-smoke
flame train --config configs/rust-smoke.toml --run runs/rust-smoke
cd ~/code/lintless
lintless collect-seeds && lintless split data/raw/seeds.jsonl --out data
lintless train --config configs/smoke.toml --run runs/smoke
lintless eval --run runs/smoke --limit 5
```

The output quality will be nonsense (tiny model, 150 steps); it only proves every stage runs.

## 4. Collect data (CPU; do it while FLAME trains the base model)

Target: **2 000–10 000 samples**, from as many different files as possible.

```bash
# bundled seeds: ~110 samples in seconds
lintless collect-seeds --seeds seeds --out data/raw/seeds.jsonl

# your code and other crates: 1–5 s per sample; run in the background on weekday evenings
lintless collect-project ~/code/FLAME          --out data/raw/flame.jsonl    --max-samples 1500
lintless collect-project ~/code/flame-research --out data/raw/research.jsonl --max-samples 1500
lintless collect-project <any crate that builds> --out data/raw/<name>.jsonl

# clippy lints with automatic fixes
lintless collect-clippy <a crate> --out data/raw/clippy-<name>.jsonl
```

Ways to get more:
- **Add seeds.** Any standalone program that compiles with `rustc --edition 2021 file.rs`
  (Rustlings solutions, Rust by Example, your own exercises), dropped into `seeds/`, gives
  5–20 samples each.
- **Crates from the FLAME corpus.** Projects under `FLAME/data/raw/rust/repos/` that build on
  their own can be used with `collect-project`.

## 5. Split (seconds)

```bash
lintless split data/raw/*.jsonl --out data
```

It prints the train/test sizes and the error-code distribution. If one code is more than
~30% of the data (usually E0425 typos), re-collect with `--per-operator 3` so the model
doesn't mostly learn one error.

## 6. Fine-tune (10–40 min GPU)

Needs the finished base model `FLAME/runs/rust-30m` (FLAME guide ⑥).

```bash
lintless train --config configs/finetune-30m.toml --run runs/lintless-30m
flame status --run runs/lintless-30m          # progress / time left
```

- Pause with Ctrl+C, `--max-minutes N`, or `touch runs/lintless-30m/PAUSE`; **rerun the same
  command to resume** (exact resume).
- At the start it prints how many samples didn't fit the 1024-token context. More than ~5%
  → collect with a smaller window (`--context 6`).
- Healthy: `val_loss` decreases and levels off. If it starts rising while `loss` keeps
  falling, the model is over-fitting: lower `epochs`. The best checkpoint is kept anyway.
- Settings and memory: [finetuning.md](finetuning.md).

## 7. Evaluate (30–80 min for 500 samples)

```bash
lintless eval --run runs/lintless-30m --test data/test.jsonl
lintless eval --run runs/lintless-30m --limit 50       # quick look first
```

The table (also saved to `runs/lintless-30m/eval/summary.md`):

| column | meaning |
|---|---|
| Lintless compiles | the model's fix, put back into the file, compiles |
| rustc-suggestion compiles | the compiler's own suggested fix compiles (**the baseline**) |
| exact | the fix is identical to the original code |
| code named | the explanation mentions the right error code |

Look at a few replies in `runs/lintless-30m/eval/eval.jsonl` too, since the numbers don't
show *how* it fails. Record results in `FLAME/docs/lab-notebook.md`. More: [evaluation.md](evaluation.md).

## 8. Decide: is 30 M good enough?

| result | action |
|---|---|
| compiles ≥ rustc baseline overall and clearly above it on codes rustc can't fix (E0425 typos without a suggestion, E0382 moves, E0308 needing `&`/`.clone()`/`.to_string()`) | **satisfactory**: use it; keep adding data |
| below the baseline, but replies are well-formed code | **data-limited**: double the data (step 4), 1–2 more epochs, re-evaluate |
| still below after doubling the data, or broken / missing code blocks | **capacity-limited**: scale the base model to 100 M (FLAME guide ⑧), then set `base_run = "../FLAME/runs/rust-100m"` and repeat steps 6–7; the data is reused |

## 9. Use it

```bash
lintless fix path/to/main.rs                           # explain + show the fix
lintless fix path/to/main.rs --apply                   # write it (backup: main.rs.bak)
lintless fix src/lib.rs --cargo-dir path/to/project    # files inside a cargo project
```

## Command reference

| task | command |
|---|---|
| build / test / lint | `cargo build --release --features cuda` · `cargo test --release` · `cargo clippy --all-targets` |
| data | `collect-seeds` · `collect-project` · `collect-clippy` · `split` |
| fine-tune / resume | `lintless train --config C --run R [--max-minutes N]` |
| progress | `flame status --run R` |
| evaluate | `lintless eval --run R [--limit N]` |
| use | `lintless fix FILE [--apply] [--cargo-dir DIR]` |
