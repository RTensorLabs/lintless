# Lintless developer guide

How the code is organised, how it sits on top of FLAME, why it is built this way, the
practices it follows, how it was built and verified, and how to extend it.

---

## 1. Repository tour

```text
lintless/
├── Cargo.toml            depends on FLAME via path = "../FLAME/crates/flame"
├── src/
│   ├── main.rs           CLI: collect-seeds, collect-project, collect-clippy, split, train, eval, fix
│   ├── lib.rs            module list
│   ├── diagnostics.rs    run rustc / cargo check / clippy, parse JSON diagnostics, rustc --explain,
│   │                     apply the compiler's suggested edits (for the baseline and clippy data)
│   ├── mutations.rs      13 one-line mutation operators (OPERATORS table)
│   ├── collect.rs        Record format, code windows, seed/project/clippy collection, split by file
│   ├── prompt.rs         THE prompt format (used by training, eval and fix), code extraction
│   ├── sft.rs            records → token ids + answer-only loss mask → FLAME Batches (BatchSource)
│   ├── finetune.rs       fine-tune a FLAME run with FLAME's Trainer; load_run() for eval/fix
│   ├── infer.rs          Fixer: greedy generation until <|endoftext|>, extract the fix
│   ├── evaluate.rs       compile-based evaluation + rustc-suggestion baseline, per-code table
│   └── fix.rs            the `fix` command
├── tests/pipeline.rs     data correctness, split, fine-tune pause/resume/load/generate end to end
├── configs/              finetune-30m.toml (the real one), smoke.toml (tiny CPU test)
├── seeds/                15 standalone programs that compile with `rustc --edition 2021`
└── docs/
```

Reading order: `prompt.rs` (what the model sees) → `collect.rs` + `mutations.rs` (where the data
comes from) → `sft.rs` + `finetune.rs` (how it is trained) → `evaluate.rs`.

## 2. Data flow

```text
seeds/*.rs ─ check_file() ─► compiles? ─ all_mutations() ─► one-line change
   ─ check_file() ─► error? ─ make_record() ─► Record (window of broken + fixed code, rendered
                                              diagnostic, templated explanation, whole broken file)
raw/*.jsonl ─ split() ─► data/train.jsonl, data/test.jsonl            (by source file, FNV hash)

train.jsonl ─ is_val() ─► ~5% validation / 95% train
            ─ sft::encode() with the BASE tokenizer ─► ids + answer_start (prompt tokens masked)
            ─ SftData (BatchSource) ─► FLAME Trainer (from the base weights) ─► runs/<name>/

test.jsonl ─ Fixer::fix() (greedy) ─► reply ─ extract_code() ─► splice into broken file ─ rustc ─► compiles?
           ─ rustc suggestions applied to the broken file ─ rustc ─► baseline compiles?
```

## 3. How it uses FLAME

| FLAME piece | used for |
|---|---|
| `Transformer`, `build_transformer`, `checkpoint::load_weights` | load the base model's architecture and best weights |
| `Tokenizer` | the base model's own tokenizer, copied into the run |
| `Trainer` + `BatchSource` | the fine-tune: pause/resume, periodic checkpoints, validation, best model, ETA |
| `Batch::mask` / `lm_loss` with a mask | answer-only loss |
| `generate` (temperature 0, stop at EOS) | inference |
| `RunConfig` | the run directory is a valid FLAME run (`flame status` works on it) |

The only Lintless-specific training code is `SftData` (about 60 lines). Everything else is FLAME.

## 4. Design decisions and why

**A fine-tune of the FLAME base model.** This is the plan from the research notes (base
model → diagnostic data → instruction tuning → Lintless). It keeps the stack in Rust and owned
end to end, and it answers a real question: is a small from-scratch domain model useful? A
first prototype fine-tuned an external pretrained model in Python; it was replaced because it
didn't match that plan.

**Full fine-tune, not LoRA.** At 30 M parameters the full optimizer state is ~0.5 GB, and
full fine-tuning is simpler and usually better than LoRA at this size.

**Self-supervised data by mutation.** Labelled error/fix pairs don't exist at scale;
scraped Q&A is noisy and unverifiable. Mutating compiling code gives unlimited samples where
the error is real (rustc produced it) and the fix is guaranteed correct (the original).

**One-line, line-count-preserving mutations.** Broken and fixed windows cover the same line
range, so a fix can be spliced back and compiled. Mutations that still compile are discarded.

**Small windows (whole file ≤ 20 lines, else ±8 lines) and diagnostics trimmed to 30
lines.** A full sample must fit the base model's 1024-token context (why 1024: see
`FLAME/docs/developer-guide.md`, "Context length"). Measured on the seeds: ~620 tokens on
average with a small 2k tokenizer, and 2 of 101 samples were too long; the real 8k tokenizer
compresses code better. Over-long samples are skipped and counted, never silently truncated.

**Plain-text section markers** (`<|diagnostic|>`, `<|code|>`, `<|fix|>`). FLAME's tokenizer
has one special token; adding more would change the base model's vocabulary. BPE learns the
markers quickly.

**Answer-only loss.** Prompt tokens have mask 0. Otherwise most of the loss would go to
predicting compiler output and code the model is simply given.

**Batches padded to their longest example**, not to the full context: 30–50% less compute
at typical sample lengths.

**Validation carved from the training records** (deterministic ~5% by id). The best checkpoint
is chosen on it, so the test set stays untouched until `eval`.

**Split by source file with a stable FNV hash.** Mutations of the same file are
near-duplicates; a per-sample split would put them on both sides and inflate scores. FNV
instead of `std::hash` because std's hasher isn't guaranteed stable across Rust versions.

**Temp paths rewritten** in rendered diagnostics (found in testing): otherwise every sample
contains a random `/tmp/…` path.

**Templated explanations**: error line + first paragraph of `rustc --explain` + the
mutation's hint. They are accurate by construction. Richer explanations (e.g. distilled
from a bigger model, kept only if the fix compiles) are a later improvement.

**The baseline is rustc's own suggestions.** Comparing against "no fix" would be
meaningless. The honest question is whether Lintless fixes things *the compiler doesn't
already tell you how to fix*.

**The run directory is self-contained** (architecture, tokenizer copy, frozen config), so
`eval`/`fix` need only `--run`, and a later change to the base run can't silently break
a fine-tuned model.

**`fix --apply` keeps a `.rs.bak`**; `collect-project` mutates a scratch copy and restores
every file. Never destroy the user's code.

## 5. Practices

Tests (`cargo test --release`, ~5 s, only needs `rustc`):

| test | property |
|---|---|
| `operators_are_single_line` | mutations never add lines; key operators produce the expected edit |
| `seed_samples_are_real_errors_and_reference_fix_restores_the_file` | every sample really fails to compile; splicing the reference fix gives back the exact original; no temp paths |
| `split_never_shares_files` | train and test share no source file |
| `mask_covers_answer_only` | the loss mask covers exactly the answer + EOS |
| `batches_are_deterministic_and_cover_epochs` | same step → same batch; one epoch = every example exactly once |
| `answer_roundtrip` | prompt/answer formatting and code extraction agree |
| `finetune_pauses_resumes_and_evaluates` | builds a tiny FLAME base run, fine-tunes 1 step, pauses, resumes, loads the run and generates |

Before committing: `cargo fmt && cargo clippy --all-targets && cargo test --release`.

## 6. How it was built and verified

1. The first version (Python + a pretrained model) established the data design: mutation
   operators, windows, split by file, compile-based eval, rustc `--explain` explanations.
2. **Rebuilt in Rust on FLAME**, porting that design: `diagnostics` → `mutations` →
   `collect` → `prompt` → `sft` → `finetune` → `infer` → `evaluate` → `fix` → CLI.
3. FLAME got a tiny `configs/rust-smoke.toml`, the base model's context went to 1024, and
   the base model became a two-stage Rust + English model (`rust-30m-stage1/2`), with
   technical English so the explanations are fluent.
4. **End-to-end run on CPU:**
   - a smoke base model trained on Rust sources from the cargo registry (1.5 min; val loss 6.2 → 5.2);
   - `collect-seeds`: 112 samples in 2.3 s; split into 101 train / 11 test;
   - fine-tune with `--steps 5` (paused), then resumed to 24/24 (val loss 4.56 → 3.98);
   - `eval --limit 4`: all columns computed; the rustc-suggestion baseline fixed 2 of 4;
   - `fix` on a real broken file.

   The tiny model's output is nonsense, as expected; this checks the pipeline, not quality.
5. Tests written (4 unit + 3 integration), clippy clean. Doc examples use `~~~` fences because
   nested ```` ``` ```` blocks were being compiled as Rust doctests.

**Not yet verified:** a real fine-tune of `rust-30m-stage2` (it doesn't exist yet), the CUDA build,
and `collect-project` / `collect-clippy` on large crates.

## 7. How to extend

**A mutation operator:** write `fn my_op(lines: &[String]) -> Vec<Mutation>` in `mutations.rs`
(one line changed, no `\n` in `new_line`, a clear `hint`) and add it to `OPERATORS`. Run
`collect-seeds` to see how many samples it produces and which error codes.

**A data source:** produce `Record`s with `make_record`. Set `broken_file` if `eval` should
compile fixes for it.

**A different prompt:** change only `prompt.rs`. Training, eval and fix all follow, but
earlier fine-tunes become incompatible (retrain).

**A bigger or different base model:** point `base_run` at any FLAME run.
