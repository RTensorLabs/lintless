# Lintless developer guide

How the code is organised, why it is built this way, the practices it follows, how it was
built and verified, and how to extend it.

---

## 1. Repository tour

```text
lintless/
├── lintless/
│   ├── cli.py           argparse entry point: python -m lintless <command>
│   ├── diagnostics.py   run rustc / cargo check / cargo clippy, parse JSON diagnostics, rustc --explain
│   ├── mutations.py     mutation operators (@operator registry)
│   ├── collect.py       seeds / project / clippy collection, windows, records, train-test split
│   ├── prompts.py       THE prompt format (system, user, assistant), code-block extraction
│   ├── config.py        TrainConfig dataclass loaded from TOML
│   ├── train.py         tokenisation with masked prompt, collator, LoRA/QLoRA training
│   ├── pause.py         PauseControl TrainerCallback (Ctrl+C, time budget, PAUSE file, periodic save)
│   ├── infer.py         Fixer: base model + adapter → reply + extracted code
│   ├── evaluate.py      compile-based evaluation, per-code summary
│   └── fix.py           the `fix` command
├── seeds/               15 standalone programs that compile with `rustc --edition 2021`
├── configs/             qwen-0.5b.toml (LoRA bf16), qwen-1.5b.toml (QLoRA 4-bit)
├── tests/               fast tests: no model download, no GPU
└── docs/
```

## 2. Data flow

```text
seeds/*.rs ──check_file()──► compiles? ──all_mutations()──► one-line mutation
   ──check_file()──► error diagnostic? ──make_record()──► JSONL record
                                                         (broken window, fixed window, rendered
                                                          diagnostic, explanation, broken_file)
raw/*.jsonl ──split()──► data/train.jsonl, data/test.jsonl      (by source file)
train.jsonl ──tokenize_sample()──► input_ids + labels (prompt = -100) ──Trainer + LoRA──► adapter
test.jsonl ──Fixer.fix()──► reply ──extract_code()──► splice into broken_file ──rustc──► compiles?
```

## 3. Design decisions and why

**Fine-tune a pretrained code model, not a FLAME model (for now).** Lintless has to be useful
soon; a from-scratch Rust model is weeks of laptop time away. The data format and prompts are
model-agnostic, so the FLAME model can be swapped in later (roadmap v3). This also gives the
research a baseline: how does a 30 M domain model compare with a 0.5 B general one?

**Python + Hugging Face for this repo.** LoRA, 4-bit quantisation, chat templates and
tensor-core bf16 training are mature there and would take months to rebuild in Candle. The
split is deliberate: FLAME (Rust) for understanding and owning the stack; Lintless (Python)
to ship a useful tool quickly.

**Self-supervised data through mutation.** Human-labelled "error + fix" pairs don't exist at
scale, and scraping Q&A sites gives noisy, unverifiable data. Mutating compiling code gives
unlimited samples where the error is real (produced by rustc) and the fix is
guaranteed correct (the original code).

**Mutations change exactly one line and keep the line count.** Then the broken and fixed
windows cover the same line range, splicing is trivial, and evaluation can put a model's fix
back into the file and compile it. Operators that would add or remove lines are out of scope for now.

**Mutations that still compile are thrown away.** Only real errors become training data.

**Show the whole file if ≤ 60 lines, otherwise ±20 lines around the error.** Short programs
fit easily in context; long files must be windowed. The window is written into the prompt
(`main.rs, lines 12-52`) so line numbers in the diagnostic still make sense.

**Temporary paths are rewritten to the real file name.** Found in testing: rustc's rendered
output contained `/tmp/tmpXXXX/main.rs`. That would teach the model meaningless paths and
leak machine details into the data.

**Explanations are templated**: error line + first paragraph of `rustc --explain` + the
mutation's fix hint. There are no human explanations; this template is accurate by
construction. A later version could use a bigger model to write richer explanations
(distillation) and keep only those whose fix compiles.

**Train/test split by source file, via a hash.** Different mutations of the same file are
near-duplicates; a per-sample split would put them on both sides and inflate the scores.
The hash makes the split stable when files are added.

**One prompt module used by training, evaluation and `fix`.** A prompt mismatch between
training and use silently destroys fine-tuning gains, so there is exactly one definition.

**Loss only on the answer.** Prompt tokens are labelled -100. The model should learn to
produce explanations and fixes, not to predict compiler output.

**Tokenisation via the chat template, with a fallback.** The prompt is rendered with
`add_generation_prompt=True`; the full conversation is rendered and checked to start with the
prompt. If a template renders differently (some do), the answer is tokenised separately and
appended.

**LoRA on all attention + MLP projections, r = 16.** This is the standard strong default for
small models, with ≈ 9 M trainable parameters for 0.5 B. QLoRA (4-bit NF4 with double
quantisation) for 1.5 B, so it fits in 8 GB.

**Hugging Face `Trainer` + a custom callback for pausing**, instead of a hand-written loop.
Trainer checkpoints already contain the optimizer, scheduler, RNG and data position, so
resume is correct out of the box. The callback adds FLAME's stop behaviour: signals set a
flag, and at the next step end the callback sets `should_save` + `should_training_stop`. A
second Ctrl+C raises `KeyboardInterrupt` so you can always get out.

**`warmup_steps` computed from a ratio**, not `warmup_ratio`. Found in testing: Transformers
5.x removed `warmup_ratio`. An integer `warmup_steps` works on both 4.x and 5.x.

**Evaluation = compile the fix.** Exact match undercounts (many correct fixes exist) and
text similarity overcounts. "Does it type-check after splicing?" is objective. The base model
without the adapter is always evaluated as the baseline.

**`fix --apply` keeps a `.bak`**: never destroy the user's code.

## 4. Practices

- Tests (`python -m pytest tests -q`, ~5 s, no GPU and no download):
  - operators never add lines;
  - collected samples are real errors, and splicing the reference fix restores the exact
    original file, which compiles;
  - no temp paths leak;
  - the split never shares files;
  - prompt/extract round-trip;
  - the PAUSE file stops training.
- Heavy imports (torch, transformers, peft) are inside functions, so data collection and
  tests work without a GPU stack installed.
- Every collection step prints counts; `split` prints the error-code distribution so imbalance is visible.
- Never touch the user's project: `collect-project` mutates a scratch copy.

## 5. How it was built and verified

1. Wrote the 15 seed programs, covering mutability, borrowing, `String`/`&str`, `Vec`,
   `HashMap`, structs/impl, traits/dyn, iterators/closures, `Option`/`Result`/`?`, enums/match
   and generics. Verified that each compiles with zero warnings.
2. `diagnostics.py` → `mutations.py` → `collect.py`: 112 samples from 15 seeds in 2 s.
   Distribution: E0425 49, E0308 30, E0596 14, E0277 6, E0382 5, E0384 4, …
3. Found and fixed: temp paths in the rendered diagnostics.
4. `prompts.py`, `config.py`, `pause.py`, `train.py`, `infer.py`, `evaluate.py`, `fix.py`, `cli.py`.
5. Hugging Face was unreachable from the build machine, so I built a **tiny local Qwen2
   model** (2 layers, hidden 64, an 800-token BPE with a chat template) and ran:
   - train with `--max-minutes 0.02` → paused at step 1/26 with a checkpoint;
   - the same command again → resumed and finished 26/26, adapter saved; `sessions.log` shows both sessions;
   - `evaluate --limit 3` and `fix` on a real broken file: run end to end.
   This found the `warmup_ratio` incompatibility with Transformers 5.x.
6. Tests written; all 5 pass.

**Not yet verified:** training the real Qwen model (it needs the download and your GPU),
bitsandbytes 4-bit on your machine, and `collect-project` / `collect-clippy` on large crates.

## 6. How to extend

**A mutation operator**: in `mutations.py`, write a generator decorated with `@operator` that
yields `Mutation(name, line_index, new_line, hint)`. Keep it one line, no newlines. Run
`collect-seeds` and check how many samples it produces and which error codes.

**A data source**: produce records with `make_record(...)` so they share the format. Include
`broken_file` and `window` if evaluation should compile fixes.

**A different base model**: change `base_model` in a config. For non-Qwen/LLaMA
architectures, set `target_modules` to that model's projection names.

**Richer explanations**: replace `build_explanation` output with model-written text, but keep
only samples whose fix still compiles.
