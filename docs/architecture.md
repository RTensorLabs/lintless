# Lintless architecture and data flow

How Lintless is built: the code, how training examples are manufactured, how the FLAME base
model is fine-tuned, and what happens when you run `lintless fix`. Diagrams are drawn by
GitHub automatically (Mermaid). Design reasons: [developer-guide.md](developer-guide.md).

---

## 1. The big picture

```mermaid
flowchart LR
    subgraph SRC["Sources of correct Rust"]
        SEEDS["seeds/*.rs<br/>(single-file programs)"]
        PROJ["cargo projects<br/>(yours, other crates)"]
    end
    subgraph DATA["1 · Make examples"]
        MUT["break one line<br/>(13 mutation types)"]
        RUSTC["rustc / cargo check<br/>→ real error"]
        REC["example:<br/>error + broken code → explanation + fix"]
    end
    subgraph FT["2 · Fine-tune"]
        BASE(["FLAME base model<br/>runs/rust-30m-stage2"])
        TRAIN["FLAME Trainer<br/>(pausable)"]
        LM(["Lintless model<br/>runs/lintless-30m"])
    end
    subgraph USE["3 · Evaluate + use"]
        EVAL["eval<br/>do fixes compile?<br/>vs rustc's suggestions"]
        FIX["fix FILE.rs"]
    end
    SEEDS & PROJ --> MUT --> RUSTC --> REC --> TRAIN
    BASE --> TRAIN --> LM --> EVAL & FIX
```

---

## 2. Code structure

```mermaid
flowchart TD
    MAIN["main.rs<br/>CLI: collect-seeds · collect-project · collect-clippy · split · train · eval · fix"]
    DIAG["diagnostics.rs<br/>run rustc / cargo · parse JSON errors · rustc --explain · apply suggestions"]
    MUTS["mutations.rs<br/>13 one-line mutation operators"]
    COLLECT["collect.rs<br/>Record · windows · collection · train/test split"]
    PROMPT["prompt.rs<br/>THE text format · extract code"]
    SFT["sft.rs<br/>tokens + answer-only loss mask → batches"]
    FINETUNE["finetune.rs<br/>load base model · run FLAME Trainer · load_run"]
    INFER["infer.rs<br/>Fixer: generate until end-of-text"]
    EVALRS["evaluate.rs<br/>compile fixes · rustc baseline · tables"]
    FIXRS["fix.rs<br/>the fix command"]
    FLAME["FLAME library<br/>Transformer · Tokenizer · Trainer · generate · checkpoints"]
    MAIN --> COLLECT & FINETUNE & EVALRS & FIXRS
    COLLECT --> MUTS & DIAG & PROMPT
    FINETUNE --> SFT --> PROMPT
    FINETUNE --> FLAME
    SFT --> FLAME
    INFER --> PROMPT & FLAME
    EVALRS --> INFER & DIAG
    FIXRS --> INFER & DIAG & COLLECT
```

| file | job |
|---|---|
| `diagnostics.rs` | talks to the Rust compiler: runs it, reads its JSON errors, gets `--explain` text, applies its suggested edits |
| `mutations.rs` | the 13 ways of breaking a line (remove `mut`, drop `&`, typo a name, …) |
| `collect.rs` | turns (original, broken, error) into a training example; split by file |
| `prompt.rs` | the one text format used for training, evaluation and fixing |
| `sft.rs` | tokenises examples; marks which tokens count for the loss; builds batches |
| `finetune.rs` | loads the base model and runs FLAME's trainer on the examples |
| `infer.rs` | asks the model for a fix (greedy decoding) |
| `evaluate.rs` | checks fixes by compiling; compares against rustc's own suggestions |
| `fix.rs` | the everyday tool |

---

## 3. How one training example is made

```mermaid
sequenceDiagram
    participant S as seed file (compiles)
    participant M as mutations.rs
    participant R as rustc
    participant C as collect.rs
    S->>R: check the original
    R-->>S: no errors ✓ (otherwise the file is skipped)
    S->>M: all lines
    M-->>C: e.g. line 2: "let mut count = 0" becomes "let count = 0"
    C->>R: check the broken file
    R-->>C: error[E0384]: cannot assign twice to immutable variable `count`
    Note over C: no error → mutation thrown away
    C->>C: window: whole file if ≤ 20 lines, else ±8 lines around the error
    C->>C: explanation = error line + rustc --explain summary + fix hint
    C-->>C: Record (broken window, fixed window, error text, explanation, whole broken file)
```

The 13 mutation types and the errors they cause are listed in [data-pipeline.md](data-pipeline.md).

### Where examples come from

```mermaid
flowchart LR
    SEEDS["seeds/*.rs"] -->|"collect-seeds<br/>rustc, ~0.1 s each"| RAW1["data/raw/seeds.jsonl"]
    PROJ["a cargo project"] -->|"collect-project<br/>scratch copy + cargo check, 1–5 s each"| RAW2["data/raw/NAME.jsonl"]
    CLIPPY["a cargo project"] -->|"collect-clippy<br/>clippy's automatic fixes"| RAW3["data/raw/clippy-NAME.jsonl"]
    RAW1 & RAW2 & RAW3 -->|"split<br/>by source file"| TT["data/train.jsonl<br/>data/test.jsonl"]
```

**Split by file:** all examples from one source file go to *either* train *or* test, so the
test measures the model on code it has never seen.

---

## 4. The text format the model learns

~~~text
<|diagnostic|>
error[E0384]: cannot assign twice to immutable variable `count`
 --> main.rs:5:13
  …                                   ← the prompt (loss NOT counted here)
<|code|> main.rs, lines 1-9
```rust
fn main() {
    let count = 0;
    …
```
<|fix|>
error[E0384]: … Fix: `count` is modified later, so it must be declared mutable …   ← the answer
```rust                                                                               (loss counted
fn main() {                                                                           only here)
    let mut count = 0;
    …
```
<|endoftext|>
~~~

---

## 5. Fine-tuning data flow

```mermaid
flowchart TD
    TRAINJ["data/train.jsonl"] --> VALSPLIT["~5% → validation<br/>(chosen by id)"]
    TRAINJ --> ENC
    BASERUN["FLAME base run<br/>config.toml · tokenizer · best weights"] --> TOKZ["base tokenizer"] --> ENC["encode prompt + answer + end token<br/>(skip if > 1024 tokens)"]
    ENC --> MASKB["mask: 1 on answer tokens, 0 on prompt"]
    MASKB --> SFTD["SftData<br/>shuffled per epoch, padded to the longest in the batch"]
    BASERUN --> W["base weights"] --> TRN["FLAME Trainer<br/>lr 1e-4 · 3 epochs · pausable"]
    SFTD --> TRN
    VALSPLIT --> TRN
    TRN --> RUNL["runs/lintless-30m/<br/>config.toml · tokenizer.json · finetune.toml<br/>checkpoints/ · best/ · metrics.jsonl"]
```

The run folder is self-contained (it has its own copy of the tokenizer and the model shape),
so `eval` and `fix` only need `--run`. It's also a normal FLAME run, so `flame status` works on it.

---

## 6. Evaluation

```mermaid
flowchart LR
    TEST["test example"] --> PROMPTE["prompt"] --> MODELE["Lintless model<br/>greedy decoding"] --> REPLY["reply"]
    REPLY --> CODE["extract the rust block"] --> SPLICE["put it back into<br/>the broken file"] --> COMP["rustc"] --> OK1{"compiles?"}
    TEST --> BROKEN["broken file"] --> RUSTCSUG["apply rustc's<br/>own suggestions"] --> COMP2["rustc"] --> OK2{"compiles?<br/>(baseline)"}
    OK1 & OK2 --> TABLE["summary.md<br/>per error code"]
```

---

## 7. `lintless fix` step by step

```mermaid
sequenceDiagram
    actor U as You
    participant L as lintless fix
    participant R as rustc / cargo
    participant M as model
    U->>L: lintless fix main.rs [--apply]
    L->>R: check main.rs
    R-->>L: first error + location
    L->>L: cut the code window around the error
    L->>M: prompt (error + code)
    M-->>L: explanation + fixed code
    L-->>U: prints the error and Lintless's answer
    opt --apply
        L->>L: save main.rs.bak, write the fixed window into main.rs
        L->>R: check again
        L-->>U: "N error(s) remain"
    end
```
