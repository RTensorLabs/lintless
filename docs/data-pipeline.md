# Data pipeline

## Idea

Lintless never needs human-labelled data:

```text
correct Rust ──mutate one line──▶ broken Rust ──rustc/cargo──▶ real diagnostic
      ▲                                                               │
      └──────────────────────── the fix ◀─────────────────────────────┘
```

Every sample is *verified*: the broken code really fails with that diagnostic, and the fix
really compiles.

## Sources

| command | input | speed | notes |
|---|---|---|---|
| `collect-seeds` | standalone `.rs` programs (`seeds/`) | 0.1–0.5 s/sample | fix is re-compilable at eval time |
| `collect-project` | any cargo project that builds | 1–5 s/sample | real-world code; mutations run in a scratch copy, the original is never touched (only a build cache is added in its `target/lintless-check/`) |
| `collect-clippy` | any cargo project | one clippy run | only machine-applicable, line-preserving suggestions |

## Mutation operators (`src/mutations.rs`)

| operator | example | typical error |
|---|---|---|
| `remove_mut` | `let mut x` → `let x` | E0384, E0596 |
| `remove_mut_self` | `&mut self` → `&self` | E0594, E0596 |
| `mut_borrow_to_shared` | `f(&mut v)` → `f(&v)` | E0308, E0596 |
| `drop_borrow_in_call` | `f(&x)` → `f(x)` | E0308 |
| `drop_clone` | `x.clone()` → `x` | E0382 |
| `string_from_to_literal` | `String::from("a")` → `"a"` | E0308 |
| `drop_to_string` | `v.to_string()` → `v` | E0308 |
| `remove_question_mark` | `f()?` → `f()` | E0308, E0277 |
| `typo_identifier` | `count` → `coun` | E0425 |
| `remove_use` | delete a `use` line | E0433, E0412, E0425 |
| `int_type_swap` | `: i32` → `: u64` | E0308 |
| `iterate_by_value` | `for x in &v` → `for x in v` | E0382 |
| `remove_ok_wrapper` | `Ok(x)` → `x` | E0308 |

Every operator changes exactly one line and keeps the line count, so the broken and fixed
windows line up. Mutations that still compile are discarded. **Adding an operator** is a
~10-line function added to the `OPERATORS` table. The most valuable next ones are lifetime
errors (E0106, E0597), borrow conflicts (E0499, E0502) and trait-bound errors (E0277).

## Record format (`data/*.jsonl`)

```json
{"id": "…", "source": "seed|project|clippy", "mutation": "remove_mut",
 "code": "E0384", "message": "cannot assign twice to immutable variable `count`",
 "rendered": "<full compiler output>", "broken": "<code window>", "fixed": "<code window>",
 "explanation": "error[E0384]: … <rustc --explain summary> … Fix: <hint>",
 "location": "main.rs, lines 1-9", "file": "seeds/01_counter.rs", "window": [0, 9],
 "broken_file": "<whole broken file, seeds only>"}
```

Code shown to the model: the whole file if it is ≤ 20 lines, otherwise ±8 lines around the
error (`--whole-file` / `--context` flags). Small windows keep a sample (diagnostic + code +
explanation + fix) at ≈ 500–700 tokens, inside the base model's 1024-token context. Samples
that are still too long are skipped at fine-tuning time, and the count is printed.
Temporary paths are rewritten to the real file name.

## Train/test split

`split` assigns **whole source files** to train or test, using a stable FNV hash of the path. The model
is always tested on code it never saw. A random per-sample split would put near-identical
mutations of the same file on both sides and inflate the scores.

## Getting more (and better) data

- **More seeds** is the cheapest win: exercises, Rust by Example, Rustlings solutions, your own
  small programs. Each seed yields ~5–20 samples.
- **Your own crates and FLAME itself** with `collect-project`.
- **Balance**: `typo_identifier` (E0425) tends to dominate. Lower `--per-operator` or filter
  by `code` before `split` if one code is > 30% of the data.
- **Licences**: generating training data from crates you downloaded is fine for personal use;
  don't redistribute the dataset without checking the licences.
- **Collect while the base model trains**: collection only uses the CPU (rustc / cargo check).
