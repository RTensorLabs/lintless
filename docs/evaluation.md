# Evaluation

```bash
lintless eval --run runs/lintless-30m --test data/test.jsonl          # add --limit 50 for a quick look
```

Results: `runs/<run>/eval/eval.jsonl` (every reply) and `summary.md` (the table).

## Metrics

| metric | meaning | why |
|---|---|---|
| **Lintless compiles** | the fixed window, spliced back into the broken file, type-checks with rustc | the objective "did it actually fix it" metric (seed samples, which store the whole file) |
| **rustc-suggestion compiles** | applying the compiler's own suggested edits makes the file compile | **the baseline**: Lintless is only useful where it beats this |
| exact | fixed code equals the original (whitespace-normalised) | strict: a different correct fix scores 0 here but 1 on compiles |
| code named | the reply mentions the right error code | a proxy for the explanation being on-topic |

Everything is reported overall and **per error code**, which shows where to add data.

## Reading results

- **Beats rustc on codes where rustc has no suggestion** (typos with no near match,
  ownership errors, type mismatches needing `&`/`.clone()`/`.to_string()`): that is the value
  of Lintless.
- **Worse than rustc on E0384/E0596** (rustc suggests `mut` itself): expected early on. Lintless
  must at least match it.
- **A code block but it doesn't compile**: the model copies the input. More data, more epochs,
  or a larger base model.
- **No code block**: the model hasn't learned the format. Check the `<|fix|>` loss in `metrics.jsonl`.
- Test files never appear in training (split by file), so these numbers measure
  generalisation to unseen code.

## Speed

Each reply is generated token by token, and FLAME has no KV cache yet, so each new token
re-runs the whole context: ≈ 3–10 s per sample on the laptop GPU. A KV cache in FLAME would
make this 10×+ faster (roadmap).
