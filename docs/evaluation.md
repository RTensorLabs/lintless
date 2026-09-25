# Evaluation

```bash
python -m lintless evaluate --no-adapter --out runs/eval                       # baseline
python -m lintless evaluate --adapter runs/lintless-0.5b/final --out runs/eval # fine-tuned
```

Results: `runs/eval/eval_{base,adapter}.jsonl` (every reply) and `*_summary.json`.

## Metrics

| metric | meaning | why |
|---|---|---|
| **compiles** | the fixed window, spliced back into the broken file, type-checks with rustc | the objective, "did it actually fix it" metric (seed samples only) |
| exact | fixed code equals the original (whitespace-normalised) | strict; a different correct fix scores 0 here but 1 on compiles |
| code named | the reply mentions the right error code | a proxy for the explanation being on-topic |
| has code | the reply contains a ```rust block | format compliance |

Everything is reported overall and **per error code**, which shows where to add data.

## Reading results

- Fine-tuned ≫ base on *compiles*: working as intended.
- High *has code*, low *compiles*: the model copies the input. Add data or train longer.
- Good on E0425/E0308, bad on E0382/E0596: ownership and borrowing are the hard cases;
  add seeds that exercise them.
- Test files never appear in training (split by file), so these numbers measure generalisation to new code.
