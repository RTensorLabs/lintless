# Lintless documentation

| doc | contents |
|---|---|
| [architecture.md](architecture.md) | how Lintless is built and how data flows, from making examples to `fix` (diagrams) |
| [end-to-end-guide.md](end-to-end-guide.md) | **start here**: beginner-friendly, every step in order: build → test → data → fine-tuning (explained) → evaluate → decide (30 M enough?) → use |
| [developer-guide.md](developer-guide.md) | **the code**: tour, data flow, design decisions and why, practices, build/verification log, how to extend |
| [data-pipeline.md](data-pipeline.md) | how samples are generated, the record format, mutation operators, getting more data |
| [finetuning.md](finetuning.md) | the prompt format, fine-tuning the FLAME base model, settings, memory, time, pausing |
| [evaluation.md](evaluation.md) | metrics, the rustc-suggestion baseline, how to read results |
| [roadmap.md](roadmap.md) | what's done and what's next |

Background: `FLAME/docs/research-notes.md` (Phase 5: base model → diagnostic data → instruction tuning → Lintless).
