# Lintless roadmap

## v1: pipeline (code done ✅)
- [x] rustc / cargo JSON diagnostics, `rustc --explain` summaries
- [x] 13 mutation operators, seed / project / clippy collection, split by file
- [x] prompt format with answer-only loss; full fine-tune of a FLAME run with FLAME's trainer (pausable)
- [x] compile-based evaluation + rustc-suggestion baseline, `fix` command
- [x] end-to-end test on CPU with a tiny FLAME base model
- [ ] collect 2 000–10 000 samples (your seeds + your crates), **while the base model trains**
- [ ] fine-tune `FLAME/runs/rust-30m-stage2`, evaluate, record the results here

## v2: quality
- [ ] more operators: lifetimes (E0106, E0597), borrow conflicts (E0499, E0502), trait bounds (E0277), missing match arms (E0004)
- [ ] clippy data from several crates
- [ ] multi-error files: fix, recompile, repeat (`fix --apply` in a loop)
- [ ] include compiler diagnostics in the FLAME pre-training corpus, so the base model has seen them
- [ ] editor integration (`cargo lintless`, or a small LSP wrapper)

## v3: runtime (together with FLAME)
- [ ] KV cache in FLAME → 10×+ faster generation
- [ ] memory-efficient attention → 2k–8k context (whole files instead of windows)
- [ ] quantised inference (int8) for running on weaker machines
