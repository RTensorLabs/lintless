# Lintless roadmap

## v1: pipeline (code done ✅)
- [x] rustc / cargo JSON diagnostics, `rustc --explain` summaries
- [x] 13 mutation operators, seed / project / clippy collection, split by file
- [x] LoRA / QLoRA fine-tuning with pause/resume
- [x] compile-based evaluation + baseline, `fix` command, adapter merge
- [ ] collect 2 000–10 000 samples (your seeds + your crates)
- [ ] train 0.5 B, evaluate vs base, record results here

## v2: quality
- [ ] more operators: lifetimes (E0106, E0597), borrow conflicts (E0499, E0502), trait bounds (E0277), missing match arms (E0004)
- [ ] clippy data from several crates
- [ ] 1.5 B QLoRA; compare with 0.5 B on the same test set
- [ ] multi-error files: fix, recompile, repeat (`fix --apply` in a loop)
- [ ] editor integration (a small LSP wrapper or a cargo subcommand `cargo lintless`)

## v3: back to FLAME
- [ ] fine-tune the FLAME 30 M Rust base model on the same data (same prompt format, plain text instead of a chat template)
- [ ] compare: 30 M from scratch vs 0.5 B pretrained + LoRA. Does a tiny domain model get anywhere?
- [ ] run Lintless inference inside FLAME (Rust) with no Python dependency
