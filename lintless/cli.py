"""Command-line interface: `python -m lintless <command> --help`."""
from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser(prog="lintless", description="Explain and fix Rust compiler errors with a small model.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("collect-seeds", help="mutate standalone .rs programs and record rustc errors")
    s.add_argument("--seeds", default="seeds")
    s.add_argument("--out", default="data/raw/seeds.jsonl")
    s.add_argument("--per-operator", type=int, default=6)
    s.add_argument("--workers", type=int, default=4)

    s = sub.add_parser("collect-project", help="mutate a cargo project and record `cargo check` errors")
    s.add_argument("project")
    s.add_argument("--out", required=True)
    s.add_argument("--per-operator", type=int, default=3)
    s.add_argument("--max-samples", type=int, default=2000)

    s = sub.add_parser("collect-clippy", help="clippy lints with machine-applicable fixes from a cargo project")
    s.add_argument("project")
    s.add_argument("--out", required=True)

    s = sub.add_parser("split", help="merge raw files and split train/test by source file")
    s.add_argument("inputs", nargs="+")
    s.add_argument("--out", default="data")
    s.add_argument("--test-fraction", type=float, default=0.1)

    s = sub.add_parser("train", help="LoRA fine-tune (pausable; rerun to resume)")
    s.add_argument("--config", default="configs/qwen-0.5b.toml")
    s.add_argument("--max-minutes", type=float)
    s.add_argument("--fresh", action="store_true")

    s = sub.add_parser("evaluate", help="evaluate on the test set (compiles / exact / code named)")
    s.add_argument("--base", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    s.add_argument("--adapter", help="LoRA adapter dir (omit together with --no-adapter for the baseline)")
    s.add_argument("--no-adapter", action="store_true")
    s.add_argument("--test", default="data/test.jsonl")
    s.add_argument("--out", default="runs/eval")
    s.add_argument("--limit", type=int)
    s.add_argument("--4bit", dest="four_bit", action="store_true")

    s = sub.add_parser("fix", help="explain and fix the first error in a Rust file")
    s.add_argument("file")
    s.add_argument("--base", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    s.add_argument("--adapter", default="runs/lintless-0.5b/final")
    s.add_argument("--cargo-dir", help="check with cargo in this project instead of plain rustc")
    s.add_argument("--apply", action="store_true", help="write the fix (a .bak backup is kept)")
    s.add_argument("--4bit", dest="four_bit", action="store_true")

    s = sub.add_parser("merge", help="merge a LoRA adapter into the base model (for export/deployment)")
    s.add_argument("--base", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    s.add_argument("--adapter", default="runs/lintless-0.5b/final")
    s.add_argument("--out", default="runs/lintless-0.5b/merged")

    a = ap.parse_args()
    if a.cmd == "collect-seeds":
        from .collect import collect_seeds
        _mkparent(a.out)
        collect_seeds(a.seeds, a.out, a.per_operator, a.workers)
    elif a.cmd == "collect-project":
        from .collect import collect_project
        _mkparent(a.out)
        collect_project(a.project, a.out, a.per_operator, a.max_samples)
    elif a.cmd == "collect-clippy":
        from .collect import collect_clippy
        _mkparent(a.out)
        collect_clippy(a.project, a.out)
    elif a.cmd == "split":
        from .collect import split
        split(a.inputs, a.out, a.test_fraction)
    elif a.cmd == "train":
        from .config import load
        from .train import train
        train(load(a.config), a.max_minutes, a.fresh)
    elif a.cmd == "evaluate":
        from .evaluate import evaluate
        if not a.adapter and not a.no_adapter:
            raise SystemExit("pass --adapter DIR, or --no-adapter to evaluate the base model (baseline)")
        evaluate(a.base, None if a.no_adapter else a.adapter, a.test, a.out, a.limit, a.four_bit)
    elif a.cmd == "fix":
        from .fix import fix_file
        fix_file(a.file, a.base, a.adapter, a.cargo_dir, a.apply, a.four_bit)
    elif a.cmd == "merge":
        from peft import PeftModel
        from .train import load_model_and_tokenizer
        model, tok, _ = load_model_and_tokenizer(a.base, False, for_training=False)
        merged = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
        merged.save_pretrained(a.out)
        tok.save_pretrained(a.out)
        print(f"merged model saved to {a.out}")


def _mkparent(path: str) -> None:
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    main()
