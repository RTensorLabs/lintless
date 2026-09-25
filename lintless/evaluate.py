"""Evaluation on the held-out test set.

Metrics (per sample, then averaged — also broken down by error code):
* ``compiles``     the model's fixed code, spliced back into the file, type-checks with rustc
                   (seed samples only — the strongest, objective metric)
* ``exact``        fixed code equals the original code (whitespace-normalised)
* ``code_named``   the explanation mentions the right error code (e.g. E0382)
* ``has_code``     the reply contains a ```rust block at all

Always evaluate the *base model without the adapter* too (``--no-adapter``): that is the
baseline the fine-tune must beat.
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

from . import diagnostics as dg
from .infer import Fixer
from .train import load_jsonl


def _norm(s: str) -> str:
    return "\n".join(line.rstrip() for line in s.strip().splitlines())


def splice(broken_file: str, window: list[int], new_code: str) -> str:
    lines = broken_file.split("\n")
    lo, hi = window
    return "\n".join(lines[:lo] + new_code.split("\n") + lines[hi:])


def evaluate(base_model: str, adapter: str | None, test_file: str, out_dir: str, limit: int | None = None,
             load_in_4bit: bool = False) -> dict:
    rows = load_jsonl(test_file)[: limit or None]
    fixer = Fixer(base_model, adapter, load_in_4bit)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results, t0 = [], time.time()
    for i, r in enumerate(rows):
        reply, code = fixer.fix(r)
        res = {
            "id": r["id"], "code": r["code"], "mutation": r["mutation"],
            "has_code": code is not None,
            "exact": code is not None and _norm(code) == _norm(r["fixed"]),
            "code_named": bool(r["code"]) and r["code"] in reply,
            "compiles": None,
        }
        if code is not None and "broken_file" in r:
            res["compiles"] = not dg.errors(dg.check_file(splice(r["broken_file"], r["window"], code)))
        res["reply"] = reply
        results.append(res)
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(rows)} ({(time.time() - t0) / (i + 1):.1f}s/sample)")
    summary = summarize(results)
    tag = "adapter" if adapter else "base"
    (out / f"eval_{tag}.jsonl").write_text("\n".join(json.dumps(x) for x in results) + "\n")
    (out / f"eval_{tag}_summary.json").write_text(json.dumps(summary, indent=2))
    print_summary(summary, tag)
    return summary


def summarize(results: list[dict]) -> dict:
    def agg(rs):
        comp = [r["compiles"] for r in rs if r["compiles"] is not None]
        return {
            "n": len(rs),
            "compiles": sum(comp) / len(comp) if comp else None,
            "exact": sum(r["exact"] for r in rs) / max(1, len(rs)),
            "code_named": sum(r["code_named"] for r in rs) / max(1, len(rs)),
            "has_code": sum(r["has_code"] for r in rs) / max(1, len(rs)),
        }
    by_code = defaultdict(list)
    for r in results:
        by_code[r["code"] or "-"].append(r)
    return {"overall": agg(results), "by_code": {k: agg(v) for k, v in sorted(by_code.items())}}


def print_summary(s: dict, tag: str) -> None:
    pct = lambda x: "–" if x is None else f"{100 * x:.1f}%"
    o = s["overall"]
    print(f"\n[{tag}] n={o['n']}  compiles {pct(o['compiles'])}  exact {pct(o['exact'])}  "
          f"code named {pct(o['code_named'])}  has code {pct(o['has_code'])}")
    print("| code | n | compiles | exact |\n|---|---:|---:|---:|")
    for k, v in s["by_code"].items():
        print(f"| {k} | {v['n']} | {pct(v['compiles'])} | {pct(v['exact'])} |")
