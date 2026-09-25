"""Dataset collection.

Three sources, all producing the same JSONL record format:

1. ``seeds``   standalone .rs programs (like ./seeds): each mutation is type-checked with rustc.
               Fast (~0.1–0.5 s per sample) and fully verifiable (eval can re-compile fixes).
2. ``project`` a whole cargo project: each mutation is applied in a scratch copy and checked
               with ``cargo check``. Slower (1–5 s per sample) but real-world code.
3. ``clippy``  a cargo project's clippy lints with machine-applicable suggestions: the
               suggestion *is* the fix. No mutation needed.

Record fields: id, source, mutation, code, message, rendered, broken, fixed, explanation,
location, file, window [start, end) (0-based line range), and for seeds the full broken file
(``broken_file``) so evaluation can splice a model's fix back in and compile it.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import diagnostics as dg
from .mutations import all_mutations
from .prompts import build_explanation

WINDOW = 20        # lines of context on each side of the error
WHOLE_FILE = 60    # files up to this many lines are shown whole


def window_for(n_lines: int, line_start: int, line_end: int) -> tuple[int, int]:
    if n_lines <= WHOLE_FILE:
        return 0, n_lines
    lo = max(0, line_start - 1 - WINDOW)
    hi = min(n_lines, line_end + WINDOW)
    return lo, hi


def make_record(source, mutation, diag, orig_lines, broken_lines, file_label, hint, extra=None):
    lo, hi = window_for(len(orig_lines), diag.line_start or 1, diag.line_end or 1)
    broken = "\n".join(broken_lines[lo:hi])
    fixed = "\n".join(orig_lines[lo:hi])
    rid = hashlib.sha1(f"{file_label}|{mutation}|{broken}".encode()).hexdigest()[:12]
    rec = {
        "id": rid,
        "source": source,
        "mutation": mutation,
        "code": diag.code,
        "message": diag.message,
        "rendered": diag.rendered,
        "broken": broken,
        "fixed": fixed,
        "explanation": build_explanation(diag.code, diag.message, hint, dg.explain(diag.code)),
        "location": f"{Path(file_label).name}, lines {lo + 1}-{hi}",
        "file": str(file_label),
        "window": [lo, hi],
    }
    if extra:
        rec.update(extra)
    return rec


def _seed_samples(path: Path, per_operator: int) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    if dg.errors(dg.check_file(text)):
        print(f"  skip {path} (does not compile on its own)")
        return []
    out = []
    for m in all_mutations(lines, per_operator=per_operator):
        broken_lines = list(lines)
        broken_lines[m.line] = m.new_line
        broken_text = "\n".join(broken_lines)
        errs = dg.errors(dg.check_file(broken_text, display_name=path.name))
        if not errs:
            continue  # the mutation happened to still compile — not a training example
        out.append(make_record("seed", m.name, errs[0], lines, broken_lines, str(path), m.hint, {"broken_file": broken_text}))
    return out


def collect_seeds(seed_dir: str, out_path: str, per_operator: int = 6, workers: int = 4) -> int:
    files = sorted(Path(seed_dir).rglob("*.rs"))
    if not files:
        raise SystemExit(f"no .rs files under {seed_dir}")
    t0 = time.time()
    n = 0
    with open(out_path, "w", encoding="utf-8") as f, ThreadPoolExecutor(workers) as pool:
        for path, recs in zip(files, pool.map(lambda p: _seed_samples(p, per_operator), files)):
            for r in recs:
                f.write(json.dumps(r) + "\n")
            n += len(recs)
            print(f"  {path.name}: {len(recs)} samples")
    print(f"wrote {n} samples from {len(files)} files to {out_path} in {time.time() - t0:.0f}s")
    return n


def collect_project(project: str, out_path: str, per_operator: int = 3, max_samples: int = 2000) -> int:
    """Mutates files of a cargo project one at a time and records `cargo check` errors."""
    src = Path(project).resolve()
    if not (src / "Cargo.toml").exists():
        raise SystemExit(f"{src} is not a cargo project")
    n = 0
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / src.name
        shutil.copytree(src, work, ignore=shutil.ignore_patterns("target", ".git"))
        # share the build cache with a persistent target dir so every check is incremental
        target = src / "target" / "lintless-check"
        import os
        os.environ["CARGO_TARGET_DIR"] = str(target)
        if dg.errors(dg.check_cargo(work)):
            raise SystemExit("the project does not compile cleanly; fix it first")
        with open(out_path, "w", encoding="utf-8") as f:
            for rs in sorted(work.rglob("*.rs")):
                original = rs.read_text(encoding="utf-8")
                lines = original.split("\n")
                rel = rs.relative_to(work)
                for m in all_mutations(lines, per_operator=per_operator):
                    if n >= max_samples:
                        break
                    broken_lines = list(lines)
                    broken_lines[m.line] = m.new_line
                    rs.write_text("\n".join(broken_lines), encoding="utf-8")
                    try:
                        errs = [d for d in dg.errors(dg.check_cargo(work)) if d.file and Path(d.file).name == rs.name]
                    finally:
                        rs.write_text(original, encoding="utf-8")
                    if errs:
                        f.write(json.dumps(make_record("project", m.name, errs[0], lines, broken_lines, str(rel), m.hint)) + "\n")
                        n += 1
                        if n % 25 == 0:
                            print(f"  {n} samples ({time.time() - t0:.0f}s)")
    print(f"wrote {n} samples to {out_path} in {time.time() - t0:.0f}s")
    return n


def collect_clippy(project: str, out_path: str) -> int:
    """Clippy warnings whose suggestions are machine-applicable become (broken, fixed) pairs."""
    root = Path(project).resolve()
    diags = [d for d in dg.check_cargo(root, clippy=True) if d.level == "warning" and d.code.startswith("clippy::")]
    n = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for d in diags:
            edits = []
            for child in d.raw.get("children", []):
                for s in child.get("spans", []):
                    if s.get("suggested_replacement") is not None and s.get("suggestion_applicability") == "MachineApplicable":
                        edits.append(s)
            if not edits or len({s["file_name"] for s in edits}) != 1:
                continue
            path = root / edits[0]["file_name"]
            text = path.read_text(encoding="utf-8")
            fixed = apply_edits(text, edits)
            lines, fixed_lines = text.split("\n"), fixed.split("\n")
            if len(lines) != len(fixed_lines):
                continue  # keep only line-preserving fixes so windows line up
            hint = d.raw["children"][0]["message"] if d.raw.get("children") else "apply clippy's suggestion"
            rec = make_record("clippy", d.code, d, fixed_lines, lines, edits[0]["file_name"], hint)
            f.write(json.dumps(rec) + "\n")
            n += 1
    print(f"wrote {n} clippy samples to {out_path}")
    return n


def apply_edits(text: str, spans: list[dict]) -> str:
    b = text.encode("utf-8")
    for s in sorted(spans, key=lambda s: s["byte_start"], reverse=True):
        b = b[: s["byte_start"]] + s["suggested_replacement"].encode("utf-8") + b[s["byte_end"]:]
    return b.decode("utf-8")


def split(inputs: list[str], out_dir: str, test_fraction: float = 0.1, seed: str = "lintless") -> None:
    """Train/test split *by source file*, so the test set contains code the model never saw."""
    records, seen = [], set()
    for p in inputs:
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if r["id"] not in seen:
                seen.add(r["id"])
                records.append(r)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    buckets = int(round(1 / test_fraction)) if test_fraction > 0 else 0
    train, test = [], []
    for r in records:
        h = int(hashlib.sha1(f"{seed}|{r['file']}".encode()).hexdigest(), 16)
        (test if buckets and h % buckets == 0 else train).append(r)
    if not test and len(records) > 10:
        # tiny corpora: make sure there is *something* to evaluate on
        files = sorted({r["file"] for r in records})
        held = set(files[:: max(2, buckets or 10)])
        test = [r for r in records if r["file"] in held]
        train = [r for r in records if r["file"] not in held]
    for name, rows in (("train", train), ("test", test)):
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    codes = {}
    for r in train:
        codes[r["code"]] = codes.get(r["code"], 0) + 1
    print(f"train: {len(train)}  test: {len(test)}  (test files never appear in train)")
    print("most common codes in train:", ", ".join(f"{c or '-'}×{k}" for c, k in sorted(codes.items(), key=lambda x: -x[1])[:10]))
