"""`lintless fix FILE.rs` — explain and fix the first compiler error in a file."""
from __future__ import annotations

import shutil
from pathlib import Path

from . import diagnostics as dg
from .collect import window_for
from .evaluate import splice
from .infer import Fixer


def fix_file(path: str, base_model: str, adapter: str | None, cargo_dir: str | None = None,
             apply: bool = False, load_in_4bit: bool = False) -> int:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if cargo_dir:
        diags = [d for d in dg.errors(dg.check_cargo(cargo_dir)) if Path(d.file).name == p.name]
    else:
        diags = dg.errors(dg.check_file(text, display_name=p.name))
    if not diags:
        print("no compiler errors — nothing to fix 🎉")
        return 0
    d = diags[0]
    lines = text.split("\n")
    lo, hi = window_for(len(lines), d.line_start or 1, d.line_end or 1)
    sample = {"rendered": d.rendered, "broken": "\n".join(lines[lo:hi]), "location": f"{p.name}, lines {lo + 1}-{hi}"}
    print(d.rendered, "\n")
    reply, code = Fixer(base_model, adapter, load_in_4bit).fix(sample)
    print(reply)
    if apply and code is not None:
        backup = p.with_suffix(p.suffix + ".bak")
        shutil.copy(p, backup)
        new_text = splice(text, [lo, hi], code)
        p.write_text(new_text, encoding="utf-8")
        remaining = len(dg.errors(dg.check_file(new_text))) if not cargo_dir else len(dg.errors(dg.check_cargo(cargo_dir)))
        print(f"\napplied to {p} (backup: {backup}); {remaining} error(s) remain")
    return len(diags)
