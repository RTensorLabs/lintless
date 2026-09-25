"""Running rustc / cargo and parsing their JSON diagnostics.

Both `rustc --error-format=json` and `cargo check --message-format=json` emit one JSON object
per diagnostic. The fields we use:

* ``level``     "error" / "warning"
* ``code.code`` e.g. "E0384" or "clippy::needless_return"
* ``message``   one-line summary
* ``rendered``  the familiar human-readable output (what a user would paste)
* ``spans``     locations; ``is_primary`` marks the main one, and for machine-applicable
                suggestions ``suggested_replacement`` holds the fix (used for clippy data)
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path


@dataclass
class Diagnostic:
    level: str
    code: str
    message: str
    rendered: str
    file: str = ""
    line_start: int = 0
    line_end: int = 0
    raw: dict = field(default_factory=dict, repr=False)

    @staticmethod
    def from_json(d: dict) -> "Diagnostic":
        code = (d.get("code") or {}).get("code") or ""
        primary = next((s for s in d.get("spans", []) if s.get("is_primary")), None)
        return Diagnostic(
            level=d.get("level", ""),
            code=code,
            message=d.get("message", ""),
            rendered=(d.get("rendered") or "").rstrip(),
            file=primary.get("file_name", "") if primary else "",
            line_start=primary.get("line_start", 0) if primary else 0,
            line_end=primary.get("line_end", 0) if primary else 0,
            raw=d,
        )


def require_tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise SystemExit(f"`{name}` not found on PATH. Install Rust from https://rustup.rs first.")
    return path


def check_file(source: str, edition: str = "2021", timeout: int = 60, display_name: str = "main.rs") -> list[Diagnostic]:
    """Type-checks a standalone Rust program (no cargo) and returns its diagnostics.

    Paths in the output are rewritten to `display_name` so no temp directories leak into data."""
    rustc = require_tool("rustc")
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "main.rs"
        src.write_text(source, encoding="utf-8")
        proc = subprocess.run(
            [rustc, "--edition", edition, "--error-format=json", "--emit=metadata",
             "--crate-type", "bin", "-o", str(Path(tmp) / "out.rmeta"), str(src)],
            capture_output=True, text=True, timeout=timeout,
        )
    diags = _parse_lines(proc.stderr.splitlines(), key=None)
    for d in diags:
        d.rendered = d.rendered.replace(str(src), display_name)
        d.file = display_name
    return diags


def check_cargo(project_dir: str | os.PathLike, clippy: bool = False, timeout: int = 600) -> list[Diagnostic]:
    """Runs `cargo check` (or `cargo clippy`) in a project and returns its diagnostics."""
    cargo = require_tool("cargo")
    cmd = [cargo, "clippy" if clippy else "check", "--message-format=json", "--quiet", "--all-targets"]
    proc = subprocess.run(cmd, cwd=project_dir, capture_output=True, text=True, timeout=timeout)
    return _parse_lines(proc.stdout.splitlines(), key="message")


def _parse_lines(lines: list[str], key: str | None) -> list[Diagnostic]:
    out = []
    for line in lines:
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if key is not None:
            if d.get("reason") != "compiler-message":
                continue
            d = d[key]
        if d.get("level") in ("error", "warning") and d.get("message"):
            if d.get("message", "").startswith("aborting due to") or "warnings emitted" in d.get("message", ""):
                continue
            out.append(Diagnostic.from_json(d))
    return out


def errors(diags: list[Diagnostic]) -> list[Diagnostic]:
    return [d for d in diags if d.level == "error"]


@lru_cache(maxsize=None)
def explain(code: str) -> str:
    """First paragraph of `rustc --explain CODE` (empty for codes without an explanation)."""
    if not code.startswith("E"):
        return ""
    try:
        proc = subprocess.run([require_tool("rustc"), "--explain", code], capture_output=True, text=True, timeout=30)
    except Exception:
        return ""
    text = proc.stdout.strip()
    for para in text.split("\n\n"):
        para = para.strip()
        if para and not para.startswith("#") and not para.startswith("```") and not para.lower().startswith("erroneous code"):
            return " ".join(para.split())
    return ""
