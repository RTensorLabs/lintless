"""Mutation operators: turn *correct* Rust code into code with a realistic mistake.

The core data trick of Lintless: we never need hand-labelled data. Take code that compiles,
break it the way people really break it, let rustc produce the diagnostic, and the original
code is the fix. Every operator changes exactly one line and never adds/removes lines, so the
broken and fixed snippets line up.

Each operator yields ``Mutation(line_index, new_line, hint)``; ``hint`` becomes the "how to fix"
part of the training explanation.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Iterator


@dataclass
class Mutation:
    name: str
    line: int
    new_line: str
    hint: str


Operator = Callable[[list[str]], Iterator[Mutation]]
OPERATORS: dict[str, Operator] = {}


def operator(fn: Operator) -> Operator:
    OPERATORS[fn.__name__] = fn
    return fn


def _code_lines(lines: list[str]) -> Iterator[tuple[int, str]]:
    for i, line in enumerate(lines):
        s = line.strip()
        if s.startswith("//") or s.startswith("#[") or not s:
            continue
        yield i, line


@operator
def remove_mut(lines):
    for i, line in _code_lines(lines):
        m = re.search(r"\blet mut (\w+)", line)
        if m:
            yield Mutation("remove_mut", i, line.replace("let mut ", "let ", 1),
                           f"`{m.group(1)}` is modified later, so it must be declared mutable: `let mut {m.group(1)}`.")


@operator
def remove_mut_self(lines):
    for i, line in _code_lines(lines):
        if "&mut self" in line:
            yield Mutation("remove_mut_self", i, line.replace("&mut self", "&self", 1),
                           "this method modifies the value, so it must take `&mut self` instead of `&self`.")


@operator
def mut_borrow_to_shared(lines):
    for i, line in _code_lines(lines):
        for m in re.finditer(r"&mut (\w+)", line):
            if m.group(1) == "self":
                continue
            new = line[: m.start()] + "&" + m.group(1) + line[m.end():]
            yield Mutation("mut_borrow_to_shared", i, new,
                           f"the callee needs to modify `{m.group(1)}`, so pass a mutable reference: `&mut {m.group(1)}`.")
            break


@operator
def drop_borrow_in_call(lines):
    for i, line in _code_lines(lines):
        m = re.search(r"(\w+)\(&(\w+)\)", line)
        if m and not line.lstrip().startswith("fn "):
            new = line[: m.start()] + f"{m.group(1)}({m.group(2)})" + line[m.end():]
            yield Mutation("drop_borrow_in_call", i, new,
                           f"`{m.group(1)}` expects a reference, so borrow the argument: `{m.group(1)}(&{m.group(2)})`.")


@operator
def drop_clone(lines):
    for i, line in _code_lines(lines):
        if ".clone()" in line:
            yield Mutation("drop_clone", i, line.replace(".clone()", "", 1),
                           "the value is used again after this point, so pass a copy with `.clone()` (or borrow it) instead of moving it.")


@operator
def string_from_to_literal(lines):
    for i, line in _code_lines(lines):
        m = re.search(r'String::from\(("[^"]*")\)', line)
        if m:
            new = line[: m.start()] + m.group(1) + line[m.end():]
            yield Mutation("string_from_to_literal", i, new,
                           f"a `String` is expected but `{m.group(1)}` is a `&str`; convert it with `String::from({m.group(1)})` or `.to_string()`.")


@operator
def drop_to_string(lines):
    for i, line in _code_lines(lines):
        if ".to_string()" in line:
            yield Mutation("drop_to_string", i, line.replace(".to_string()", "", 1),
                           "the types do not match; convert the value with `.to_string()`.")


@operator
def remove_question_mark(lines):
    for i, line in _code_lines(lines):
        if re.search(r"\)\?", line):
            yield Mutation("remove_question_mark", i, re.sub(r"\)\?", ")", line, count=1),
                           "the call returns a `Result`; use `?` to propagate the error and get the inner value.")


@operator
def typo_identifier(lines):
    declared = []
    for i, line in _code_lines(lines):
        for m in re.finditer(r"\blet (?:mut )?(\w+)", line):
            declared.append((i, m.group(1)))
    for decl_line, name in declared:
        if len(name) < 3 or name == "_":
            continue
        for i in range(decl_line + 1, len(lines)):
            m = re.search(rf"\b{name}\b", lines[i])
            if m and not lines[i].strip().startswith("//"):
                typo = name[:-1] if len(name) > 3 else name + "s"
                new = lines[i][: m.start()] + typo + lines[i][m.end():]
                yield Mutation("typo_identifier", i, new,
                               f"`{typo}` is not defined here; the variable is called `{name}`.")
                break


@operator
def remove_use(lines):
    for i, line in _code_lines(lines):
        if line.startswith("use ") and line.rstrip().endswith(";"):
            yield Mutation("remove_use", i, "",
                           f"the item is not in scope; add the import `{line.strip()}`.")


@operator
def int_type_swap(lines):
    for i, line in _code_lines(lines):
        m = re.search(r":\s*(i32|i64|u32|usize|f64)\b", line)
        if m:
            other = {"i32": "u64", "i64": "i32", "u32": "i64", "usize": "u32", "f64": "i32"}[m.group(1)]
            new = line[: m.start(1)] + other + line[m.end(1):]
            yield Mutation("int_type_swap", i, new,
                           f"the value has type `{m.group(1)}` elsewhere, so the annotation must be `{m.group(1)}`, not `{other}`.")


@operator
def iterate_by_value(lines):
    for i, line in _code_lines(lines):
        m = re.search(r"\bin &(\w+)", line)
        if m and "for " in line:
            new = line[: m.start()] + f"in {m.group(1)}" + line[m.end():]
            yield Mutation("iterate_by_value", i, new,
                           f"`for x in {m.group(1)}` moves `{m.group(1)}` into the loop; iterate over a reference (`&{m.group(1)}`) to keep using it.")


@operator
def remove_return_value(lines):
    # `Ok(x)` at the end of a function → `x` (mismatched types)
    for i, line in _code_lines(lines):
        m = re.match(r"^(\s*)Ok\((.+)\)\s*$", line)
        if m:
            yield Mutation("remove_return_value", i, f"{m.group(1)}{m.group(2)}",
                           "the function returns a `Result`, so the success value must be wrapped: `Ok(...)`.")


def all_mutations(lines: list[str], names: list[str] | None = None, per_operator: int = 6) -> list[Mutation]:
    out = []
    for name, op in OPERATORS.items():
        if names and name not in names:
            continue
        for k, m in enumerate(op(lines)):
            if k >= per_operator:
                break
            if m.new_line != lines[m.line]:
                out.append(m)
    return out
