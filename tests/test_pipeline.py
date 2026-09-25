"""Fast tests (no model download, no GPU). Run: python -m pytest tests -q"""
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from lintless import diagnostics as dg
from lintless.collect import _seed_samples, split
from lintless.evaluate import splice
from lintless.mutations import all_mutations
from lintless.prompts import extract_code, messages

SEEDS = Path(__file__).resolve().parent.parent / "seeds"
needs_rustc = pytest.mark.skipif(shutil.which("rustc") is None, reason="rustc not installed")


def test_mutations_preserve_line_count():
    for f in SEEDS.glob("*.rs"):
        lines = f.read_text().split("\n")
        for m in all_mutations(lines):
            assert "\n" not in m.new_line
            assert 0 <= m.line < len(lines)


@needs_rustc
def test_seeds_compile_and_samples_are_consistent():
    recs = _seed_samples(SEEDS / "04_struct.rs", per_operator=3)
    assert recs, "expected at least one sample"
    original = (SEEDS / "04_struct.rs").read_text()
    for r in recs:
        assert r["code"].startswith("E")
        assert r["broken"] != r["fixed"]
        # splicing the reference fix back must compile
        assert not dg.errors(dg.check_file(splice(r["broken_file"], r["window"], r["fixed"])))
        assert splice(r["broken_file"], r["window"], r["fixed"]) == original
        assert "/tmp" not in r["rendered"]


def test_split_is_by_file(tmp_path):
    rows = [{"id": f"{f}-{i}", "file": f, "code": "E0308"} for f in "abcdefghijklmnopqrst" for i in range(3)]
    raw = tmp_path / "raw.jsonl"
    raw.write_text("\n".join(json.dumps(r) for r in rows))
    split([str(raw)], str(tmp_path / "out"), 0.2)
    train = [json.loads(l) for l in open(tmp_path / "out/train.jsonl")]
    test = [json.loads(l) for l in open(tmp_path / "out/test.jsonl")]
    assert test and train
    assert not ({r["file"] for r in train} & {r["file"] for r in test})


def test_prompt_and_extract():
    s = {"rendered": "error[E0384]: x", "broken": "let x = 1;", "fixed": "let mut x = 1;",
         "explanation": "E0384 ...", "location": "a.rs, lines 1-1"}
    m = messages(s)
    assert [x["role"] for x in m] == ["system", "user", "assistant"]
    assert extract_code(m[-1]["content"]) == "let mut x = 1;"
    assert len(messages(s, with_answer=False)) == 2


def test_pause_file_stops_training(tmp_path):
    transformers = pytest.importorskip("transformers")
    from lintless.pause import PauseControl

    p = PauseControl(str(tmp_path), max_minutes=None)
    control = SimpleNamespace(should_save=False, should_training_stop=False)
    p.on_step_end(None, None, control)
    assert not control.should_training_stop
    (tmp_path / "PAUSE").write_text("")
    p.on_step_end(None, None, control)
    assert control.should_training_stop and control.should_save
    assert not (tmp_path / "PAUSE").exists()
