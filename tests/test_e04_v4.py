"""StimBench version 4: decoder tasks graded against a bound (25 December 2026)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "e04-stim-workflow-bench"))
import run as bench  # noqa: E402

FAST_V4 = ["dec-6", "dec-8", "dec-9"]


def test_every_v4_task_has_a_wrong_solution():
    tasks, expected_path = bench.suite("v4")
    built = tasks.build()
    assert {t.id for t in built} == set(json.loads(expected_path.read_text()))
    assert all(t.wrong and t.wrong != t.reference and t.check == "decoder_bound" for t in built)


@pytest.mark.parametrize("tid", FAST_V4)
def test_v4_reference_passes_and_wrong_fails(tid, tmp_path):
    tasks, expected_path = bench.suite("v4")
    task = next(t for t in tasks.build() if t.id == tid)
    expected = json.loads(expected_path.read_text())
    (tmp_path / "ref.py").write_text(task.reference)
    (tmp_path / "wrong.py").write_text(task.wrong)
    assert bench.grade(task, tmp_path / "ref.py", expected)["passed"]
    assert not bench.grade(task, tmp_path / "wrong.py", expected)["passed"]


def test_two_observable_decoder_must_return_both_columns(tmp_path):
    tasks, expected_path = bench.suite("v4")
    task = next(t for t in tasks.build() if t.id == "dec-6")
    (tmp_path / "one.py").write_text(task.wrong.replace("return m.decode_batch(dets)", "return m.decode_batch(dets)[:, 0]"))
    assert not bench.grade(task, tmp_path / "one.py", json.loads(expected_path.read_text()))["passed"]
