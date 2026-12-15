"""StimBench v2: every task has a wrong solution, and fast tasks grade as designed."""
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1] / "experiments" / "e04-stim-workflow-bench"
sys.path.insert(0, str(HERE))

import run as bench  # noqa: E402

FAST = ["code-2", "code-3", "noise-3", "fault-1", "fault-2", "size-2", "dem-1"]


def test_every_v2_task_has_a_wrong_solution():
    tasks, expected_path = bench.suite("v2")
    built = tasks.build()
    expected = json.loads(expected_path.read_text())
    assert 15 <= len(built) <= 20
    assert all(t.wrong and t.wrong != t.reference for t in built)
    assert {t.id for t in built} == set(expected)


@pytest.mark.parametrize("tid", FAST)
def test_reference_passes_and_wrong_fails(tid, tmp_path):
    tasks, expected_path = bench.suite("v2")
    task = next(t for t in tasks.build() if t.id == tid)
    expected = json.loads(expected_path.read_text())
    (tmp_path / "ref.py").write_text(task.reference)
    (tmp_path / "wrong.py").write_text(task.wrong)
    assert bench.grade(task, tmp_path / "ref.py", expected)["passed"]
    assert not bench.grade(task, tmp_path / "wrong.py", expected)["passed"]
