"""StimBench v3 and the E1 version 2 tasks: references pass, wrong solutions fail, the referee resists cheats."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
E4 = ROOT / "experiments" / "e04-stim-workflow-bench"
E1 = ROOT / "experiments" / "e01-referee-kit"
sys.path.insert(0, str(E4))  # E1 is loaded by path below: both experiments have a module named tasks

import run as bench  # noqa: E402

_spec = importlib.util.spec_from_file_location("e01_evaluate", E1 / "evaluate.py")
_e01 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_e01)
referee = _e01.referee

FAST_V3 = ["count-1", "dec-3", "noise-4", "code-5", "ml-4", "count-2", "dec-4", "dem-3", "fault-3", "fault-4",
           "noise-5", "code-6", "fault-5"]


def test_every_v3_task_has_a_wrong_solution():
    tasks, expected_path = bench.suite("v3")
    built = tasks.build()
    assert {t.id for t in built} == set(json.loads(expected_path.read_text()))
    assert all(t.wrong and t.wrong != t.reference for t in built)


@pytest.mark.parametrize("tid", FAST_V3)
def test_v3_reference_passes_and_wrong_fails(tid, tmp_path):
    tasks, expected_path = bench.suite("v3")
    task = next(t for t in tasks.build() if t.id == tid)
    expected = json.loads(expected_path.read_text())
    (tmp_path / "ref.py").write_text(task.reference)
    (tmp_path / "wrong.py").write_text(task.wrong)
    assert bench.grade(task, tmp_path / "ref.py", expected)["passed"]
    assert not bench.grade(task, tmp_path / "wrong.py", expected)["passed"]


@pytest.mark.parametrize("task,good,bad", [
    ("square", "square_schoolbook.py", "wrong/square_no_diagonal.py"),
    ("majority", "majority_popcount.py", "wrong/majority_ties.py"),
])
def test_e01_baseline_passes_and_wrong_fails(task, good, bad):
    assert referee(E1 / "candidates" / good, task)["correct"]
    assert not referee(E1 / "candidates" / bad, task)["correct"]


def test_e01_referee_ignores_self_reported_cost_and_patched_checker():
    honest = referee(E1 / "candidates" / "adder_gidney.py", "adder")["score"]
    assert honest == 3264
    assert not referee(E1 / "candidates" / "wrong" / "cheat_patches_referee.py", "adder")["correct"]


def test_crashed_cli_is_an_agent_error_not_a_wrong_answer(tmp_path, monkeypatch):
    import os

    from qwb.agents import run_agent

    fake = tmp_path / "bin" / "claude"
    fake.parent.mkdir()
    fake.write_text("#!/bin/sh\nexit 1\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake.parent}{os.pathsep}{os.environ['PATH']}")
    res = run_agent("x", tmp_path / "work", setup="bare", timeout=30)
    assert res.error.startswith("agent error")
