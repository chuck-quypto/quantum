"""StimBench version 5: version 4 decoder tasks with bounds near the best decoders seen (25 December 2026)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "e04-stim-workflow-bench"))
import run as bench  # noqa: E402


def test_every_v5_task_has_a_frozen_reference_and_wrong_solution():
    tasks, expected_path = bench.suite("v5")
    built = tasks.build()
    assert {t.id for t in built} == set(json.loads(expected_path.read_text()))
    assert all(t.wrong and t.wrong != t.reference and t.check == "decoder_bound" for t in built)


def test_dec6t_bound_separates_exact_and_z_only_maximum_likelihood(tmp_path):
    tasks, expected_path = bench.suite("v5")
    task = next(t for t in tasks.build() if t.id == "dec-6t")
    expected = json.loads(expected_path.read_text())
    (tmp_path / "ref.py").write_text(task.reference)
    (tmp_path / "wrong.py").write_text(task.wrong)
    assert bench.grade(task, tmp_path / "ref.py", expected)["passed"]
    assert not bench.grade(task, tmp_path / "wrong.py", expected)["passed"]
