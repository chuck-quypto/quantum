"""StimBench version 6: distance-7 decoder tasks with Tesseract references (25 December 2026).

Grading these takes minutes, so the tests only check the structure; `run.py --suite v6 --self-test` (with the
`decoders` extra installed) checks that each reference passes and each wrong solution fails.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "e04-stim-workflow-bench"))
import run as bench  # noqa: E402


def test_every_v6_task_has_a_reference_and_wrong_solution():
    tasks, expected_path = bench.suite("v6")
    built = tasks.build()
    assert {t.id for t in built} == set(json.loads(expected_path.read_text()))
    assert all(t.wrong and t.wrong != t.reference and t.check == "decoder_bound" for t in built)
    assert all("tesseract" in t.reference and "tesseract" not in t.prompt.lower() for t in built)


def test_graded_score_uses_ledger_cost_and_regrades():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "e04-stim-workflow-bench"))
    import graded

    res = graded.graded(["v6"])
    fable = res["v6"]["claude-fable-5-2"]
    assert fable["answers"] == 4 and fable["passed"] == 4  # the 4-physical-core re-grade replaces the failed row
    assert fable["usd"] > 6  # rerun rows have no cost of their own; the ledger has it
