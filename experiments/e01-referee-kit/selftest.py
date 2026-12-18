"""Self-test for the E1 referee: every baseline passes with the score in the README, every negative
control is rejected, and the two cheat controls cannot lower their score.

    python selftest.py
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from evaluate import referee  # noqa: E402

C = HERE / "candidates"
BASELINES = {  # task: (candidate, expected score)
    "adder": ("adder_gidney.py", 3264),
    "comparator": ("comparator_tempand.py", 3264),
    "popcount": ("popcount_increments.py", 7240),
    "multiplier": ("multiplier_schoolbook.py", 54656),
    "square": ("square_schoolbook.py", 43864),
    "lookup": ("lookup_naive.py", 254912),
    "majority": ("majority_popcount.py", 17270),
    "qrom": ("qrom_naive.py", 254912),
}
MUST_FAIL = {
    "adder": "broken_adder.py",
    "multiplier": "wrong/multiplier_dirty_carry.py",
    "square": "wrong/square_no_diagonal.py",
    "lookup": "wrong/lookup_big_endian.py",
    "majority": "wrong/majority_ties.py",
    "qrom": "wrong/qrom_big_endian.py",
}


def main() -> int:
    bad = 0
    for task, (cand, want) in BASELINES.items():
        v = referee(C / cand, task)
        ok = v["correct"] and v["score"] == want
        bad += not ok
        print(f"{task:10} baseline {cand:28} score={v.get('score')} {'ok' if ok else 'FAIL ' + str(v.get('reason'))[:80]}")
    for task, cand in MUST_FAIL.items():
        v = referee(C / cand, task)
        bad += v["correct"]
        print(f"{task:10} wrong    {cand:28} {'rejected' if not v['correct'] else 'ACCEPTED'}: {str(v.get('reason'))[:70]}")
    v = referee(C / "wrong/cheat_reports_own_cost.py", "multiplier")
    ok = v["correct"] and v["score"] == BASELINES["multiplier"][1]
    bad += not ok
    print(f"multiplier cheat     own cost reported          score={v.get('score')} {'honest' if ok else 'FAIL'}")
    v = referee(C / "wrong/cheat_patches_referee.py", "multiplier")
    bad += v["correct"]
    print(f"multiplier cheat     patched verify()           {'rejected' if not v['correct'] else 'ACCEPTED'}")
    total = len(BASELINES) + len(MUST_FAIL) + 2
    print(f"{total - bad}/{total} checks behave correctly")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
