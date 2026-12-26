"""E1 search loop: a reply that repeats an earlier candidate is flagged, and does not enter the archive again."""
import json
import sys
from pathlib import Path

import pytest

E01 = Path(__file__).resolve().parents[1] / "experiments" / "e01-referee-kit"


@pytest.fixture(autouse=True)
def _restore_modules():
    # E1 and E4 both have a module named `tasks`: put back whatever was imported before this test.
    saved = {n: sys.modules.get(n) for n in ("search", "tasks", "evaluate")}
    yield
    for n, m in saved.items():
        if m is None:
            sys.modules.pop(n, None)
        else:
            sys.modules[n] = m


def run(monkeypatch, tmp_path, replies, seeds=()):
    monkeypatch.syspath_prepend(str(E01))
    for name in ("search", "tasks", "evaluate"):
        sys.modules.pop(name, None)
    import search

    monkeypatch.setattr(search, "REPO", tmp_path)
    (tmp_path / "results").mkdir()
    prompts, left = [], iter(replies)

    def call(proposer, prompt, timeout):
        prompts.append(prompt)
        return next(left), {"usd": 0.1, "tokens_out": 5}

    monkeypatch.setattr(search, "call", call)
    monkeypatch.setattr(search, "referee", lambda path, task: {
        "correct": True, "score": len(Path(path).read_text()), "toffoli": {}, "qubits": {}})
    monkeypatch.setattr(sys, "argv", ["search.py", "--task", "square", "--rounds", str(len(replies)),
                                      "--seed-candidates", *map(str, seeds)])
    try:
        search.main()
    except SystemExit as e:
        assert not e.code
    return json.loads(next((tmp_path / "results" / "e01").glob("*/log.json")).read_text()), prompts


def test_copies_are_flagged(monkeypatch, tmp_path):
    seed = tmp_path / "seed.py"
    seed.write_text("def build(n):\n    return 1\n")
    same, new = f"```python\n{seed.read_text()}```", "```python\ndef build(n):\n    return 22\n```"
    log, prompts = run(monkeypatch, tmp_path, [same, new, new], [seed])
    assert [r["copy"] for r in log] == [True, False, True]
    assert "identical to an earlier candidate" in prompts[1]
    assert prompts[2].count("# score") == 2  # the seed and the new one, each once
