import numpy as np
import pytest

from qwb.ledger import Entry, Ledger
from qwb.qpu import BudgetExceeded, BudgetGuard, HardwareDisabled
from qwb.referees import qec, stabilizer, stats
from qwb.referees.reversible import Register, ReversibleCircuit, Spec, verify


def test_wilson_contains_point():
    lo, hi = stats.wilson(5, 100)
    assert lo < 0.05 < hi


def test_mcnemar_detects_difference():
    a = np.array([True] * 40 + [False] * 60)
    b = np.zeros(100, dtype=bool)
    assert stats.mcnemar(a, b)["p_value"] < 1e-6
    assert stats.mcnemar(a, a)["p_value"] == 1.0


def test_per_round_roundtrip():
    e = 0.01
    shot = 0.5 * (1 - (1 - 2 * e) ** 7)
    assert stats.per_round_error(shot, 7) == pytest.approx(e)


def test_reversible_xor_verified_and_wrong_rejected():
    a, b = Register("a", [0]), Register("b", [1])
    spec = Spec(inputs=[a, b], outputs=[a, b], expect=lambda v: {"a": v["a"], "b": v["a"] ^ v["b"]})
    good = ReversibleCircuit(2)
    good.cx(0, 1)
    assert verify(good, spec)["correct"]
    assert not verify(ReversibleCircuit(2), spec)["correct"]


def test_surface_code_checks():
    c = qec.si1000_memory(3, 3, 0.001)
    assert stabilizer.detectors_are_deterministic(c)
    assert stabilizer.graphlike_distance(c) == 3


def test_matching_beats_no_decoding():
    c = qec.si1000_memory(3, 3, 0.002)
    s = qec.sample(c, 20000, seed=1)
    decoded = qec.logical_error_rate(qec.matching_predictions(c, s.detectors), s.observables)
    raw = float(s.observables.any(axis=1).mean())
    assert decoded < raw


def test_ledger_totals(tmp_path):
    led = Ledger(tmp_path / "l.jsonl")
    led.add(Entry(experiment="x", run="a", usd=1.5, qpu_seconds=10))
    led.add(Entry(experiment="x", run="b", usd=0.5))
    assert led.total("usd") == 2.0
    assert led.total("qpu_seconds", experiment="x") == 10


def test_qpu_guard(tmp_path, monkeypatch):
    led = Ledger(tmp_path / "l.jsonl")
    guard = BudgetGuard(ledger=led)
    monkeypatch.delenv("QWB_ALLOW_QPU", raising=False)
    with pytest.raises(HardwareDisabled):
        guard.authorize(5)
    monkeypatch.setenv("QWB_ALLOW_QPU", "1")
    guard.authorize(5)
    with pytest.raises(BudgetExceeded):
        guard.authorize(10_000)
