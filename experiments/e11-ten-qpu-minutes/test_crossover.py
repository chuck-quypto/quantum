"""Moving a frozen circuit to other qubits keeps its gates and its ideal GHZ fidelity."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

pytest.importorskip("qiskit_ibm_runtime")


@pytest.fixture(scope="module")
def built():
    import crossover as X
    from qiskit_ibm_runtime.fake_provider import FakeFez
    target = FakeFez().target
    arms, design = X.build_arms(target)
    return X, target, arms, design


def test_six_arms_valid_and_distinct(built):
    X, _, arms, design = built
    assert set(arms) == {f"{c}@{loc}" for c in X.CIRCUITS for loc in X.LOCATIONS}
    for name, rec in design["arms"].items():
        assert rec["ideal_fidelity"] >= 0.999, name
        assert rec["two_qubit_gates"] == 11, name
    # each circuit sits on three mostly different qubit sets
    for c in X.CIRCUITS:
        sets = [set(design["arms"][f"{c}@{loc}"]["qubits"]) for loc in X.LOCATIONS]
        assert len(sets[0] & sets[1]) <= 3 and len(sets[1] & sets[2]) <= 3


def test_remap_keeps_gate_sequence(built):
    X, _target, arms, _ = built
    src, src_q = X.agent1_at_a()
    moved, moved_q = arms["agent1@Q"]
    a = [(i.operation.name, tuple(i.operation.params)) for i in src.data if i.operation.name != "barrier"]
    b = [(i.operation.name, tuple(i.operation.params)) for i in moved.data]
    assert a == b
    assert len(set(moved_q)) == 12 and set(moved_q) != set(src_q)
