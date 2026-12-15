"""Positive and negative controls for the E12 referee, using Qiskit only (no AI models needed)."""
from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path

import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import generate_preset_pass_manager

warnings.filterwarnings("ignore", category=DeprecationWarning)
from qiskit.circuit.library import QFT, QuantumVolume

pytest.importorskip("qiskit_ibm_runtime")
from qiskit_ibm_runtime.fake_provider import FakeTorino

_spec = importlib.util.spec_from_file_location("e12_referee", Path(__file__).with_name("referee.py"))
ref = importlib.util.module_from_spec(_spec)
sys.modules["e12_referee"] = ref
_spec.loader.exec_module(ref)

BACKEND = FakeTorino()


@pytest.mark.parametrize("make", [lambda: QFT(5).decompose(), lambda: QuantumVolume(5, 5, seed=3).decompose()])
def test_qiskit_output_is_native_and_equivalent(make):
    qc = make()
    out = transpile(qc, backend=BACKEND, optimization_level=3, seed_transpiler=1)
    assert ref.native_violations(out, BACKEND.target) == {}
    assert ref.layout_aware_fidelity(qc, out, seed=1) > 1 - 1e-8


def test_dropping_one_gate_is_caught():
    qc = QuantumVolume(5, 5, seed=3).decompose()
    out = transpile(qc, backend=BACKEND, optimization_level=3, seed_transpiler=1)
    i = next(i for i, inst in enumerate(out.data) if inst.operation.name == "cz")
    del out.data[i]
    assert ref.layout_aware_fidelity(qc, out, seed=1) < 0.99


def test_coupling_map_only_output_fails_native_check():
    """The first E12 run's bug: a pass manager given only a coupling map never translates."""
    qc = QFT(10).decompose()
    pm = generate_preset_pass_manager(optimization_level=3, coupling_map=BACKEND.coupling_map, seed_transpiler=1)
    out = pm.run(qc)
    assert ref.native_violations(out, BACKEND.target)  # cp / swap / h survive
    # The original name-based count misses the 45 controlled-phase gates entirely.
    by_name = sum(out.count_ops().get(g, 0) for g in ("cz", "cx", "ecr", "swap", "rzz", "iswap"))
    assert ref.two_qubit_count(out) > by_name


def test_qv_floor_holds_for_qiskit():
    qc = QuantumVolume(10, 10, seed=0).decompose()
    floor = ref.qv_two_qubit_floor(qc)
    assert floor >= 3 * 25  # at least the first few layers survive merging
    out = transpile(qc, backend=BACKEND, optimization_level=3, seed_transpiler=0)
    assert ref.two_qubit_count(out) >= floor


def test_qv_floor_merges_repeated_pair():
    qc = QuantumCircuit(2)
    qc.unitary([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], [0, 1])
    qc.unitary([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], [1, 0])
    assert ref.qv_two_qubit_floor(qc) == 3


def test_relabelled_equivalence_finds_correct_gates_with_wrong_layout():
    qc = QuantumVolume(4, 4, seed=2).decompose()
    out = transpile(qc, backend=BACKEND, optimization_level=3, seed_transpiler=1)
    assert ref.relabelled_equivalence(qc, out, seed=1) is not None
    # Scramble the reported initial layout: strict check fails, relabelled check still passes.
    lay = out.layout
    v2p = lay.initial_layout.get_virtual_bits()
    virt = [v for v in v2p if v._register is not None and v._register.name == "q"]
    a, b = v2p[virt[0]], v2p[virt[1]]
    lay.initial_layout.swap(a, b)
    assert ref.layout_aware_fidelity(qc, out, seed=1) < 0.99
    assert ref.relabelled_equivalence(qc, out, seed=1) is not None


def test_relabelled_equivalence_rejects_wrong_gates():
    qc = QuantumVolume(4, 4, seed=2).decompose()
    out = transpile(qc, backend=BACKEND, optimization_level=3, seed_transpiler=1)
    i = next(i for i, inst in enumerate(out.data) if inst.operation.name == "cz")
    del out.data[i]
    assert ref.relabelled_equivalence(qc, out, seed=1) is None
