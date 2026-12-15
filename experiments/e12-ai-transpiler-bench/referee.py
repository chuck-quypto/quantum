"""Referee checks for E12: same units for every compiler, and the output still computes the input.

Three independent checks, each usable on any compiler's output:

- ``native_violations``: every gate is in the backend target (so all methods are counted in the
  same basis). The first E12 run failed exactly this check on the AI side.
- ``two_qubit_count`` / ``metrics``: two-qubit gates counted by arity, never by name.
- ``layout_aware_fidelity``: simulate input and output on a random entangled input state,
  undoing the compiler's initial and final qubit permutations, restricted to the physical
  qubits the output actually touches. 1.0 means equivalent up to global phase.

``qv_two_qubit_floor`` gives a hard lower bound for Quantum Volume circuits: each generic SU(4)
block needs three CZ/CX gates, so no exact compilation can go below it.
"""
from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import StatePreparation
from qiskit.quantum_info import Statevector, random_statevector

NON_GATES = {"barrier", "measure", "delay", "reset"}


def native_violations(qc: QuantumCircuit, target) -> dict[str, int]:
    """Gate names in ``qc`` that the backend target does not support, with counts."""
    allowed = set(target.operation_names)
    bad: dict[str, int] = {}
    for inst in qc.data:
        name = inst.operation.name
        if name == "barrier":
            continue
        if name not in allowed:
            bad[name] = bad.get(name, 0) + 1
    return bad


def two_qubit_count(qc: QuantumCircuit) -> int:
    return sum(1 for inst in qc.data if len(inst.qubits) == 2 and inst.operation.name not in NON_GATES)


def metrics(qc: QuantumCircuit) -> dict[str, int]:
    gates = [inst for inst in qc.data if inst.operation.name not in NON_GATES]
    two_q = sum(1 for inst in gates if len(inst.qubits) == 2)
    depth_2q = qc.depth(filter_function=lambda inst: len(inst.qubits) == 2
                        and inst.operation.name not in NON_GATES)
    return {
        "two_qubit_gates": two_q,
        "depth": int(qc.depth(filter_function=lambda inst: inst.operation.name not in NON_GATES)),
        "two_qubit_depth": int(depth_2q),
        "total_gates": len(gates),
    }


def qv_two_qubit_floor(qv: QuantumCircuit) -> int:
    """3 x the number of SU(4) blocks left after merging consecutive blocks on the same pair.

    ``qv`` is a decomposed Quantum Volume circuit made of 2-qubit ``unitary`` gates. Haar-random
    SU(4) blocks need exactly three CNOT-class gates with probability one, and merging repeated
    blocks on the same pair first keeps the bound valid.
    """
    last: dict[int, int] = {}
    pair_of: dict[int, frozenset[int]] = {}
    blocks = 0
    for k, inst in enumerate(qv.data):
        if len(inst.qubits) != 2:
            raise ValueError(f"unexpected {inst.operation.name} on {len(inst.qubits)} qubits")
        a, b = (qv.find_bit(q).index for q in inst.qubits)
        pair = frozenset((a, b))
        prev = last.get(a)
        if prev is not None and last.get(b) == prev and pair_of[prev] == pair:
            last[a] = last[b] = prev
            continue
        blocks += 1
        pair_of[k] = pair
        last[a] = last[b] = k
    return 3 * blocks


def layout_aware_fidelity(
    original: QuantumCircuit, compiled: QuantumCircuit, seed: int = 0, n_states: int = 2, max_active: int = 22
) -> float:
    """Minimum |<expected|actual>|^2 over ``n_states`` Haar-random input states.

    Raises ValueError if the compiled circuit touches more than ``max_active`` physical qubits.
    """
    n = original.num_qubits
    lay = compiled.layout
    if lay is None:
        init = list(range(n))
        final = list(range(n))
    else:
        init = lay.initial_index_layout(filter_ancillas=True)
        final = lay.final_index_layout(filter_ancillas=True)
    active = set(init) | set(final)
    body = []
    for inst in compiled.data:
        if inst.operation.name in NON_GATES:
            continue
        qs = [compiled.find_bit(q).index for q in inst.qubits]
        active.update(qs)
        body.append((inst.operation, qs))
    order = sorted(active)
    if len(order) > max_active:
        raise ValueError(f"{len(order)} active qubits, more than {max_active}")
    idx = {p: i for i, p in enumerate(order)}
    k = len(order)

    rng = np.random.default_rng(seed)
    worst = 1.0
    for _ in range(n_states):
        psi = random_statevector(2**n, seed=int(rng.integers(2**31)))
        prep = StatePreparation(psi)

        actual = QuantumCircuit(k)
        actual.append(prep, [idx[p] for p in init])
        for op, qs in body:
            actual.append(op, [idx[q] for q in qs])

        expected = QuantumCircuit(k)
        expected.append(prep, [idx[p] for p in final])
        expected.compose(original.remove_final_measurements(inplace=False),
                         qubits=[idx[p] for p in final], inplace=True)

        f = abs(Statevector(expected).inner(Statevector(actual))) ** 2
        worst = min(worst, float(f))
    return worst
