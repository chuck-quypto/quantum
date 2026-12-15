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


def _embed(vec: np.ndarray, pos: list[int], k: int) -> np.ndarray:
    """Place an n-qubit statevector on positions ``pos`` of a k-qubit register, |0> elsewhere."""
    out = np.zeros(2**k, dtype=complex)
    for b in range(len(vec)):
        j = 0
        for i, p in enumerate(pos):
            if (b >> i) & 1:
                j |= 1 << p
        out[j] = vec[b]
    return out


def relabelled_equivalence(
    original: QuantumCircuit, compiled: QuantumCircuit, seed: int = 0, max_active: int = 8
) -> dict | None:
    """Search for ANY initial and final placement under which ``compiled`` computes ``original``.

    Ignores the layout the compiler reported. Returns ``{"initial": [...], "final": [...]}`` in
    physical qubit indices if one is found (so the gates are a correct compilation and the gate
    counts are meaningful, even if the reported layout is wrong), else None. Exhaustive over
    ordered placements of the active qubits, so only for small circuits.
    """
    from itertools import permutations

    from qiskit.quantum_info import Operator

    n = original.num_qubits
    body = [(inst.operation, [compiled.find_bit(q).index for q in inst.qubits])
            for inst in compiled.data if inst.operation.name not in NON_GATES]
    act = sorted({q for _, qs in body for q in qs})
    act += [q for q in range(compiled.num_qubits) if q not in act][: max(0, n - len(act))]
    k = len(act)
    if k > max_active:
        raise ValueError(f"{k} active qubits, more than {max_active}")
    idx = {p: i for i, p in enumerate(act)}
    red = QuantumCircuit(k)
    for op, qs in body:
        red.append(op, [idx[q] for q in qs])
    u = Operator(red).data
    v = Operator(original.remove_final_measurements(inplace=False)).data
    psi = random_statevector(2**n, seed=seed).data
    phi = v @ psi
    for ini in permutations(range(k), n):
        s = u @ _embed(psi, list(ini), k)
        support = 0
        for b in np.nonzero(np.abs(s) ** 2 > 1e-9)[0]:
            support |= int(b)
        cand = [j for j in range(k) if (support >> j) & 1]
        if len(cand) > n:
            continue
        cand += [j for j in range(k) if j not in cand][: n - len(cand)]
        for fin in permutations(cand):
            if abs(np.vdot(_embed(phi, list(fin), k), s)) ** 2 > 1 - 1e-6:
                return {"initial": [act[i] for i in ini], "final": [act[i] for i in fin]}
    return None
