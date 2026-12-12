"""Exact equivalence checks for small gate-model circuits (Qiskit)."""
from __future__ import annotations

import numpy as np


def unitary_equivalent(a, b, *, up_to_global_phase: bool = True, atol: float = 1e-8, max_qubits: int = 12) -> bool:
    """True if two circuits implement the same unitary. Exact, so limited to small widths."""
    from qiskit.quantum_info import Operator

    if a.num_qubits != b.num_qubits:
        return False
    if a.num_qubits > max_qubits:
        raise ValueError(f"unitary check limited to {max_qubits} qubits; use a structured referee instead")
    ua, ub = Operator(a), Operator(b)
    return bool(ua.equiv(ub, atol=atol)) if up_to_global_phase else bool(np.allclose(ua.data, ub.data, atol=atol))


def acts_as_on_clean_ancillas(circuit, target, n_ancilla: int, *, atol: float = 1e-8, max_qubits: int = 14) -> bool:
    """True if `circuit` (data qubits first, then `n_ancilla` ancillas) acts as `target` on the data
    qubits whenever the ancillas start in zero, and returns the ancillas to zero.

    This is the check that unit tests usually skip: a circuit can give the right
    measurement statistics and still leave ancillas entangled or carry a wrong relative phase.
    """
    from qiskit.quantum_info import Operator

    n = circuit.num_qubits
    k = n - n_ancilla
    if target.num_qubits != k:
        raise ValueError("target width must equal the number of data qubits")
    if n > max_qubits:
        raise ValueError(f"check limited to {max_qubits} qubits")
    u = Operator(circuit).data
    # Qiskit is little-endian: data qubits are the low bits, so ancilla=0 is the top-left block.
    block = u[: 1 << k, : 1 << k]
    leak = u[1 << k :, : 1 << k]
    if not np.allclose(leak, 0, atol=atol):
        return False
    t = Operator(target).data
    j = np.argmax(np.abs(t))
    phase = block.flat[j] / t.flat[j]
    return bool(abs(abs(phase) - 1) < 1e-6 and np.allclose(block, phase * t, atol=atol))
