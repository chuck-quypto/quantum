"""Exact referee for classical reversible circuits.

Arithmetic subroutines of fault-tolerant quantum algorithms (adders, comparators,
lookups) are built from X, CNOT and Toffoli gates. Such a circuit is a permutation
of basis states, so checking it on every classical input is a complete proof that
the unitary is right. No quantum simulator is needed and no sampling is involved.

Cost model (kept explicit so results can be compared with published ones):
  - toffoli: number of Toffoli gates, plus one per temporary AND computation
  - temporary AND (Gidney 2018, arXiv:1709.06648): computing a AND b into a fresh
    qubit costs one Toffoli; uncomputing it by measurement costs zero Toffolis.
    The referee verifies on every input that the qubit really holds a AND b at the
    moment it is uncomputed, which is the condition for that trick to be valid.
  - qubits: total qubits touched, including inputs, outputs and ancillas
  - cnot, x: counted but not part of the headline cost
Ancillas must be returned to zero on every input.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class ReversibleCircuit:
    n_qubits: int
    ops: list[tuple] = field(default_factory=list)

    def _check(self, *qs: int) -> None:
        if len(set(qs)) != len(qs):
            raise ValueError(f"gate uses a qubit twice: {qs}")
        for q in qs:
            if not 0 <= q < self.n_qubits:
                raise ValueError(f"qubit {q} out of range for {self.n_qubits} qubits")

    def x(self, t: int) -> "ReversibleCircuit":
        self._check(t); self.ops.append(("x", t)); return self

    def cx(self, c: int, t: int) -> "ReversibleCircuit":
        self._check(c, t); self.ops.append(("cx", c, t)); return self

    def ccx(self, a: int, b: int, t: int) -> "ReversibleCircuit":
        self._check(a, b, t); self.ops.append(("ccx", a, b, t)); return self

    def and_compute(self, a: int, b: int, t: int) -> "ReversibleCircuit":
        """t must be zero; afterwards t = a AND b. Costs one Toffoli."""
        self._check(a, b, t); self.ops.append(("and", a, b, t)); return self

    def and_uncompute(self, a: int, b: int, t: int) -> "ReversibleCircuit":
        """t must equal a AND b; afterwards t = 0. Costs zero Toffolis (measurement-based)."""
        self._check(a, b, t); self.ops.append(("unand", a, b, t)); return self

    def cost(self) -> dict:
        names = [op[0] for op in self.ops]
        used = sorted({q for op in self.ops for q in op[1:]})
        return {
            "toffoli": names.count("ccx") + names.count("and"),
            "cnot": names.count("cx"),
            "x": names.count("x"),
            "qubits": self.n_qubits,
            "qubits_touched": len(used),
            "toffoli_depth_upper": names.count("ccx") + names.count("and"),
        }

    def simulate(self, state: np.ndarray) -> np.ndarray:
        """state: bool array of shape (n_inputs, n_qubits). Returns the output bits.

        Raises ValueError if a temporary AND is used outside its precondition.
        """
        s = np.array(state, dtype=bool, copy=True)
        if s.shape[1] != self.n_qubits:
            raise ValueError("state width does not match circuit width")
        for i, op in enumerate(self.ops):
            kind = op[0]
            if kind == "x":
                s[:, op[1]] ^= True
            elif kind == "cx":
                s[:, op[2]] ^= s[:, op[1]]
            elif kind == "ccx":
                s[:, op[3]] ^= s[:, op[1]] & s[:, op[2]]
            elif kind == "and":
                if s[:, op[3]].any():
                    raise ValueError(f"op {i}: and_compute target q{op[3]} is not zero on some input")
                s[:, op[3]] = s[:, op[1]] & s[:, op[2]]
            elif kind == "unand":
                if (s[:, op[3]] != (s[:, op[1]] & s[:, op[2]])).any():
                    raise ValueError(f"op {i}: and_uncompute target q{op[3]} does not hold a AND b on some input")
                s[:, op[3]] = False
            else:
                raise ValueError(f"unknown op {kind}")
        return s


def bits(values: np.ndarray, width: int) -> np.ndarray:
    """Little-endian bit matrix of shape (len(values), width)."""
    values = np.asarray(values, dtype=np.int64)
    return ((values[:, None] >> np.arange(width)) & 1).astype(bool)


def unbits(b: np.ndarray) -> np.ndarray:
    return (b.astype(np.int64) << np.arange(b.shape[1])).sum(axis=1)


@dataclass
class Register:
    name: str
    qubits: list[int]


@dataclass
class Spec:
    """What a circuit must do, stated on integers.

    inputs: registers the caller sets freely (all combinations are tested)
    expect: maps a dict of input integer arrays to a dict of expected output integer
            arrays, one per register that must hold a defined value at the end.
    Every qubit not covered by a register in `expect` must end at zero.
    """
    inputs: list[Register]
    expect: Callable[[dict[str, np.ndarray]], dict[str, np.ndarray]]
    outputs: list[Register]


def verify(circuit: ReversibleCircuit, spec: Spec, *, max_exhaustive_bits: int = 22, samples: int = 1 << 18,
           seed: int = 0) -> dict:
    """Check `circuit` against `spec` on every input (or a large random sample if too wide).

    Returns {"correct": bool, "exhaustive": bool, "tested": int, "counterexample": ...}.
    """
    widths = [len(r.qubits) for r in spec.inputs]
    total_bits = sum(widths)
    exhaustive = total_bits <= max_exhaustive_bits
    if exhaustive:
        idx = np.arange(1 << total_bits, dtype=np.int64)
    else:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, 1 << min(total_bits, 62), size=samples, dtype=np.int64)
    vals: dict[str, np.ndarray] = {}
    shift = 0
    for r, w in zip(spec.inputs, widths):
        vals[r.name] = (idx >> shift) & ((1 << w) - 1)
        shift += w
    state = np.zeros((len(idx), circuit.n_qubits), dtype=bool)
    for r in spec.inputs:
        state[:, r.qubits] = bits(vals[r.name], len(r.qubits))
    try:
        out = circuit.simulate(state)
    except ValueError as e:
        return {"correct": False, "exhaustive": exhaustive, "tested": int(len(idx)), "counterexample": str(e)}
    want = spec.expect(vals)
    covered: set[int] = set()
    for r in spec.outputs:
        covered.update(r.qubits)
        got = unbits(out[:, r.qubits])
        exp = np.asarray(want[r.name], dtype=np.int64) & ((1 << len(r.qubits)) - 1)
        bad = np.nonzero(got != exp)[0]
        if len(bad):
            i = int(bad[0])
            return {"correct": False, "exhaustive": exhaustive, "tested": int(len(idx)),
                    "counterexample": {"inputs": {k: int(v[i]) for k, v in vals.items()}, "register": r.name,
                                       "got": int(got[i]), "expected": int(exp[i])}}
    rest = [q for q in range(circuit.n_qubits) if q not in covered]
    if rest:
        dirty = np.nonzero(out[:, rest].any(axis=1))[0]
        if len(dirty):
            i = int(dirty[0])
            return {"correct": False, "exhaustive": exhaustive, "tested": int(len(idx)),
                    "counterexample": {"inputs": {k: int(v[i]) for k, v in vals.items()},
                                       "dirty_ancilla": [rest[j] for j in np.nonzero(out[i, rest])[0].tolist()]}}
    return {"correct": True, "exhaustive": exhaustive, "tested": int(len(idx)), "counterexample": None}


def to_qiskit(circuit: ReversibleCircuit):
    """Export to a Qiskit circuit. Temporary ANDs are exported as plain Toffolis."""
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(circuit.n_qubits)
    for op in circuit.ops:
        if op[0] == "x":
            qc.x(op[1])
        elif op[0] == "cx":
            qc.cx(op[1], op[2])
        else:
            qc.ccx(op[1], op[2], op[3])
    return qc
