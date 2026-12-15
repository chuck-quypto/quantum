"""GHZ preparation circuits, parity-oscillation measurement settings, and a fidelity estimator.

Fidelity of a state rho with the n-qubit GHZ state (|0..0> + e^{i theta}|1..1>)/sqrt(2):

    F = (P(0..0) + P(1..1)) / 2 + |rho[1..1, 0..0]|

(the absolute value picks the best theta, i.e. fidelity with a GHZ state up to one local Z
phase; F > 1/2 certifies genuine n-qubit entanglement). The populations come from one Z-basis
setting. The coherence comes from parity oscillations: measure every qubit in the basis of
cos(phi) X + sin(phi) Y and record the parity expectation

    E(phi) = < (x) (cos phi X + sin phi Y) > = sum_x rho[x', x] e^{i phi (n - 2|x|)}

where x' is the bitwise complement of x. Only the all-zeros and all-ones terms oscillate at
frequency n. With the n+1 phases phi_j = j pi / (n+1), j = 0..n, every other frequency
(which differs from n by an even number between 2 and 2n) sums to zero, so

    rho[1..1, 0..0] = (1/(n+1)) sum_j e^{-i n phi_j} E(phi_j)

exactly. `test_ghz.py` checks this against exact simulation, including the product state
|+>^n for which the old E11 formula 0.5 (P0 + P1 + <X^n>) returned 0.5.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit

# ----------------------------------------------------------------- preparation circuits


def ghz_linear_mid(n: int) -> QuantumCircuit:
    """GHZ by a CX chain grown outward from the middle qubit (depth about n/2)."""
    qc = QuantumCircuit(n, name="ghz_linear_mid")
    m = n // 2
    qc.h(m)
    left, right = m, m
    while left > 0 or right < n - 1:
        if left > 0:
            qc.cx(left, left - 1)
            left -= 1
        if right < n - 1:
            qc.cx(right, right + 1)
            right += 1
    return qc


def ghz_tree(n: int) -> QuantumCircuit:
    """GHZ by a doubling tree of CX gates (log depth on all-to-all hardware)."""
    qc = QuantumCircuit(n, name="ghz_tree")
    qc.h(0)
    active, nxt = [0], 1
    while nxt < n:
        new = []
        for q in active:
            if nxt < n:
                qc.cx(q, nxt)
                new.append(nxt)
                nxt += 1
        active.extend(new)
    return qc


# ----------------------------------------------------------------- measurement settings


def phases(n: int) -> list[float]:
    return [j * math.pi / (n + 1) for j in range(n + 1)]


def settings(n: int) -> list[tuple[str, float | None]]:
    """("z", None) then ("phi", phi_j) for the n+1 parity-oscillation phases."""
    return [("z", None)] + [("phi", p) for p in phases(n)]


def append_measurement(circ: QuantumCircuit, qubits: Sequence[int], phi: float | None,
                       *, native: bool = True) -> QuantumCircuit:
    """Copy of `circ` with a readout of `qubits` (in order) into a new register `meas`.

    phi=None measures Z. Otherwise each qubit is rotated so that Z after the rotation is
    cos(phi) X + sin(phi) Y before it: Rz(-phi) then H. With native=True, H is written as
    Rz(pi/2) SX Rz(pi/2) so the result stays in IBM's native gate set.
    """
    out = circ.copy()
    creg = ClassicalRegister(len(qubits), "meas")
    out.add_register(creg)
    if phi is not None:
        for q in qubits:
            out.rz(-phi, q)
            if native:
                out.rz(math.pi / 2, q)
                out.sx(q)
                out.rz(math.pi / 2, q)
            else:
                out.h(q)
    for i, q in enumerate(qubits):
        out.measure(q, creg[i])
    return out


# ----------------------------------------------------------------- estimator


def _parity_expectation(counts: Mapping[str, int]) -> tuple[float, int]:
    shots = sum(counts.values())
    even = sum(c for bs, c in counts.items() if bs.replace(" ", "").count("1") % 2 == 0)
    return (2 * even - shots) / shots, shots


def _population(counts: Mapping[str, int], n: int) -> tuple[float, int]:
    shots = sum(counts.values())
    good = sum(c for bs, c in counts.items() if bs.replace(" ", "") in ("0" * n, "1" * n))
    return good / shots, shots


def coherence_from_parities(parities: Sequence[float], n: int) -> complex:
    ph = phases(n)
    return complex(sum(np.exp(-1j * n * p) * e for p, e in zip(ph, parities, strict=True)) / (n + 1))


def fidelity_from_counts(z_counts: Mapping[str, int], phi_counts: Sequence[Mapping[str, int]], n: int, *,
                         n_boot: int = 2000, seed: int = 0) -> dict:
    """GHZ fidelity with a parametric bootstrap over shot noise.

    Each statistic depends on its circuit's counts only through one binomial number (the
    population count or the even-parity count), so the bootstrap resamples those.
    """
    pop, z_shots = _population(z_counts, n)
    par = [_parity_expectation(c) for c in phi_counts]
    pars = [p for p, _ in par]
    coh = coherence_from_parities(pars, n)
    F = pop / 2 + abs(coh)
    F_re = pop / 2 + coh.real

    rng = np.random.default_rng(seed)
    b_pop = rng.binomial(z_shots, pop, size=n_boot) / z_shots
    b_par = np.stack([2 * rng.binomial(s, (1 + e) / 2, size=n_boot) / s - 1 for e, s in par], axis=1)
    w = np.exp(-1j * n * np.array(phases(n))) / (n + 1)
    b_coh = b_par @ w
    b_F = b_pop / 2 + np.abs(b_coh)
    lo, hi = np.percentile(b_F, [2.5, 97.5])
    # The two-setting stabilizer bound, for comparison with the old E11 numbers:
    # F >= P0 + P1 + <X^n>/2 - 1/2 (only the phi=0 setting).
    bound = pop + pars[0] / 2 - 0.5
    return {
        "population": round(pop, 5),
        "parities": [round(p, 5) for p in pars],
        "coherence_abs": round(abs(coh), 5),
        "coherence_phase_rad": round(float(np.angle(coh)), 4),
        "fidelity": round(F, 5),
        "fidelity_re": round(F_re, 5),
        "fidelity_ci95": [round(float(lo), 5), round(float(hi), 5)],
        "fidelity_se": round(float(b_F.std()), 5),
        "p_fidelity_le_half": round(float((b_F <= 0.5).mean()), 5),
        "stabilizer_lower_bound": round(bound, 5),
        "shots_per_setting": z_shots,
    }


def merge_counts(*counts: Mapping[str, int]) -> dict[str, int]:
    out: dict[str, int] = {}
    for c in counts:
        for k, v in c.items():
            out[k] = out.get(k, 0) + v
    return out
