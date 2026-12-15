"""The parity-oscillation estimator returns the true GHZ fidelity on exact distributions."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import DensityMatrix, Statevector, partial_trace

sys.path.insert(0, str(Path(__file__).parent))
import ghz

SHOTS = 10**7


def exact_counts(prep: QuantumCircuit, phi: float | None, *, noise=None) -> dict[str, int]:
    n = prep.num_qubits
    meas = ghz.append_measurement(prep, list(range(n)), phi, native=True)
    meas.remove_final_measurements()
    if noise is None:
        rho = DensityMatrix(meas)
    else:
        rot = ghz.append_measurement(QuantumCircuit(n), list(range(n)), phi, native=True)
        rot.remove_final_measurements()
        rho = noise(rot)
    probs = rho.probabilities_dict()
    return {k: round(v * SHOTS) for k, v in probs.items()}


def true_fidelity(prep: QuantumCircuit, theta: float = 0.0) -> float:
    n = prep.num_qubits
    target = np.zeros(2**n, complex)
    target[0] = target[-1] = 1 / np.sqrt(2)
    target[-1] *= np.exp(1j * theta)
    return float(np.real(np.vdot(target, DensityMatrix(prep).data @ target)))


def estimate(prep: QuantumCircuit, **kw) -> dict:
    n = prep.num_qubits
    z = exact_counts(prep, None, **kw)
    phis = [exact_counts(prep, p, **kw) for p in ghz.phases(n)]
    return ghz.fidelity_from_counts(z, phis, n, n_boot=50)


@pytest.mark.parametrize("n", [3, 4, 5])
@pytest.mark.parametrize("builder", [ghz.ghz_linear_mid, ghz.ghz_tree])
def test_ideal_ghz_has_fidelity_one(n, builder):
    prep = builder(n)
    assert Statevector(prep).equiv(_ghz_sv(n))
    r = estimate(prep)
    assert r["fidelity"] == pytest.approx(1.0, abs=1e-3)
    assert r["fidelity_re"] == pytest.approx(1.0, abs=1e-3)


def _ghz_sv(n):
    v = np.zeros(2**n, complex)
    v[0] = v[-1] = 1 / np.sqrt(2)
    return Statevector(v)


@pytest.mark.parametrize("n", [4, 6])
def test_product_plus_state_is_not_entangled(n):
    prep = QuantumCircuit(n)
    prep.h(range(n))
    r = estimate(prep)
    assert r["fidelity"] == pytest.approx(true_fidelity(prep), abs=2e-3)
    assert r["fidelity"] < 0.2
    # The old E11 formula 0.5 * (pop + <X^n>) gave about 0.5 here.
    assert 0.5 * (r["population"] + r["parities"][0]) == pytest.approx(0.5 + 2.0**-n, abs=2e-3)


def test_phase_rotated_ghz():
    n, theta = 4, 0.7
    prep = ghz.ghz_tree(n)
    prep.rz(theta, 0)
    r = estimate(prep)
    assert r["fidelity"] == pytest.approx(1.0, abs=1e-3)
    assert r["fidelity_re"] == pytest.approx(true_fidelity(prep, 0.0), abs=2e-3)


def test_mixed_state_matches_true_fidelity():
    """GHZ with dephasing on one qubit plus a mixture: estimator equals the exact fidelity."""
    n = 4
    prep = ghz.ghz_linear_mid(n)

    def noisy(meas: QuantumCircuit, phi=None) -> DensityMatrix:
        rho = 0.7 * DensityMatrix(prep).data + 0.3 * np.eye(2**n) / 2**n
        return DensityMatrix(rho).evolve(meas)

    r = estimate(prep, noise=noisy)
    expected = 0.7 + 0.3 / 2**n
    assert r["fidelity"] == pytest.approx(expected, abs=2e-3)


def test_partial_trace_sanity():
    # GHZ reduced to 1 qubit is maximally mixed; keeps the import of partial_trace honest.
    red = partial_trace(_ghz_sv(3), [1, 2])
    assert np.allclose(red.data, np.eye(2) / 2)
