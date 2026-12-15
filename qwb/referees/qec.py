"""Memory-experiment helpers shared by the error-correction experiments.

Noise model: `si1000_memory` is an SI1000-like approximation built from Stim's
generator, not the full SI1000 model (Gidney et al., arXiv:2108.10457). What it
applies: every Clifford gate, single-qubit ones included, depolarizes at p; data
qubits depolarize at p/10 before each round; resets flip at 2p; measurements flip
at 5p. What SI1000 specifies and this omits: p/10 (not p) after single-qubit
gates, and 2p idle depolarization on data qubits during measurement and reset.
Absolute error rates are therefore not comparable with published SI1000 numbers;
comparisons between decoders on the same shots are unaffected. Simulated decoder
rankings under uniform depolarizing noise transfer poorly to hardware
(arXiv:2609.04557), so experiments default to this model.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pymatching
import stim


def si1000_memory(distance: int, rounds: int, p: float, *, basis: str = "z", code: str = "surface") -> stim.Circuit:
    task = {"surface": f"surface_code:rotated_memory_{basis}", "repetition": "repetition_code:memory"}[code]
    return stim.Circuit.generated(
        task,
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p / 10,
        before_measure_flip_probability=5 * p,
        after_reset_flip_probability=2 * p,
    )


@dataclass
class Shots:
    detectors: np.ndarray  # (shots, n_detectors) bool
    observables: np.ndarray  # (shots, n_observables) bool


def sample(circuit: stim.Circuit, shots: int, seed: int) -> Shots:
    sampler = circuit.compile_detector_sampler(seed=seed)
    det, obs = sampler.sample(shots, separate_observables=True)
    return Shots(det.astype(bool, copy=False), obs.astype(bool, copy=False))  # no copy: 100M shots at d=5 are 12 GB


def matching_predictions(circuit: stim.Circuit, detectors: np.ndarray, *, correlated: bool = False) -> np.ndarray:
    dem = circuit.detector_error_model(decompose_errors=True)
    if correlated:
        m = pymatching.Matching.from_detector_error_model(dem, enable_correlations=True)
        return m.decode_batch(detectors, enable_correlations=True).astype(bool)
    m = pymatching.Matching.from_detector_error_model(dem)
    return m.decode_batch(detectors).astype(bool)


def logical_error_rate(predictions: np.ndarray, observables: np.ndarray) -> float:
    return float(np.any(predictions != observables, axis=1).mean())


def detector_grid(circuit: stim.Circuit) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Map each detector to an integer (t, y, x) cell using the circuit's detector coordinates.

    Returns (index array of shape (n_detectors, 3), grid shape). Used to feed
    detection events to convolutional models as a space-time volume.
    """
    coords = circuit.get_detector_coordinates()
    n = circuit.num_detectors
    arr = np.array([coords[i][:3] for i in range(n)], dtype=float)
    x, y, t = arr[:, 0], arr[:, 1], arr[:, 2]

    def rank(v: np.ndarray) -> np.ndarray:
        uniq = np.unique(v)
        return np.searchsorted(uniq, v)

    idx = np.stack([rank(t), rank(y), rank(x)], axis=1)
    shape = tuple(int(idx[:, k].max()) + 1 for k in range(3))
    return idx, shape


def sample_packed(circuit: stim.Circuit, shots: int, seed: int, *, correlated: bool = False,
                  chunk: int = 5_000_000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Samples shots in chunks and keeps the detectors bit-packed (little-endian, as Stim packs them).

    Returns packed detectors (shots, ceil(n_detectors / 8)) uint8, matching's predictions and the
    true observables, both (shots, n_observables) uint8. About 17 bytes a shot at distance 5,
    against 120 unpacked, so a billion shots fit in memory.
    """
    sampler = circuit.compile_detector_sampler(seed=seed)
    dem = circuit.detector_error_model(decompose_errors=True)
    m = pymatching.Matching.from_detector_error_model(dem, enable_correlations=correlated)
    n_obs = circuit.num_observables
    det = np.empty((shots, (circuit.num_detectors + 7) // 8), dtype=np.uint8)
    pred = np.empty((shots, n_obs), dtype=np.uint8)
    obs = np.empty((shots, n_obs), dtype=np.uint8)
    for start in range(0, shots, chunk):
        k = min(chunk, shots - start)
        d, o = sampler.sample(k, separate_observables=True, bit_packed=True)
        det[start:start + k] = d
        obs[start:start + k] = np.unpackbits(o, axis=1, count=n_obs, bitorder="little")
        kw = {"enable_correlations": True} if correlated else {}
        pred[start:start + k] = m.decode_batch(d, bit_packed_shots=True, **kw)
    return det, pred, obs
