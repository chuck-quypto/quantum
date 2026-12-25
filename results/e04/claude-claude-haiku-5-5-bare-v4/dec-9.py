"""
solution.py: decoder for the Y-biased rotated surface code (d=5, 5 rounds, memory_x).

Not executed in this environment. The circuit, DEM and matching setup follow the
stim/pymatching APIs as I know them, so run the checker to confirm the logical error rate.

Approach: build the detector error model from the exact noisy circuit, so the Y-heavy
PAULI_CHANNEL_1 noise is reflected in the edge weights. Two matching candidates are
built (decomposed MWPM, and correlated MWPM if this pymatching version supports it).
solve() scores both on a small private sample and returns the better one.
"""

import numpy as np
import stim
import pymatching


def _build_circuit() -> stim.Circuit:
    base = str(
        stim.Circuit.generated(
            "surface_code:rotated_memory_x",
            distance=5,
            rounds=5,
            after_clifford_depolarization=0.001,
            before_round_data_depolarization=0.006,
            before_measure_flip_probability=0.002,
        )
    )
    return stim.Circuit(
        base.replace(
            "DEPOLARIZE1(0.006)",
            "PAULI_CHANNEL_1(0.00015, 0.006, 0.00015)",
        )
    )


def _candidate_matchers(circuit: stim.Circuit):
    candidates = []

    # Candidate 1: graphlike DEM with decomposed hyperedges (Y errors split into X and Z parts).
    try:
        dem = circuit.detector_error_model(
            decompose_errors=True,
            ignore_decomposition_failures=True,
        )
        candidates.append(("decomposed", pymatching.Matching.from_detector_error_model(dem)))
    except Exception:
        pass

    # Candidate 2: correlated matching, which keeps the Y-error correlations between X and Z
    # detectors. Only available in newer pymatching builds, so failures are skipped.
    try:
        dem_full = circuit.detector_error_model(ignore_decomposition_failures=True)
        candidates.append(
            (
                "correlated",
                pymatching.Matching.from_detector_error_model(dem_full, enable_correlations=True),
            )
        )
    except Exception:
        pass

    return candidates


def _make_decoder(matcher):
    def decoder(detector_outcomes):
        dets = np.asarray(detector_outcomes, dtype=np.uint8)
        if dets.ndim == 1:
            dets = dets.reshape(1, -1)
        if dets.shape[0] == 0:
            return np.zeros((0,), dtype=bool)
        preds = np.asarray(matcher.decode_batch(dets))
        if preds.ndim == 1:
            return preds.astype(bool)
        return preds[:, 0].astype(bool)

    return decoder


def _estimate_error(decoder, circuit: stim.Circuit, shots: int, seed: int) -> float:
    sampler = circuit.compile_detector_sampler(seed=seed)
    dets, obs = sampler.sample(shots, separate_observables=True)
    pred = decoder(dets)
    return float(np.mean(pred != obs[:, 0]))


def solve():
    circuit = _build_circuit()
    candidates = _candidate_matchers(circuit)
    if not candidates:
        raise RuntimeError("No matching decoder could be built from the circuit's DEM.")

    if len(candidates) == 1:
        return _make_decoder(candidates[0][1])

    # Pick the better candidate on a private sample. Failures are treated as worst.
    best_decoder = None
    best_rate = float("inf")
    for _name, matcher in candidates:
        decoder = _make_decoder(matcher)
        try:
            rate = _estimate_error(decoder, circuit, shots=20000, seed=12345)
        except Exception:
            rate = float("inf")
        if best_decoder is None or rate < best_rate:
            best_decoder = decoder
            best_rate = rate

    return best_decoder
