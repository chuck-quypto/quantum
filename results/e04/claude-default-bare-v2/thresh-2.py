import time

import numpy as np
import pymatching
import stim


def _per_shot_error_rate(distance, p, target_shots, time_budget, batch=200_000):
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=distance,
        rounds=distance,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )
    dem = circuit.detector_error_model(decompose_errors=True)
    matcher = pymatching.Matching.from_detector_error_model(dem)
    sampler = circuit.compile_detector_sampler()

    start = time.time()
    shots = 0
    errors = 0
    while shots < target_shots:
        dets, obs = sampler.sample(batch, separate_observables=True)
        pred = matcher.decode_batch(dets)
        errors += int(np.sum(np.any(pred != obs, axis=1)))
        shots += batch
        if time.time() - start > time_budget:
            break
    return errors / shots


def _per_round(E, rounds):
    return (1.0 - (1.0 - 2.0 * E) ** (1.0 / rounds)) / 2.0


def solve():
    p = 0.003
    E3 = _per_shot_error_rate(3, p, target_shots=2_000_000, time_budget=25)
    E5 = _per_shot_error_rate(5, p, target_shots=4_000_000, time_budget=55)
    e3 = _per_round(E3, 3)
    e5 = _per_round(E5, 5)
    return float(e3 / e5)


if __name__ == "__main__":
    t = time.time()
    print(solve(), time.time() - t)
