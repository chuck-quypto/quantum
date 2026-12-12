import time

import numpy as np
import pymatching
import stim


def _make(distance):
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=distance,
        rounds=9,
        after_clifford_depolarization=0.002,
        before_round_data_depolarization=0.0002,
        before_measure_flip_probability=0.01,
        after_reset_flip_probability=0.004,
    )
    dem = circuit.detector_error_model(decompose_errors=True)
    matcher = pymatching.Matching.from_detector_error_model(dem)
    sampler = circuit.compile_detector_sampler()
    return sampler, matcher


def _run_batch(sampler, matcher, shots):
    dets, obs = sampler.sample(shots, separate_observables=True)
    pred = matcher.decode_batch(dets)
    return int(np.count_nonzero(np.any(pred != obs, axis=1)))


def _estimate(sampler, matcher, min_shots, deadline, batch=100000):
    shots = 0
    errors = 0
    # Always take the required minimum, then keep going until the deadline.
    while shots < min_shots or time.time() < deadline:
        errors += _run_batch(sampler, matcher, batch)
        shots += batch
    return errors, shots


def solve():
    start = time.time()
    s3, m3 = _make(3)
    s5, m5 = _make(5)

    # Distance 3: at least 100k shots, extra shots for up to ~10 s.
    e3, n3 = _estimate(s3, m3, 100000, start + 10.0)
    # Distance 5: at least 1M shots, extra shots for up to ~60 s total.
    e5, n5 = _estimate(s5, m5, 1000000, start + 60.0)

    p3 = e3 / n3
    p5 = e5 / n5
    if p5 == 0:
        p5 = 0.5 / n5  # avoid division by zero in the (very unlikely) zero-error case
    return float(p3 / p5)


if __name__ == "__main__":
    print(solve())
