import numpy as np
import stim
import pymatching


def solve():
    c = stim.Circuit.generated(
        "repetition_code:memory",
        distance=9,
        rounds=9,
        after_clifford_depolarization=0.01,
        before_round_data_depolarization=0.001,
        before_measure_flip_probability=0.05,
        after_reset_flip_probability=0.02,
    )
    dem = c.detector_error_model(decompose_errors=True)
    matcher = pymatching.Matching.from_detector_error_model(dem)
    sampler = c.compile_detector_sampler()

    total_shots = 1_000_000
    batch = 100_000
    errors = 0
    shots_done = 0
    while shots_done < total_shots:
        dets, obs = sampler.sample(batch, separate_observables=True)
        pred = matcher.decode_batch(dets)
        errors += int(np.sum(np.any(pred != obs, axis=1)))
        shots_done += batch

    return float(errors / shots_done)
