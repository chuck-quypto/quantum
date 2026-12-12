import numpy as np
import stim
import pymatching


def solve():
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.003,
        before_round_data_depolarization=0.0003,
        before_measure_flip_probability=0.015,
        after_reset_flip_probability=0.006,
    )
    dem = c.detector_error_model(decompose_errors=True)
    matcher = pymatching.Matching.from_detector_error_model(dem)
    sampler = c.compile_detector_sampler()

    total_shots = 1_000_000
    batch = 250_000
    errors = 0
    shots_done = 0
    while shots_done < total_shots:
        n = min(batch, total_shots - shots_done)
        dets, obs = sampler.sample(n, separate_observables=True)
        pred = matcher.decode_batch(dets)
        pred = np.asarray(pred).reshape(n, -1)[:, : obs.shape[1]]
        errors += int(np.sum(np.any(pred != obs, axis=1)))
        shots_done += n

    return float(errors / shots_done)


if __name__ == "__main__":
    print(solve())
