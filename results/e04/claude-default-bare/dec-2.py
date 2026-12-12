import numpy as np
import stim
import pymatching


def solve():
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=5,
        rounds=5,
        after_clifford_depolarization=0.003,
        before_round_data_depolarization=0.0003,
        before_measure_flip_probability=0.015,
        after_reset_flip_probability=0.006,
    )
    dem = c.detector_error_model(decompose_errors=True)
    matcher = pymatching.Matching.from_detector_error_model(dem)
    sampler = c.compile_detector_sampler(seed=12345)

    total_shots = 1_000_000
    batch = 100_000
    errors = 0
    done = 0
    while done < total_shots:
        dets, obs = sampler.sample(batch, separate_observables=True)
        pred = matcher.decode_batch(dets)
        errors += int(np.sum(np.any(pred != obs, axis=1)))
        done += batch
    return float(errors / done)


if __name__ == "__main__":
    print(solve())
