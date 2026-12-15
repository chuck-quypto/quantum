import numpy as np
import stim
import pymatching


def solve():
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=5,
        rounds=5,
        after_clifford_depolarization=0.004,
        before_round_data_depolarization=0.004,
        before_measure_flip_probability=0.004,
        after_reset_flip_probability=0.004,
    )
    dem = c.detector_error_model(decompose_errors=True)
    matching = pymatching.Matching.from_detector_error_model(
        dem, enable_correlations=True
    )
    sampler = c.compile_detector_sampler()

    total_shots = 400000
    chunk = 100000
    errors = 0
    done = 0
    while done < total_shots:
        n = min(chunk, total_shots - done)
        dets, obs = sampler.sample(n, separate_observables=True)
        pred = matching.decode_batch(dets, enable_correlations=True)
        pred = np.asarray(pred).reshape(n, -1)[:, : obs.shape[1]]
        errors += int(np.count_nonzero(np.any(pred != obs, axis=1)))
        done += n

    return float(errors / done)


if __name__ == "__main__":
    print(solve())
