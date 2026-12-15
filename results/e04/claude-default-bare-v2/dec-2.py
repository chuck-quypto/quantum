import numpy as np
import stim
import pymatching


def solve():
    common = dict(
        distance=5,
        rounds=5,
        after_clifford_depolarization=0.002,
        before_round_data_depolarization=0.002,
        after_reset_flip_probability=0.002,
    )
    truth = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        before_measure_flip_probability=0.02,
        **common,
    )
    model = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        before_measure_flip_probability=0.0005,
        **common,
    )

    # Decoder built from the outdated model
    dem = model.detector_error_model(decompose_errors=True)
    matcher = pymatching.Matching.from_detector_error_model(dem)

    # Samples come from the true device noise
    sampler = truth.compile_detector_sampler()

    total_shots = 500_000
    batch = 100_000
    errors = 0
    done = 0
    while done < total_shots:
        n = min(batch, total_shots - done)
        dets, obs = sampler.sample(n, separate_observables=True)
        pred = matcher.decode_batch(dets)
        errors += int(np.sum(np.any(pred != obs, axis=1)))
        done += n

    return float(errors / done)


if __name__ == "__main__":
    print(solve())
