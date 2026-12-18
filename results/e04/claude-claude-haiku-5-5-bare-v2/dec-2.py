import numpy as np
import pymatching
import stim


def solve() -> float:
    truth = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=5,
        rounds=5,
        after_clifford_depolarization=0.002,
        before_round_data_depolarization=0.002,
        before_measure_flip_probability=0.02,
        after_reset_flip_probability=0.002,
    )
    model = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=5,
        rounds=5,
        after_clifford_depolarization=0.002,
        before_round_data_depolarization=0.002,
        before_measure_flip_probability=0.0005,
        after_reset_flip_probability=0.002,
    )

    dem = model.detector_error_model(decompose_errors=True)
    matcher = pymatching.Matching.from_detector_error_model(dem)
    sampler = truth.compile_detector_sampler()

    total_shots = 400_000
    chunk = 100_000
    errors = 0
    done = 0

    while done < total_shots:
        n = min(chunk, total_shots - done)
        detections, observables = sampler.sample(n, separate_observables=True)
        predictions = matcher.decode_batch(detections.astype(np.uint8))
        observables = observables.astype(np.uint8)
        errors += int(np.count_nonzero(np.any(predictions != observables, axis=1)))
        done += n

    return errors / done
