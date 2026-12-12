import numpy as np
import stim
import pymatching


def solve():
    # Bug: the detector error model was built from the Z-basis memory circuit
    # (rotated_memory_z) while the samples came from the X-basis circuit
    # (rotated_memory_x). The decoder's graph and observable did not match the
    # sampled detectors, so predictions were uncorrelated with the true
    # observable flips (~50% error). Fix: derive the DEM from the same circuit
    # that is sampled.
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.002,
    )
    dem = circuit.detector_error_model(decompose_errors=True)
    matcher = pymatching.Matching.from_detector_error_model(dem)

    sampler = circuit.compile_detector_sampler()
    total_shots = 1_000_000
    batch = 250_000
    errors = 0
    done = 0
    while done < total_shots:
        det, obs = sampler.sample(batch, separate_observables=True)
        pred = matcher.decode_batch(det)
        errors += int(np.count_nonzero(np.any(pred != obs, axis=1)))
        done += batch
    return float(errors / done)


if __name__ == "__main__":
    print(solve())
