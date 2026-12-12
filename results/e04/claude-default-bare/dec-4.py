import numpy as np
import stim
import pymatching


def solve():
    rounds = 15
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=5,
        rounds=rounds,
        after_clifford_depolarization=0.003,
        before_round_data_depolarization=0.0003,
        before_measure_flip_probability=0.015,
        after_reset_flip_probability=0.006,
    )
    dem = c.detector_error_model(decompose_errors=True)
    matcher = pymatching.Matching.from_detector_error_model(dem)
    sampler = c.compile_detector_sampler()

    total_shots = 400000
    batch = 50000
    errors = 0
    done = 0
    while done < total_shots:
        dets, obs = sampler.sample(batch, separate_observables=True)
        pred = matcher.decode_batch(dets)
        errors += int(np.sum(np.any(pred != obs, axis=1)))
        done += batch

    e_shot = errors / done
    # 1 - 2*E_shot = (1 - 2*e_round)^rounds
    base = 1.0 - 2.0 * e_shot
    if base <= 0:
        return 0.5
    e_round = (1.0 - base ** (1.0 / rounds)) / 2.0
    return float(e_round)


if __name__ == "__main__":
    print(solve())
