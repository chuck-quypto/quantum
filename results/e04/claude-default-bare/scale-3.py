import numpy as np
import stim
import pymatching


def _logical_error_rate(distance: int, shots: int, seed: int) -> float:
    circuit = stim.Circuit.generated(
        "repetition_code:memory",
        distance=distance,
        rounds=10,
        before_round_data_depolarization=0.06,
        before_measure_flip_probability=0.03,
    )
    dem = circuit.detector_error_model(decompose_errors=True)
    matcher = pymatching.Matching.from_detector_error_model(dem)
    sampler = circuit.compile_detector_sampler(seed=seed)

    errors = 0
    done = 0
    batch = 100_000
    while done < shots:
        n = min(batch, shots - done)
        dets, obs = sampler.sample(n, separate_observables=True)
        pred = matcher.decode_batch(dets)
        errors += int(np.count_nonzero(np.any(pred != obs, axis=1)))
        done += n
    return errors / shots


def solve() -> float:
    shots = 1_000_000
    rates = {}
    for i, d in enumerate((3, 5, 7)):
        rates[d] = _logical_error_rate(d, shots, seed=12345 + i)
    r3, r7 = rates[3], rates[7]
    if r7 <= 0:
        # Extremely unlikely; avoid division by zero by assuming half an error.
        r7 = 0.5 / shots
    return float(np.sqrt(r3 / r7))


if __name__ == "__main__":
    print(solve())
