import time

import numpy as np
import stim
import pymatching

P = 0.003
BATCH_SHOTS = 20000
TARGET_ERRORS = 1500
MAX_SHOTS = 20_000_000
TIME_BUDGET_D3 = 25.0   # seconds since solve() started
TIME_BUDGET_D5 = 80.0   # seconds since solve() started


def _circuit(distance: int, rounds: int) -> stim.Circuit:
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=P,
        before_round_data_depolarization=P,
        before_measure_flip_probability=P,
        after_reset_flip_probability=P,
    )


def _logical_error_per_shot(distance: int, rounds: int, deadline: float, seed: int) -> tuple[float, int]:
    circuit = _circuit(distance, rounds)
    dem = circuit.detector_error_model(decompose_errors=True)
    matcher = pymatching.Matching.from_detector_error_model(dem)
    sampler = circuit.compile_detector_sampler(seed=seed)

    shots = 0
    errors = 0
    while shots < MAX_SHOTS:
        if shots > 0 and (errors >= TARGET_ERRORS or time.monotonic() >= deadline):
            break
        dets, obs = sampler.sample(BATCH_SHOTS, separate_observables=True)
        preds = matcher.decode_batch(dets)
        errors += int(np.count_nonzero(np.any(preds != obs, axis=1)))
        shots += BATCH_SHOTS

    per_shot = errors / shots
    per_shot = max(per_shot, 1.0 / shots)  # avoid zero in the ratio
    return per_shot, shots


def _per_round_rate(per_shot: float, rounds: int) -> float:
    # 1 - 2E = (1 - 2e)^rounds  =>  e = (1 - (1 - 2E)^(1/rounds)) / 2
    x = max(1.0 - 2.0 * per_shot, 1e-12)
    return 0.5 * (1.0 - x ** (1.0 / rounds))


def solve() -> float:
    start = time.monotonic()

    d3, shots3 = _logical_error_per_shot(3, 3, start + TIME_BUDGET_D3, seed=1234)
    d5, shots5 = _logical_error_per_shot(5, 5, start + TIME_BUDGET_D5, seed=5678)

    e3 = _per_round_rate(d3, 3)
    e5 = _per_round_rate(d5, 5)

    return float(e3 / e5)


if __name__ == "__main__":
    print(solve())
