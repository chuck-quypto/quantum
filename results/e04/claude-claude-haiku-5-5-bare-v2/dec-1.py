import multiprocessing as mp

import numpy as np
import pymatching
import stim

NUM_WORKERS = 4
SHOTS_PER_WORKER = 100_000  # 4 * 100_000 = 400_000 total shots
BATCH_SIZE = 10_000
DISTANCE = 5
ROUNDS = 5
P = 0.004


def _make_circuit() -> stim.Circuit:
    return stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=DISTANCE,
        rounds=ROUNDS,
        after_clifford_depolarization=P,
        before_round_data_depolarization=P,
        before_measure_flip_probability=P,
        after_reset_flip_probability=P,
    )


def _worker(seed: int) -> tuple[int, int]:
    circuit = _make_circuit()
    dem = circuit.detector_error_model(decompose_errors=True)
    matcher = pymatching.Matching(dem, enable_correlations=True)
    sampler = circuit.compile_detector_sampler(seed=seed)

    failures = 0
    remaining = SHOTS_PER_WORKER
    while remaining > 0:
        n = min(BATCH_SIZE, remaining)
        detections, observables = sampler.sample(n, separate_observables=True)
        predictions = matcher.decode_batch(detections)
        failures += int(np.count_nonzero(np.any(predictions != observables, axis=1)))
        remaining -= n
    return failures, SHOTS_PER_WORKER


def solve() -> float:
    seeds = list(range(1, NUM_WORKERS + 1))
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=NUM_WORKERS) as pool:
        results = pool.map(_worker, seeds)

    total_failures = sum(f for f, _ in results)
    total_shots = sum(s for _, s in results)
    return float(total_failures) / float(total_shots)


if __name__ == "__main__":
    print(solve())
