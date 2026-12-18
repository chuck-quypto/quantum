import numpy as np
import stim
import pymatching
from multiprocessing import Pool

SHOTS = 400_000
WORKERS = 4
BATCH = 20_000


def _make_circuit():
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=13,
        rounds=13,
        after_clifford_depolarization=0.005,
        before_round_data_depolarization=0.005,
        before_measure_flip_probability=0.005,
        after_reset_flip_probability=0.005,
    )


def _worker(args):
    shots, seed = args
    circuit = _make_circuit()
    dem = circuit.detector_error_model(decompose_errors=True)
    matcher = pymatching.Matching.from_detector_error_model(dem)
    sampler = circuit.compile_detector_sampler(seed=seed)

    errors = 0
    done = 0
    while done < shots:
        n = min(BATCH, shots - done)
        dets, obs = sampler.sample(n, separate_observables=True)
        preds = matcher.decode_batch(dets)
        obs = obs.astype(bool)
        preds = preds.astype(bool)
        errors += int(np.count_nonzero(np.any(preds != obs, axis=1)))
        done += n
    return errors, shots


def solve() -> float:
    per_worker = -(-SHOTS // WORKERS)  # ceiling division
    tasks = [(per_worker, 1000 + i) for i in range(WORKERS)]
    with Pool(WORKERS) as pool:
        results = pool.map(_worker, tasks)
    total_errors = sum(e for e, _ in results)
    total_shots = sum(s for _, s in results)
    # The observable already spans all 13 rounds, so this is per shot.
    return float(total_errors) / float(total_shots)
