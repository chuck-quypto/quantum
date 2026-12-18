import numpy as np
import stim
import pymatching
from multiprocessing import Pool

NUM_SHOTS = 400000
NUM_WORKERS = 4
BATCH = 25000


def _circuit():
    return stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=5,
        rounds=5,
        after_clifford_depolarization=0.004,
        before_round_data_depolarization=0.004,
        before_measure_flip_probability=0.004,
        after_reset_flip_probability=0.004,
    )


def _worker(args):
    shots, seed = args
    c = _circuit()
    dem = c.detector_error_model(decompose_errors=True)
    matching = pymatching.Matching.from_detector_error_model(
        dem, enable_correlations=True
    )
    sampler = c.compile_detector_sampler(seed=seed)
    errors = 0
    done = 0
    while done < shots:
        n = min(BATCH, shots - done)
        dets, obs = sampler.sample(n, separate_observables=True)
        pred = matching.decode_batch(dets, enable_correlations=True)
        pred = np.asarray(pred).reshape(n, -1)
        obs = np.asarray(obs).reshape(n, -1)
        errors += int(np.any(pred != obs, axis=1).sum())
        done += n
    return errors, shots


def solve():
    per = NUM_SHOTS // NUM_WORKERS
    jobs = [(per, 12345 + i) for i in range(NUM_WORKERS)]
    with Pool(NUM_WORKERS) as pool:
        results = pool.map(_worker, jobs)
    errors = sum(r[0] for r in results)
    total = sum(r[1] for r in results)
    return float(errors) / float(total)


if __name__ == "__main__":
    print(solve())
