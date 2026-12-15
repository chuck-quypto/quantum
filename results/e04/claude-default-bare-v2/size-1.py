import multiprocessing as mp

import numpy as np
import pymatching
import stim

TOTAL_SHOTS = 400_000
CHUNK = 25_000
WORKERS = 4


def _circuit():
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=13,
        rounds=13,
        after_clifford_depolarization=0.005,
        before_round_data_depolarization=0.005,
        before_measure_flip_probability=0.005,
        after_reset_flip_probability=0.005,
    )


_STATE = {}


def _init():
    c = _circuit()
    dem = c.detector_error_model(decompose_errors=True)
    _STATE["matcher"] = pymatching.Matching.from_detector_error_model(dem)
    _STATE["sampler"] = c.compile_detector_sampler()


def _run(shots):
    if "matcher" not in _STATE:
        _init()
    dets, obs = _STATE["sampler"].sample(
        shots, separate_observables=True, bit_packed=True
    )
    pred = _STATE["matcher"].decode_batch(dets, bit_packed_shots=True)
    pred = np.asarray(pred, dtype=np.uint8).reshape(shots, -1)[:, 0] & 1
    actual = (
        np.unpackbits(obs, axis=1, bitorder="little")[:, 0]
        if obs.dtype == np.uint8
        else obs[:, 0].astype(np.uint8)
    )
    return int(np.count_nonzero(pred != actual))


def solve():
    tasks = [CHUNK] * (TOTAL_SHOTS // CHUNK)
    rem = TOTAL_SHOTS - sum(tasks)
    if rem > 0:
        tasks.append(rem)
    total = sum(tasks)
    try:
        try:
            ctx = mp.get_context("fork")
        except ValueError:
            ctx = mp.get_context()
        with ctx.Pool(WORKERS, initializer=_init) as pool:
            errors = sum(pool.imap_unordered(_run, tasks))
    except Exception:
        errors = sum(_run(t) for t in tasks)
    return float(errors) / float(total)


if __name__ == "__main__":
    print(solve())
