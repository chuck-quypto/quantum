import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import stim

BEAM = 160
BATCH = 256
SHIFT = 10                       # low bits of the sort key hold the column index
DEAD = np.int64(1 << 50)         # flag for states that contradict the syndrome


def _decode_batch(args):
    syn, steps, obs_bit = args
    n = syn.shape[0]
    states = np.zeros((n, 1), dtype=np.int64)
    weights = np.ones((n, 1))
    for mask, ratio, closing in steps:
        states = np.concatenate([states, states ^ mask], axis=1)
        weights = np.concatenate([weights, weights * ratio], axis=1)
        width = states.shape[1]
        offsets = (np.arange(n) * width)[:, None]

        # Sort by state and merge duplicate states.
        keys = (states << SHIFT) | np.arange(width, dtype=np.int64)
        keys.sort(axis=1)
        states = keys >> SHIFT
        weights = weights.ravel()[(keys & ((1 << SHIFT) - 1)) + offsets]
        same = states[:, 1:] == states[:, :-1]
        weights[:, :-1] += weights[:, 1:] * same
        weights[:, 1:] *= ~same

        # Detectors touched for the last time must now match the syndrome.
        for d in closing:
            bad = ((states >> d) & 1) != syn[:, d:d + 1]
            weights[bad] = 0.0
            states[bad] |= DEAD

        if width > BEAM:
            keep = np.argpartition(-weights, BEAM - 1, axis=1)[:, :BEAM]
            keep += offsets
            states = states.ravel()[keep]
            weights = weights.ravel()[keep]
        weights /= np.maximum(weights.max(axis=1, keepdims=True), 1e-300)

    flipped = (states >> obs_bit) & 1
    return (weights * flipped).sum(axis=1) > (weights * (1 - flipped)).sum(axis=1)


def solve():
    circuit = stim.Circuit.generated(
        "color_code:memory_xyz",
        distance=5,
        rounds=5,
        after_clifford_depolarization=0.002,
        before_round_data_depolarization=0.002,
        before_measure_flip_probability=0.002,
        after_reset_flip_probability=0.002,
    )
    dem = circuit.detector_error_model(flatten_loops=True)
    num_dets = dem.num_detectors
    obs_bit = num_dets
    assert obs_bit < 50

    merged = {}
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        bits = set()
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                bits ^= {t.val}
            elif t.is_logical_observable_id() and t.val == 0:
                bits ^= {obs_bit}
        key = tuple(sorted(bits))
        if not key or key[0] == obs_bit:
            continue
        q = merged.get(key, 0.0)
        merged[key] = p * (1 - q) + q * (1 - p)

    def dets_of(key):
        return [b for b in key if b != obs_bit]

    order = sorted(merged, key=lambda k: (dets_of(k)[0], dets_of(k)[-1]))
    last = {}
    for i, key in enumerate(order):
        for d in dets_of(key):
            last[d] = i
    closing = [[] for _ in order]
    for d, i in last.items():
        closing[i].append(d)

    steps = []
    for i, key in enumerate(order):
        mask = np.int64(sum(1 << b for b in key))
        p = merged[key]
        steps.append((mask, p / (1 - p), closing[i]))

    def decoder(dets):
        dets = np.asarray(dets, dtype=bool)
        unique, inverse = np.unique(dets, axis=0, return_inverse=True)
        inverse = np.asarray(inverse).reshape(-1)
        result = np.zeros(len(unique), dtype=bool)
        todo = np.flatnonzero(unique.any(axis=1))
        jobs = [
            (unique[todo[i:i + BATCH]].astype(np.int64), steps, obs_bit)
            for i in range(0, len(todo), BATCH)
        ]
        if jobs:
            try:
                with mp.get_context("fork").Pool(4) as pool:
                    outputs = pool.map(_decode_batch, jobs, chunksize=1)
            except Exception:
                with ThreadPoolExecutor(4) as pool:
                    outputs = list(pool.map(_decode_batch, jobs))
            result[todo] = np.concatenate(outputs)
        return result[inverse]

    return decoder
