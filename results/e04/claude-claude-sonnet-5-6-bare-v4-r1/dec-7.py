import multiprocessing as mp

import numpy as np
import stim

EPS = 1e-4
PENALTY = 0.04
BATCH = 500

_MODEL = None


def _build_model():
    circuit = stim.Circuit.generated(
        "color_code:memory_xyz",
        distance=5,
        rounds=5,
        after_clifford_depolarization=0.002,
        before_round_data_depolarization=0.002,
        before_measure_flip_probability=0.002,
        after_reset_flip_probability=0.002,
    )
    dem = circuit.detector_error_model().flattened()
    errors = {}
    for inst in dem:
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        dets = set()
        obs = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets ^= {t.val}
            elif t.is_logical_observable_id():
                obs ^= 1
        if not dets:
            continue
        key = (tuple(sorted(dets)), obs)
        q = errors.get(key, 0.0)
        errors[key] = q * (1 - p) + p * (1 - q)

    ordered = sorted(errors.items(), key=lambda kv: (kv[0][0][0], kv[0][0][-1]))
    last = {}
    for i, ((dets, _), _) in enumerate(ordered):
        for d in dets:
            last[d] = i

    slot = {}
    free = []
    used = 0
    steps = []
    for i, ((dets, obs), p) in enumerate(ordered):
        opened = []
        for d in dets:
            if d not in slot:
                if free:
                    free.sort()
                    slot[d] = free.pop(0)
                else:
                    used += 1  # bit 0 is reserved for the observable
                    slot[d] = used
                opened.append((d, slot[d]))
        mask = obs
        for d in dets:
            mask |= 1 << slot[d]
        closed = []
        for d in dets:
            if last[d] == i:
                closed.append((d, slot[d]))
                free.append(slot.pop(d))
        steps.append((p / (1 - p), mask, opened, closed))
    return steps, used + 1, circuit.num_detectors


def _popcount(x):
    x = x - ((x >> 1) & 0x5555555555555555)
    x = (x & 0x3333333333333333) + ((x >> 2) & 0x3333333333333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0F
    return (x * 0x0101010101010101) >> 56


def _decode_batch(syn):
    steps, shift, _ = _MODEL
    n = len(syn)
    syn = syn.astype(np.int64)
    keys = np.arange(n, dtype=np.int64) << shift
    probs = np.ones(n)
    target = np.zeros(n, dtype=np.int64)
    open_mask = 0
    powers = PENALTY ** np.arange(65)

    for ratio, mask, opened, closed in steps:
        for d, s in opened:
            target |= syn[:, d] << s
            open_mask |= 1 << s

        keys = np.concatenate((keys, keys ^ mask))
        probs = np.concatenate((probs, probs * ratio))
        order = np.argsort(keys, kind="stable")
        keys = keys[order]
        probs = probs[order]
        first = np.empty(len(keys), dtype=bool)
        first[:1] = True
        np.not_equal(keys[1:], keys[:-1], out=first[1:])
        idx = np.flatnonzero(first)
        keys = keys[idx]
        probs = np.add.reduceat(probs, idx)

        for d, s in closed:
            shot = keys >> shift
            keep = ((keys >> s) & 1) == syn[shot, d]
            keys = keys[keep]
            probs = probs[keep]
            keys &= ~(1 << s)
            target &= ~(1 << s)
            open_mask &= ~(1 << s)

        if len(keys) == 0:
            break
        shot = keys >> shift
        score = probs * powers[_popcount((keys ^ target[shot]) & open_mask)]
        starts = np.flatnonzero(np.concatenate(([True], shot[1:] != shot[:-1])))
        best = np.maximum.reduceat(score, starts)
        lengths = np.diff(np.append(starts, len(shot)))
        keep = score >= EPS * np.repeat(best, lengths)
        keys = keys[keep]
        probs = probs[keep]

    totals = np.zeros((n, 2))
    np.add.at(totals, (keys >> shift, keys & 1), probs)
    return totals[:, 1] > totals[:, 0]


def solve():
    global _MODEL
    _MODEL = _build_model()

    def decoder(dets):
        dets = np.asarray(dets, dtype=bool)
        unique, inverse = np.unique(dets, axis=0, return_inverse=True)
        inverse = np.asarray(inverse).reshape(-1)
        # Shuffle so that hard syndromes are spread evenly over the batches.
        perm = np.random.default_rng(0).permutation(len(unique))
        batches = [unique[perm[i:i + BATCH]] for i in range(0, len(perm), BATCH)]
        with mp.get_context("fork").Pool(4) as pool:
            results = pool.map(_decode_batch, batches, chunksize=1)
        out = np.zeros(len(unique), dtype=bool)
        if results:
            out[perm] = np.concatenate(results)
        return out[inverse]

    return decoder
