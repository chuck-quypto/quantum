import time
import heapq
import multiprocessing as mp

import numpy as np
import stim
import pymatching

OBS_BIT = np.uint64(1) << np.uint64(63)
BEAM = 160
TABLE = 96
_STEPS = None


def make_circuit():
    base = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=5,
        rounds=5,
        after_clifford_depolarization=0.001,
        before_round_data_depolarization=0.006,
        before_measure_flip_probability=0.002,
    )
    return stim.Circuit(
        str(base).replace("DEPOLARIZE1(0.006)", "PAULI_CHANNEL_1(0.00015, 0.006, 0.00015)")
    )


def build_steps(circuit):
    """Precompute, per detector, the likely combinations of errors that start there."""
    dem = circuit.detector_error_model(approximate_disjoint_errors=True).flattened()
    n = circuit.num_detectors
    coords = circuit.get_detector_coordinates()
    order = sorted(range(n), key=lambda d: (coords[d][2], coords[d][0], coords[d][1]))
    rank = {d: i for i, d in enumerate(order)}

    mechanisms = {}
    for inst in dem:
        if inst.type != "error":
            continue
        dets, obs = set(), 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets ^= {rank[t.val]}
            elif t.is_logical_observable_id():
                obs ^= 1
        if not dets:
            continue
        key = (frozenset(dets), obs)
        p = inst.args_copy()[0]
        q = mechanisms.get(key, 0.0)
        mechanisms[key] = p * (1 - q) + q * (1 - p)

    groups = [[] for _ in range(n)]
    for (dets, obs), p in mechanisms.items():
        groups[min(dets)].append((dets, obs, p))

    slot, free, next_slot = {}, [], 0
    steps = []
    for k in range(n):
        for d in [k] + sorted(x for g in groups[k] for x in g[0]):
            if d not in slot:
                if free:
                    slot[d] = heapq.heappop(free)
                else:
                    slot[d] = next_slot
                    next_slot += 1
        assert next_slot <= 63
        table = {0: 1.0}
        for dets, obs, p in groups[k]:
            mask = obs << 63
            for d in dets:
                mask |= 1 << slot[d]
            new = {m: v * (1 - p) for m, v in table.items()}
            for m, v in table.items():
                new[m ^ mask] = new.get(m ^ mask, 0.0) + v * p
            if len(new) > 1500:
                new = dict(heapq.nlargest(1500, new.items(), key=lambda kv: kv[1]))
            table = new
        s = slot.pop(k)
        parts = []
        for parity in (0, 1):
            items = [kv for kv in table.items() if (kv[0] >> s) & 1 == parity]
            items = heapq.nlargest(TABLE, items, key=lambda kv: kv[1])
            parts.append((
                np.array([m for m, _ in items], dtype=np.uint64),
                np.array([v for _, v in items], dtype=np.float64),
            ))
        heapq.heappush(free, s)
        steps.append((order[k], np.uint64(s), parts))
    return steps


def ml_decode(syndrome):
    """Beam-limited maximum-likelihood decoding of one shot. Returns None on failure."""
    keys = np.zeros(1, dtype=np.uint64)
    probs = np.ones(1)
    one = np.uint64(1)
    for det, s, parts in _STEPS:
        bit = int(syndrome[det])
        has = ((keys >> s) & one).astype(bool)
        ks, ps = [], []
        for current in (0, 1):
            sel = has if current else ~has
            masks, mp_ = parts[bit ^ current]
            if masks.size == 0:
                continue
            ks.append((keys[sel][:, None] ^ masks[None, :]).ravel())
            ps.append((probs[sel][:, None] * mp_[None, :]).ravel())
        if not ks:
            return None
        keys = np.concatenate(ks)
        probs = np.concatenate(ps)
        if keys.size == 0:
            return None
        limit = BEAM * 6
        if keys.size > limit:
            top = np.argpartition(probs, keys.size - limit)[-limit:]
            keys, probs = keys[top], probs[top]
        idx = np.argsort(keys)
        keys, probs = keys[idx], probs[idx]
        first = np.empty(keys.size, dtype=bool)
        first[0] = True
        np.not_equal(keys[1:], keys[:-1], out=first[1:])
        starts = np.flatnonzero(first)
        keys = keys[starts]
        probs = np.add.reduceat(probs, starts)
        if keys.size > BEAM:
            top = np.argpartition(probs, keys.size - BEAM)[-BEAM:]
            keys, probs = keys[top], probs[top]
        if bit:
            keys = keys ^ (one << s)
        total = probs.sum()
        if not total > 0:
            return None
        probs = probs / total
    flipped = (keys & OBS_BIT) != 0
    return bool(probs[flipped].sum() > probs[~flipped].sum())


def _work(args):
    ids, syndromes, deadline = args
    out = []
    for syndrome in syndromes:
        if time.time() > deadline:
            break
        out.append(ml_decode(syndrome))
    return ids[:len(out)], out


def gap_model(circuit):
    """Matching graph with the observable turned into an extra detector."""
    dem = circuit.detector_error_model(
        decompose_errors=True, approximate_disjoint_errors=True
    ).flattened()
    extra = stim.target_relative_detector_id(circuit.num_detectors)
    out = stim.DetectorErrorModel()
    for inst in dem:
        if inst.type != "error":
            out.append(inst)
            continue
        targets, component = [], []
        for t in inst.targets_copy() + [stim.target_separator()]:
            if t.is_separator():
                flips = sum(x.is_logical_observable_id() for x in component) % 2
                dets = sum(x.is_relative_detector_id() for x in component)
                if flips and dets < 2:
                    component.append(extra)
                targets += component + [t]
                component = []
            else:
                component.append(t)
        out.append("error", inst.args_copy(), targets[:-1])
    out.append("detector", [], [extra])
    return out


def solve():
    global _STEPS
    circuit = make_circuit()
    _STEPS = build_steps(circuit)
    model = gap_model(circuit)
    try:
        matching = pymatching.Matching.from_detector_error_model(model, enable_correlations=True)
        kwargs = {"enable_correlations": True}
        matching.decode_batch(
            np.zeros((1, circuit.num_detectors + 1), dtype=bool), **kwargs
        )
    except (TypeError, ValueError):
        matching = pymatching.Matching.from_detector_error_model(model)
        kwargs = {}

    def decoder(dets):
        start = time.time()
        dets = np.asarray(dets, dtype=bool)
        shots = dets.shape[0]
        weights = []
        augmented = np.zeros((shots, dets.shape[1] + 1), dtype=bool)
        augmented[:, :-1] = dets
        for value in (False, True):
            augmented[:, -1] = value
            _, w = matching.decode_batch(augmented, return_weights=True, **kwargs)
            weights.append(w)
        pred = weights[1] < weights[0]
        gap = np.abs(weights[1] - weights[0])

        hard = np.flatnonzero((gap < 12.0) & dets.any(axis=1))
        hard = hard[np.argsort(gap[hard], kind="stable")]
        if hard.size == 0:
            return pred
        packed = np.packbits(dets[hard], axis=1)
        _, first, inverse = np.unique(packed, axis=0, return_index=True, return_inverse=True)
        inverse = np.asarray(inverse).ravel()
        priority = np.argsort(first)  # unique syndromes, smallest gap first
        priority = priority[:60000]

        deadline = start + 75.0
        chunk = 32
        jobs = (
            (priority[i:i + chunk], dets[hard[first[priority[i:i + chunk]]]], deadline)
            for i in range(0, priority.size, chunk)
        )
        result = np.full(first.size, -1, dtype=np.int8)
        with mp.get_context("fork").Pool(4) as pool:
            for ids, values in pool.imap_unordered(_work, jobs):
                for i, v in zip(ids, values):
                    if v is not None:
                        result[i] = v
        answers = result[inverse]
        done = answers >= 0
        pred[hard[done]] = answers[done].astype(bool)
        return pred

    return decoder
