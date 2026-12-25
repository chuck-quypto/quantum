import time
import multiprocessing as mp

import numpy as np
import pymatching
import stim

K = 200                  # beam width
BATCH = 32               # shots per work unit
TIME_BUDGET = 420.0      # seconds allowed for one decoder call
PENALTY = 2.0            # ranking penalty per unresolved detection event

LOGICAL_SLOT = 61
DEAD = np.uint64(1) << np.uint64(62)

_G = {}


def _popcount(x):
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


def _make_circuit():
    text = str(stim.Circuit.generated(
        "surface_code:rotated_memory_x", distance=5, rounds=5,
        after_clifford_depolarization=0.001,
        before_round_data_depolarization=0.006,
        before_measure_flip_probability=0.002))
    text = text.replace("DEPOLARIZE1(0.006)", "PAULI_CHANNEL_1(0.00015, 0.006, 0.00015)")
    return stim.Circuit(text)


def _build_program(circuit):
    """Compile the error model into a fixed list of beam-search operations."""
    dem = circuit.detector_error_model(decompose_errors=False).flattened()
    mechs = {}
    for inst in dem:
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        dets, obs = set(), 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets ^= {t.val}
            elif t.is_logical_observable_id():
                obs ^= 1
        key = (frozenset(dets), obs)
        q = mechs.get(key, 0.0)
        mechs[key] = q * (1 - p) + p * (1 - q)

    coords = circuit.get_detector_coordinates()
    order = sorted(range(circuit.num_detectors),
                   key=lambda d: (coords[d][2], coords[d][0], coords[d][1]))
    rank = {d: i for i, d in enumerate(order)}

    by_det = {d: [] for d in order}
    for (dets, obs), p in mechs.items():
        if dets:
            first = min(dets, key=rank.get)
            by_det[first].append((sorted(rank[x] for x in dets), dets, obs, p))

    slot = {}
    free = list(range(LOGICAL_SLOT - 1, -1, -1))
    ops = []
    for d in order:
        for _, dets, obs, p in sorted(by_det[d], key=lambda m: (m[0], m[2])):
            mask = 0
            fresh = False
            for x in sorted(dets, key=rank.get):
                if x not in slot:
                    slot[x] = free.pop()
                    ops.append(("open", x, slot[x]))
                    fresh = True
                mask |= 1 << slot[x]
            if obs:
                mask |= 1 << LOGICAL_SLOT
            active = 0
            for s in slot.values():
                active |= 1 << s
            ops.append(("err", np.uint64(mask), p, np.uint64(active), fresh))
        if d in slot:
            s = slot.pop(d)
            ops.append(("close", d, s))
            free.append(s)
    return ops


def _beam_decode(syndromes, fallback):
    B = len(syndromes)
    keys = np.zeros((B, 1), dtype=np.uint64)
    probs = np.ones((B, 1))
    syn = np.zeros(B, dtype=np.uint64)
    pentab = np.exp(-PENALTY * np.arange(65))

    for op in _G["ops"]:
        if op[0] == "err":
            _, mask, p, active, fresh = op
            keys = np.concatenate((keys, keys ^ mask), axis=1)
            probs = np.concatenate((probs * (1 - p), probs * p), axis=1)
            n = keys.shape[1]
            offs = np.arange(B)[:, None] * n
            if not fresh and n > 2:
                # merge identical states
                idx = np.argsort(keys, axis=1) + offs
                keys = keys.ravel()[idx]
                probs = probs.ravel()[idx]
                same = keys[:, 1:] == keys[:, :-1]
                if same.any():
                    moved = probs[:, 1:] * same
                    probs[:, :-1] += moved
                    probs[:, 1:] -= moved
                    keys[:, 1:][same] |= DEAD
            if n > K:
                score = probs * pentab[_popcount((keys ^ syn[:, None]) & active)]
                idx = np.argpartition(score, n - K, axis=1)[:, n - K:] + offs
                keys = keys.ravel()[idx]
                probs = probs.ravel()[idx]
        elif op[0] == "open":
            _, d, s = op
            syn |= syndromes[:, d].astype(np.uint64) << np.uint64(s)
        else:
            _, d, s = op
            s = np.uint64(s)
            bit = np.uint64(1) << s
            bad = (((keys ^ syn[:, None]) >> s) & np.uint64(1)).astype(bool)
            probs[bad] = 0.0
            keys[bad] |= DEAD
            keys &= ~bit
            syn &= ~bit
            top = probs.max(axis=1, keepdims=True)
            top[top == 0] = 1.0
            probs /= top

    logical = ((keys >> np.uint64(LOGICAL_SLOT)) & np.uint64(1)).astype(bool)
    p1 = (probs * logical).sum(axis=1)
    p0 = (probs * ~logical).sum(axis=1)
    return np.where(p0 + p1 > 0, p1 > p0, fallback)


def _work(job):
    indices, syndromes, fallback, deadline = job
    if time.time() > deadline:
        return indices, fallback
    return indices, _beam_decode(syndromes, fallback)


def _gap_matcher(dem, num_detectors):
    """Matching graph in which logical boundary edges end on an extra detector."""
    m = pymatching.Matching()
    extra = num_detectors
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        groups = [([], [0])]
        for t in inst.targets_copy():
            if t.is_separator():
                groups.append(([], [0]))
            elif t.is_relative_detector_id():
                groups[-1][0].append(t.val)
            elif t.is_logical_observable_id():
                groups[-1][1][0] ^= 1
        for dets, (obs,) in groups:
            w = float(np.log((1 - p) / p))
            kw = dict(weight=w, error_probability=p, merge_strategy="independent")
            if obs:
                kw["fault_ids"] = {0}
            if len(dets) == 2:
                m.add_edge(dets[0], dets[1], **kw)
            elif len(dets) == 1:
                if obs:
                    m.add_edge(dets[0], extra, **kw)
                else:
                    m.add_boundary_edge(dets[0], **kw)
    return m


def solve():
    circuit = _make_circuit()
    nd = circuit.num_detectors
    dem = circuit.detector_error_model(decompose_errors=True)
    correlated = pymatching.Matching.from_detector_error_model(dem, enable_correlations=True)
    gap_graph = _gap_matcher(dem, nd)
    _G["ops"] = _build_program(circuit)

    def decode(dets):
        start = time.time()
        dets = np.asarray(dets, dtype=bool)
        shots = len(dets)
        pred = correlated.decode_batch(dets, enable_correlations=True)[:, 0].astype(bool)

        augmented = np.zeros((shots, gap_graph.num_detectors), dtype=np.uint8)
        augmented[:, :nd] = dets
        _, w0 = gap_graph.decode_batch(augmented, return_weights=True)
        augmented[:, nd] = 1
        _, w1 = gap_graph.decode_batch(augmented, return_weights=True)
        del augmented

        priority = np.abs(w1 - w0)
        disagree = (w1 < w0) != pred
        priority[disagree] = np.minimum(priority[disagree], 1.0)
        priority[~dets.any(axis=1)] = np.inf

        order = np.argsort(priority, kind="stable")
        order = order[np.isfinite(priority[order])]
        deadline = start + TIME_BUDGET
        jobs = (
            (order[i:i + BATCH], dets[order[i:i + BATCH]], pred[order[i:i + BATCH]], deadline)
            for i in range(0, len(order), BATCH)
        )
        result = pred.copy()
        with mp.get_context("fork").Pool(4) as pool:
            for indices, values in pool.imap_unordered(_work, jobs):
                result[indices] = values
        return result

    return decode
