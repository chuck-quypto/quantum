import time
import multiprocessing as mp

import numpy as np
import pymatching
import stim

BEAM = 800
CUTOFF = 1e-6
PENALTY = 0.12
SHIFT = 13
TIME_BUDGET = 420.0
GAP_LIMIT = 10.0

_G = {}


def make_circuit():
    text = str(stim.Circuit.generated(
        "surface_code:rotated_memory_x", distance=5, rounds=5,
        after_clifford_depolarization=0.001,
        before_round_data_depolarization=0.006,
        before_measure_flip_probability=0.002))
    return stim.Circuit(text.replace(
        "DEPOLARIZE1(0.006)", "PAULI_CHANNEL_1(0.00015, 0.006, 0.00015)"))


def popcount(x):
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    x = x - ((x >> 1) & 0x5555555555555555)
    x = (x & 0x3333333333333333) + ((x >> 2) & 0x3333333333333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0F
    return (x * 0x0101010101010101) >> 56


def build_sweep(circuit):
    """Precompute the order of error mechanisms and the bit slot of each open detector."""
    dem = circuit.detector_error_model(decompose_errors=False).flattened()
    mech = {}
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
        if not dets:
            continue
        key = (frozenset(dets), obs)
        q = mech.get(key, 0.0)
        mech[key] = q * (1 - p) + p * (1 - q)

    coords = circuit.get_detector_coordinates()
    order = sorted(coords, key=lambda d: (coords[d][2], coords[d][1], coords[d][0]))
    rank = {d: i for i, d in enumerate(order)}
    items = sorted(mech.items(),
                   key=lambda kv: (min(rank[d] for d in kv[0][0]),
                                   max(rank[d] for d in kv[0][0])))
    last = {}
    for i, ((dets, _), _) in enumerate(items):
        for d in dets:
            last[d] = i

    slot = {}
    free = list(range(62, 0, -1))
    steps = []
    highest = 0
    for i, ((dets, obs), p) in enumerate(items):
        opened = []
        for d in sorted(dets, key=rank.get):
            if d not in slot:
                slot[d] = free.pop()
                highest = max(highest, slot[d])
                opened.append((d, 1 << slot[d]))
        mask = obs
        for d in dets:
            mask |= 1 << slot[d]
        closed = 0
        closing = [d for d in dets if last[d] == i]
        for d in closing:
            closed |= 1 << slot[d]
        for d in closing:
            free.append(slot.pop(d))
        free.sort(reverse=True)
        steps.append((opened, mask, p / (1 - p), closed))
    assert highest + 1 + SHIFT <= 63
    return steps


def ml_decode(syndrome, fallback):
    steps = _G["steps"]
    pen = _G["pen"]
    index = _G["index"]
    keys = np.zeros(1, dtype=np.int64)
    prob = np.ones(1)
    low = (1 << SHIFT) - 1
    for opened, mask, ratio, closed in steps:
        if opened:
            init = 0
            for d, bit in opened:
                if syndrome[d]:
                    init |= bit
            if init:
                keys = keys | init
        n = keys.size
        keys = np.concatenate((keys, keys ^ mask))
        prob = np.concatenate((prob, prob * ratio))
        packed = (keys << SHIFT) | index[:2 * n]
        packed.sort()
        idx = packed & low
        keys = packed >> SHIFT
        prob = prob[idx]
        dup = np.flatnonzero(keys[1:] == keys[:-1])
        if dup.size:
            prob[dup] += prob[dup + 1]
            keep = np.ones(keys.size, dtype=bool)
            keep[dup + 1] = False
            keys = keys[keep]
            prob = prob[keep]
        if closed:
            keep = (keys & closed) == 0
            keys = keys[keep]
            prob = prob[keep]
            if keys.size == 0:
                return fallback
        score = prob * pen[popcount(keys >> 1)]
        top = score.max()
        sel = np.flatnonzero(score > top * CUTOFF)
        if sel.size > BEAM:
            sel = sel[np.argpartition(score[sel], sel.size - BEAM)[sel.size - BEAM:]]
        if sel.size < keys.size:
            keys = keys[sel]
            prob = prob[sel]
        if closed:
            prob = prob / prob.max()
    p1 = prob[(keys & 1) == 1].sum()
    p0 = prob[(keys & 1) == 0].sum()
    if p0 == p1:
        return fallback
    return bool(p1 > p0)


def _work(job):
    ids, syndromes, fallbacks, deadline = job
    out_ids, out = [], []
    for i, s, f in zip(ids, syndromes, fallbacks):
        if time.time() > deadline:
            break
        out_ids.append(i)
        out.append(ml_decode(s, bool(f)))
    return out_ids, out


def gap_model(circuit):
    """Decomposed model in which the observable is turned into an extra detector."""
    dem = circuit.detector_error_model(decompose_errors=True).flattened()
    extra = circuit.num_detectors
    lines = []
    for inst in dem:
        if inst.type != "error":
            continue
        parts = [[]]
        for t in inst.targets_copy():
            if t.is_separator():
                parts.append([])
            else:
                parts[-1].append(t)
        texts = []
        for part in parts:
            words = [f"D{t.val}" for t in part if t.is_relative_detector_id()]
            flips = sum(t.is_logical_observable_id() for t in part) % 2
            if flips and len(words) <= 1:
                words.append(f"D{extra}")
            texts.append(" ".join(words))
        lines.append(f"error({inst.args_copy()[0]!r}) " + " ^ ".join(texts))
    lines.append(f"detector D{extra}")
    return stim.DetectorErrorModel("\n".join(lines))


def solve():
    circuit = make_circuit()
    matcher = pymatching.Matching.from_detector_error_model(
        gap_model(circuit), enable_correlations=True)
    _G["steps"] = build_sweep(circuit)
    _G["pen"] = PENALTY ** np.arange(65, dtype=float)
    _G["index"] = np.arange(1 << SHIFT, dtype=np.int64)

    def decoder(dets):
        start = time.time()
        deadline = start + TIME_BUDGET
        dets = np.asarray(dets, dtype=bool)
        shots = dets.shape[0]
        weights = []
        for value in (0, 1):
            column = np.full((shots, 1), value, dtype=np.uint8)
            full = np.concatenate((dets.astype(np.uint8), column), axis=1)
            _, w = matcher.decode_batch(
                full, return_weights=True, enable_correlations=True)
            weights.append(w)
        pred = weights[1] < weights[0]
        gap = np.abs(weights[1] - weights[0])

        hard = np.flatnonzero((gap < GAP_LIMIT) & dets.any(axis=1))
        if hard.size == 0:
            return pred
        # Identical syndromes are decoded once.
        uniq, first, inverse = np.unique(
            dets[hard], axis=0, return_index=True, return_inverse=True)
        inverse = np.ravel(inverse)
        order = np.argsort(gap[hard][first], kind="stable")
        fallback = pred[hard][first]
        result = fallback.copy()
        chunk = 20
        jobs = [(order[i:i + chunk], uniq[order[i:i + chunk]],
                 fallback[order[i:i + chunk]], deadline)
                for i in range(0, order.size, chunk)]
        with mp.get_context("fork").Pool(4) as pool:
            for ids, out in pool.imap_unordered(_work, jobs):
                for i, value in zip(ids, out):
                    result[i] = value
        pred[hard] = result[inverse]
        return pred

    return decoder
