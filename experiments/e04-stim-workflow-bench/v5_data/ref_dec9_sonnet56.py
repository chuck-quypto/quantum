import time
import multiprocessing as mp

import numpy as np
import stim
import pymatching

BEAM = 128
FLAG = np.uint64(1 << 52)
SHIFT = np.uint64(9)
LOW = np.uint64(511)
_G = {}


def _popcount(x):
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    table = _G["pop16"]
    out = table[(x & np.uint64(0xFFFF)).astype(np.int64)]
    for s in (16, 32, 48):
        out = out + table[((x >> np.uint64(s)) & np.uint64(0xFFFF)).astype(np.int64)]
    return out


def _circuit():
    text = str(stim.Circuit.generated(
        "surface_code:rotated_memory_x", distance=5, rounds=5,
        after_clifford_depolarization=0.001,
        before_round_data_depolarization=0.006,
        before_measure_flip_probability=0.002))
    return stim.Circuit(text.replace(
        "DEPOLARIZE1(0.006)", "PAULI_CHANNEL_1(0.00015, 0.006, 0.00015)"))


def _build_plan(c):
    """Order the error mechanisms and assign reusable bit slots to detectors."""
    merged = {}
    for inst in c.detector_error_model().flattened():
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
        q = merged.get(key, 0.0)
        merged[key] = q * (1 - p) + p * (1 - q)

    coords = c.get_detector_coordinates()
    order = sorted(range(c.num_detectors),
                   key=lambda d: (coords[d][2], coords[d][0], coords[d][1]))
    rank = {d: i for i, d in enumerate(order)}
    errors = [(sorted(rank[d] for d in k[0]), k[1], p)
              for k, p in merged.items() if k[0] and p > 0]
    errors.sort(key=lambda e: (e[0][0], e[0][-1]))
    last = {}
    for i, (ds, _, _) in enumerate(errors):
        for r in ds:
            last[r] = i

    slot, free, used = {}, [], 1  # slot 0 holds the observable
    steps = []
    for i, (ds, obs, p) in enumerate(errors):
        opened = []
        mask = obs
        for r in ds:
            if r not in slot:
                if free:
                    slot[r] = free.pop()
                else:
                    slot[r] = used
                    used += 1
                opened.append((slot[r], order[r]))
            mask |= 1 << slot[r]
        closed = []
        for r in ds:
            if last[r] == i:
                closed.append((slot[r], order[r]))
                free.append(slot[r])
        steps.append((np.uint64(mask), p, opened, closed))
    assert used < 52
    return steps


def _beam_decode(syn):
    """Approximate maximum-likelihood decoding of a batch of syndromes."""
    B = syn.shape[0]
    K = BEAM
    empty = FLAG | np.arange(K, dtype=np.uint64)
    keys = np.tile(empty, (B, 1))
    probs = np.zeros((B, K))
    keys[:, 0] = 0
    probs[:, 0] = 1.0
    want = np.zeros(B, dtype=np.uint64)
    open_mask = 0
    idx = np.arange(2 * K, dtype=np.uint64)
    empty2 = FLAG | idx
    rows = np.arange(B)[:, None]
    row2 = rows * (2 * K)
    hpow = 0.1 ** np.arange(65)

    for mask, q, opened, closed in _G["steps"]:
        for s, d in opened:
            open_mask |= 1 << s
            want |= syn[:, d].astype(np.uint64) << np.uint64(s)

        both = np.concatenate((keys, keys ^ mask), axis=1)
        pboth = np.concatenate((probs * (1 - q), probs * q), axis=1)
        packed = (both << SHIFT) | idx
        packed.sort(axis=1)
        perm = (packed & LOW).view(np.int64)
        k = packed >> SHIFT
        p = pboth.ravel()[row2 + perm]
        same = k[:, 1:] == k[:, :-1]
        moved = p[:, 1:] * same
        p[:, 1:] -= moved
        p[:, :-1] += moved

        if closed:
            cm = 0
            for s, _ in closed:
                cm |= 1 << s
            open_mask &= ~cm
            cm = np.uint64(cm)
            p *= ((k ^ want[:, None]) & cm) == 0
            k &= ~cm
            want &= ~cm

        miss = _popcount((k ^ want[:, None]) & np.uint64(open_mask & ~1))
        score = p * hpow[miss]
        sel = np.argpartition(score, K, axis=1)[:, K:]
        flat = row2 + sel
        probs = p.ravel()[flat]
        keys = k.ravel()[flat]
        keys = np.where(probs > 0, keys, empty2[:K])
        top = probs.max(axis=1, keepdims=True)
        top[top == 0] = 1
        probs /= top

    bit = (keys & np.uint64(1)).astype(bool)
    p1 = (probs * bit).sum(axis=1)
    p0 = (probs * ~bit).sum(axis=1)
    return p1 > p0, (p0 + p1) > 0


def _work(job):
    ids, syn, deadline = job
    if time.monotonic() > deadline:
        return ids, None, None
    pred, ok = _beam_decode(syn)
    return ids, pred, ok


def _gap_dem(c):
    """Matching graph in which the observable is exposed as an extra detector."""
    n = c.num_detectors
    out = stim.DetectorErrorModel()
    for inst in c.detector_error_model(decompose_errors=True).flattened():
        if inst.type != "error":
            out.append(inst)
            continue
        targets, comp = [], []
        for t in inst.targets_copy() + [stim.target_separator()]:
            if t.is_separator():
                if any(x.is_logical_observable_id() for x in comp):
                    if sum(x.is_relative_detector_id() for x in comp) > 1:
                        raise ValueError("observable on a bulk edge")
                    comp.append(stim.target_relative_detector_id(n))
                targets += comp + [t]
                comp = []
            else:
                comp.append(t)
        out.append("error", inst.args_copy(), targets[:-1])
    return out


def solve():
    c = _circuit()
    if not hasattr(np, "bitwise_count"):
        _G["pop16"] = np.array([bin(i).count("1") for i in range(1 << 16)],
                               dtype=np.uint8)
    _G["steps"] = _build_plan(c)
    dem = c.detector_error_model(decompose_errors=True)
    corr = pymatching.Matching.from_detector_error_model(
        dem, enable_correlations=True)
    plain = pymatching.Matching.from_detector_error_model(dem)
    try:
        gap_matcher = pymatching.Matching.from_detector_error_model(
            _gap_dem(c), enable_correlations=True)
    except ValueError:
        gap_matcher = None

    def decode(dets):
        start = time.monotonic()
        dets = np.asarray(dets, dtype=bool)
        shots = dets.shape[0]
        base = corr.decode_batch(dets, enable_correlations=True)[:, 0].astype(bool)
        other = plain.decode_batch(dets)[:, 0].astype(bool)
        weight = dets.sum(axis=1)

        if gap_matcher is not None:
            ext = np.zeros((shots, dets.shape[1] + 1), dtype=np.uint8)
            ext[:, :-1] = dets
            ws = []
            for b in (0, 1):
                ext[:, -1] = b
                _, w = gap_matcher.decode_batch(
                    ext, enable_correlations=True, return_weights=True)
                ws.append(w)
            gap = np.abs(ws[1] - ws[0])
        else:
            gap = 100.0 / (1.0 + weight)
        gap = np.where(base != other, gap * 0.25, gap)

        hard = np.nonzero((weight >= 2) & (gap < 12.0))[0]
        result = base.copy()
        if hard.size == 0:
            return result
        uniq, first, inverse = np.unique(
            dets[hard], axis=0, return_index=True, return_inverse=True)
        inverse = inverse.reshape(-1)
        priority = np.argsort(gap[hard][first], kind="stable")
        answer = base[hard][first].copy()

        deadline = start + 80.0
        batch = 32
        jobs = ((priority[i:i + batch], uniq[priority[i:i + batch]], deadline)
                for i in range(0, priority.size, batch))
        with mp.get_context("fork").Pool(4) as pool:
            for ids, pred, ok in pool.imap_unordered(_work, jobs):
                if pred is not None:
                    answer[ids[ok]] = pred[ok]
        result[hard] = answer[inverse]
        return result

    return decode
