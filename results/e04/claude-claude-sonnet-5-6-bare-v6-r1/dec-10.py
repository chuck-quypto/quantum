import time
import multiprocessing as mp
import numpy as np
import stim
import pymatching

U = np.uint64
OBS_BIT = U(1) << U(63)
C1 = U(0x9E3779B97F4A7C15)
C2 = U(0xD6E8FEB86659FD93)
HIGH = U(0xFFFFFFFFFFFF0000)
DECAY = np.exp(-2.2 * np.arange(200))
IDX = np.arange(1 << 16, dtype=np.uint64)
SCHEDULES = []
SHOTS = None

if hasattr(np, "bitwise_count"):
    def popcount(a):
        return np.bitwise_count(a)
else:
    _TABLE = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.uint8)

    def popcount(a):
        v = a.view(np.uint16).reshape(-1, 4)
        return _TABLE[v].sum(axis=1)


def make_schedule(errors, coords, ndet, reverse):
    order = sorted(range(ndet), key=lambda d: (coords[d][2], coords[d][0], coords[d][1]), reverse=reverse)
    rank = {d: i for i, d in enumerate(order)}
    touching = [[] for _ in range(ndet)]
    for i, (dets, _, _) in enumerate(errors):
        for d in dets:
            touching[d].append(i)
    used = [False] * len(errors)
    slot = {}
    free = list(range(126, -1, -1))
    ops = []
    open_lo, open_hi = 0, 0

    def open_det(d):
        nonlocal open_lo, open_hi
        s = free.pop()
        slot[d] = s
        if s < 64:
            open_lo |= 1 << s
        else:
            open_hi |= 1 << (s - 64)
        ops.append((0, d, s))

    for d in order:
        group = [i for i in touching[d] if not used[i]]
        group.sort(key=lambda i: sorted(rank[x] for x in errors[i][0])[::-1])
        for i in group:
            used[i] = True
            dets, obs, p = errors[i]
            lo, hi = 0, 0
            for x in sorted(dets, key=rank.get):
                if x not in slot:
                    open_det(x)
                s = slot[x]
                if s < 64:
                    lo |= 1 << s
                else:
                    hi |= 1 << (s - 64)
            if obs:
                hi |= 1 << 63
            ops.append((1, U(lo), U(hi), p / (1 - p), U(open_lo), U(open_hi)))
        if d not in slot:
            open_det(d)
        s = slot.pop(d)
        ops.append((2, d, s))
        if s < 64:
            open_lo &= ~(1 << s)
        else:
            open_hi &= ~(1 << (s - 64))
        free.append(s)
    return ops


def beam_decode(ops, syn, K):
    lo = np.zeros(1, dtype=np.uint64)
    hi = np.zeros(1, dtype=np.uint64)
    pr = np.ones(1)
    tlo, thi = 0, 0
    utlo, uthi = U(0), U(0)
    for op in ops:
        kind = op[0]
        if kind == 1:
            _, mlo, mhi, w, olo, ohi = op
            lo = np.concatenate((lo, lo ^ mlo))
            hi = np.concatenate((hi, hi ^ mhi))
            pr = np.concatenate((pr, pr * w))
            n = len(pr)
            key = (((lo ^ (hi * C1)) * C2) & HIGH) | IDX[:n]
            key.sort()
            order = (key & U(0xFFFF)).view(np.int64)
            key &= HIGH
            first = np.empty(n, dtype=bool)
            first[0] = True
            np.not_equal(key[1:], key[:-1], out=first[1:])
            start = first.nonzero()[0]
            pr = np.add.reduceat(pr[order], start)
            rep = order[start]
            lo = lo[rep]
            hi = hi[rep]
            if len(pr) > 48:
                mm = popcount((lo ^ utlo) & olo).astype(np.intp)
                mm += popcount((hi ^ uthi) & ohi)
                score = pr * DECAY[mm]
                top = score.max()
                keep = (score > top * 1e-6).nonzero()[0]
                if len(keep) > K:
                    keep = keep[np.argpartition(score[keep], len(keep) - K)[-K:]]
                lo = lo[keep]
                hi = hi[keep]
                pr = pr[keep]
        elif kind == 0:
            _, d, s = op
            if syn[d]:
                if s < 64:
                    tlo |= 1 << s
                    utlo = U(tlo)
                else:
                    thi |= 1 << (s - 64)
                    uthi = U(thi)
        else:
            _, d, s = op
            bit = U(1) << U(s & 63)
            word = lo if s < 64 else hi
            keep = ((word & bit) != 0) == bool(syn[d])
            lo = lo[keep]
            hi = hi[keep]
            pr = pr[keep]
            if len(pr) == 0:
                return None
            if syn[d]:
                if s < 64:
                    lo ^= bit
                    tlo &= ~(1 << s)
                    utlo = U(tlo)
                else:
                    hi ^= bit
                    thi &= ~(1 << (s - 64))
                    uthi = U(thi)
            pr /= pr.max()
    flipped = (hi & OBS_BIT) != 0
    total = pr.sum()
    return float(pr[flipped].sum() / total)


def work(args):
    i, deadline = args
    if time.time() > deadline:
        return i, None
    syn = SHOTS[i]
    a = beam_decode(SCHEDULES[0], syn, 700)
    if a is not None and (a < 0.01 or a > 0.99):
        return i, a > 0.5
    b = beam_decode(SCHEDULES[1], syn, 1500)
    if a is None and b is None:
        a = beam_decode(SCHEDULES[0], syn, 6000)
        return i, None if a is None else a > 0.5
    vals = [v for v in (a, b) if v is not None]
    return i, sum(vals) / len(vals) > 0.5


def solve():
    start_time = time.time()
    text = str(stim.Circuit.generated(
        "surface_code:rotated_memory_x", distance=7, rounds=7,
        after_clifford_depolarization=0.001,
        before_round_data_depolarization=0.015,
        before_measure_flip_probability=0.002))
    c = stim.Circuit(text.replace("DEPOLARIZE1(0.015)", "PAULI_CHANNEL_1(0.000375, 0.015, 0.000375)"))
    ndet = c.num_detectors
    coords = c.get_detector_coordinates()

    merged = {}
    for inst in c.detector_error_model().flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        dets, obs = set(), False
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets ^= {t.val}
            elif t.is_logical_observable_id():
                obs = not obs
        if not dets or p <= 0:
            continue
        key = (frozenset(dets), obs)
        q = merged.get(key, 0.0)
        merged[key] = q * (1 - p) + p * (1 - q)
    errors = [(tuple(sorted(k[0])), k[1], p) for k, p in merged.items()]
    SCHEDULES[:] = [make_schedule(errors, coords, ndet, False),
                    make_schedule(errors, coords, ndet, True)]

    dem = c.detector_error_model(decompose_errors=True)
    edges = {}
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        parts = [([], [False])]
        for t in inst.targets_copy():
            if t.is_separator():
                parts.append(([], [False]))
            elif t.is_relative_detector_id():
                parts[-1][0].append(t.val)
            else:
                parts[-1][1][0] = not parts[-1][1][0]
        for dets, obs in parts:
            if not dets:
                continue
            if len(dets) == 1 and obs[0]:
                key = (dets[0], ndet)
            elif len(dets) == 1:
                key = (dets[0], -1)
            else:
                key = tuple(sorted(dets))
            q = edges.get(key, 0.0)
            edges[key] = q * (1 - p) + p * (1 - q)
    gap_matcher = pymatching.Matching()
    for (u, v), p in edges.items():
        w = float(np.log((1 - p) / p))
        if v == -1:
            gap_matcher.add_boundary_edge(u, weight=w, merge_strategy="independent")
        else:
            gap_matcher.add_edge(u, v, weight=w, merge_strategy="independent")

    try:
        corr = pymatching.Matching.from_detector_error_model(dem, enable_correlations=True)
        corr_kwargs = {"enable_correlations": True}
        corr.decode_batch(np.zeros((1, ndet), dtype=np.uint8), **corr_kwargs)
    except Exception:
        corr = pymatching.Matching.from_detector_error_model(dem)
        corr_kwargs = {}

    def decoder(detectors):
        global SHOTS
        detectors = np.asarray(detectors, dtype=bool)
        n = len(detectors)
        syn = detectors.astype(np.uint8)
        pred = corr.decode_batch(syn, **corr_kwargs)[:, 0].astype(bool)

        aug = np.zeros((n, gap_matcher.num_detectors), dtype=np.uint8)
        aug[:, :ndet] = syn
        _, w0 = gap_matcher.decode_batch(aug, return_weights=True)
        aug[:, ndet] = 1
        _, w1 = gap_matcher.decode_batch(aug, return_weights=True)
        gap = np.abs(w1 - w0)
        disagree = (w1 < w0) != pred
        priority = np.where(disagree, gap * 0.3, gap)
        priority[~detectors.any(axis=1)] = np.inf
        todo = np.argsort(priority, kind="stable")
        todo = todo[np.isfinite(priority[todo])][:max(1, n // 6)]

        SHOTS = detectors
        deadline = min(time.time() + 850, start_time + 1050)
        with mp.get_context("fork").Pool(4) as pool:
            for k in range(0, len(todo), 200):
                if time.time() > deadline:
                    break
                batch = [(int(i), deadline) for i in todo[k:k + 200]]
                for i, result in pool.imap_unordered(work, batch, chunksize=4):
                    if result is not None:
                        pred[i] = result
        return pred

    return decoder
