import multiprocessing as mp

import numpy as np
import stim

SHIFT = 40          # bits of a key used for the detector state; the shot id sits above them
_G = None           # decoding plan, inherited by forked workers


def _build_plan():
    c = stim.Circuit.generated(
        "color_code:memory_xyz", distance=5, rounds=5,
        after_clifford_depolarization=0.002,
        before_round_data_depolarization=0.002,
        before_measure_flip_probability=0.002,
        after_reset_flip_probability=0.002)
    dem = c.detector_error_model(decompose_errors=False).flattened()
    nd = dem.num_detectors

    errs = {}
    for ins in dem:
        if ins.type != "error":
            continue
        q = ins.args_copy()[0]
        dets, obs = set(), 0
        for t in ins.targets_copy():
            if t.is_relative_detector_id():
                dets ^= {t.val}
            elif t.is_logical_observable_id():
                obs ^= 1
        if not dets:
            continue
        key = (frozenset(dets), obs)
        old = errs.get(key, 0.0)
        errs[key] = old * (1 - q) + q * (1 - old)

    coords = c.get_detector_coordinates()
    order = sorted(range(nd), key=lambda d: (tuple(coords[d][::-1]), d))
    pos = {d: i for i, d in enumerate(order)}

    # Heuristic: estimated log-cost of explaining an unmatched detector later.
    cost = np.full(nd, -20.0)
    for (dets, _), q in errs.items():
        w = np.log(q / (1 - q)) / len(dets)
        for d in dets:
            cost[d] = max(cost[d], w)

    groups = [[] for _ in range(nd)]
    for (dets, obs), q in errs.items():
        ds = sorted(dets, key=pos.get)
        groups[pos[ds[0]]].append((ds, obs, q))

    slot = {}
    free = list(range(SHIFT - 1, 0, -1))   # bit 0 holds the observable
    steps = []
    for i, d in enumerate(order):
        for ds, obs, q in sorted(groups[i], key=lambda e: [pos[x] for x in e[0]]):
            new = []
            for x in ds:
                if x not in slot:
                    slot[x] = free.pop()
                    new.append((x, slot[x]))
            mask = obs
            for x in ds:
                mask |= 1 << slot[x]
            openmask = 0
            bitcost = np.zeros(SHIFT)
            for x, s in slot.items():
                openmask |= 1 << s
                bitcost[s] = cost[x]
            nbytes = max(slot.values()) // 8 + 1
            byte = np.arange(256)
            tables = [sum(((byte >> j) & 1) * bitcost[8 * b + j] for j in range(8))
                      for b in range(nbytes)]
            steps.append(("err", new, np.int64(mask), q / (1 - q),
                          np.int64(openmask), tables))
        if d in slot:
            s = slot.pop(d)
            free.append(s)
            steps.append(("close", d, s))
    return nd, steps


def _decode_batch(syn, K, T):
    """Beam-pruned maximum-likelihood sweep over all error mechanisms."""
    _, steps = _G
    n = len(syn)
    keys = np.arange(n, dtype=np.int64) << SHIFT
    probs = np.ones(n)
    synw = np.zeros(n, dtype=np.int64)

    for st in steps:
        if st[0] == "close":
            _, d, s = st
            shot = keys >> SHIFT
            keep = ((keys >> s) & 1) == syn[shot, d]
            keys = keys[keep] & ~np.int64(1 << s)
            probs = probs[keep]
            synw &= ~np.int64(1 << s)
            # clearing a bit that is constant per shot keeps keys sorted
            continue

        _, new, mask, odds, openmask, tables = st
        for d, s in new:
            synw |= syn[:, d].astype(np.int64) << s

        m = len(keys)
        if m == 0:
            break
        k2 = np.concatenate((keys, keys ^ mask))
        p2 = np.concatenate((probs, probs * odds))
        idx = np.argsort(k2)
        k2 = k2[idx]
        p2 = p2[idx]
        first = np.empty(len(k2), dtype=bool)
        first[0] = True
        np.not_equal(k2[1:], k2[:-1], out=first[1:])
        where = np.flatnonzero(first)
        keys = k2[where]
        probs = np.add.reduceat(p2, where)

        shot = keys >> SHIFT
        mism = (keys ^ synw[shot]) & openmask
        score = np.log(probs)
        for b, tab in enumerate(tables):
            score += tab.take((mism >> (8 * b)) & 255)

        starts = np.flatnonzero(np.concatenate(([True], shot[1:] != shot[:-1])))
        counts = np.diff(np.append(starts, len(shot)))
        best = np.repeat(np.maximum.reduceat(score, starts), counts)
        gap = best - score
        keep = gap <= T
        keys, probs, gap, shot = keys[keep], probs[keep], gap[keep], shot[keep]

        counts = np.bincount(shot, minlength=n)
        if counts.max(initial=0) > K:
            big = np.flatnonzero(counts[shot] > K)
            sb = shot[big]
            o = np.argsort(sb * (T + 1.0) + gap[big])
            sorted_shot = sb[o]
            begin = np.searchsorted(sorted_shot, sorted_shot, side="left")
            rank = np.arange(len(o)) - begin
            keep = np.ones(len(keys), dtype=bool)
            keep[big[o[rank >= K]]] = False
            keys, probs = keys[keep], probs[keep]

    shot = keys >> SHIFT
    obs = keys & 1
    p0 = np.bincount(shot[obs == 0], weights=probs[obs == 0], minlength=n)
    p1 = np.bincount(shot[obs == 1], weights=probs[obs == 1], minlength=n)
    tot = p0 + p1
    conf = np.where(tot > 0, np.abs(p1 - p0) / np.where(tot > 0, tot, 1), 0.0)
    return p1 > p0, conf, tot > 0


def _work(args):
    return _decode_batch(*args)


def _run(pool, syn, K, T, batch):
    jobs = [(syn[i:i + batch], K, T) for i in range(0, len(syn), batch)]
    res = pool.map(_work, jobs, chunksize=1) if pool else [_work(j) for j in jobs]
    return tuple(np.concatenate([r[i] for r in res]) for i in range(3))


def solve():
    global _G
    _G = _build_plan()

    def decode(dets):
        dets = np.asarray(dets, dtype=bool)
        uniq, inv = np.unique(dets, axis=0, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        # spread heavy syndromes evenly across batches
        perm = np.random.default_rng(0).permutation(len(uniq))
        syn = uniq[perm]

        try:
            pool = mp.get_context("fork").Pool(4)
        except (ValueError, OSError):
            pool = None
        try:
            pred, conf, alive = _run(pool, syn, 100, 12.0, 1000)
            hard = np.flatnonzero((conf < 0.9) | ~alive)
            if len(hard):
                p2, _, alive2 = _run(pool, syn[hard], 600, 16.0, 200)
                pred[hard[alive2]] = p2[alive2]
        finally:
            if pool:
                pool.close()
                pool.join()

        out = np.empty(len(uniq), dtype=bool)
        out[perm] = pred
        return out[inv]

    return decode
