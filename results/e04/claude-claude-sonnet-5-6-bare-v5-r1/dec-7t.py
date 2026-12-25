import time
import multiprocessing as mp
import numpy as np
import stim

_G = {}


def _build():
    c = stim.Circuit.generated(
        "color_code:memory_xyz", distance=5, rounds=5,
        after_clifford_depolarization=0.002,
        before_round_data_depolarization=0.002,
        before_measure_flip_probability=0.002,
        after_reset_flip_probability=0.002)
    dem = c.detector_error_model().flattened()
    mech = {}
    for inst in dem:
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        dets, obs = set(), 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets ^= {t.val}
            elif t.is_logical_observable_id() and t.val == 0:
                obs ^= 1
        key = (tuple(sorted(dets)), obs)
        if not key[0]:
            continue
        q = mech.get(key, 0.0)
        mech[key] = q * (1 - p) + p * (1 - q)
    items = sorted(mech.items(), key=lambda kv: (kv[0][0][0], kv[0][0][-1], kv[0]))
    last = {}
    for i, ((dets, _), _p) in enumerate(items):
        for d in dets:
            last[d] = i
    slot, free, nslots, steps = {}, [], 0, []
    for i, ((dets, obs), p) in enumerate(items):
        opens = []
        for d in dets:
            if d not in slot:
                if free:
                    slot[d] = free.pop()
                else:
                    slot[d] = nslots
                    nslots += 1
                opens.append((d, slot[d] + 1))
        mask = obs
        for d in dets:
            mask |= 1 << (slot[d] + 1)
        close = 0
        for d in dets:
            if last[d] == i:
                close |= 1 << (slot[d] + 1)
                free.append(slot.pop(d))
        steps.append((opens, mask, p / (1 - p), close))
    return steps, nslots, c.num_detectors


def _popcount(x):
    x = x - ((x >> 1) & 0x5555555555555555)
    x = (x & 0x3333333333333333) + ((x >> 2) & 0x3333333333333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0F
    return (x * 0x0101010101010101) >> 56


def _run(syn, kmax, cut):
    steps, nslots = _G["steps"], _G["nslots"]
    n = len(syn)
    shift = nslots + 1
    slotmask = ((1 << nslots) - 1) << 1
    hpow = 0.08 ** np.arange(64)
    keys = np.arange(n, dtype=np.int64) << shift
    probs = np.ones(n)
    for opens, mask, ratio, close in steps:
        if opens:
            shot = keys >> shift
            for d, b in opens:
                keys = keys ^ (syn[shot, d] << b)
        k2 = np.concatenate((keys, keys ^ mask))
        p2 = np.concatenate((probs, probs * ratio))
        if close:
            sel = np.flatnonzero((k2 & close) == 0)
            k2 = k2[sel]
            p2 = p2[sel]
        if len(k2) == 0:
            keys, probs = k2, p2
            break
        order = np.argsort(k2, kind="stable")
        k2 = k2[order]
        p2 = p2[order]
        first = np.empty(len(k2), dtype=bool)
        first[0] = True
        np.not_equal(k2[1:], k2[:-1], out=first[1:])
        idx = np.flatnonzero(first)
        keys = k2[idx]
        probs = np.add.reduceat(p2, idx)

        shot = keys >> shift
        score = probs * hpow[_popcount(keys & slotmask)]
        counts = np.bincount(shot, minlength=n)
        counts = counts[counts > 0]
        starts = np.cumsum(counts) - counts
        mx = np.maximum.reduceat(score, starts)
        keep = score > cut * np.repeat(mx, counts)
        sel = np.flatnonzero(keep)
        keys, probs, score, shot = keys[sel], probs[sel], score[sel], shot[sel]
        counts = np.bincount(shot, minlength=n)
        if counts.max() > kmax:
            big = np.flatnonzero(counts[shot] > kmax)
            o = big[np.lexsort((-score[big], shot[big]))]
            s = shot[o]
            rank = np.arange(len(o)) - np.searchsorted(s, s, side="left")
            keep = np.ones(len(keys), dtype=bool)
            keep[o[rank >= kmax]] = False
            keys, probs = keys[keep], probs[keep]

    shot = keys >> shift
    obs = keys & 1
    tot = np.bincount(shot * 2 + obs, weights=probs, minlength=2 * n).reshape(n, 2)
    return tot[:, 1] > tot[:, 0], tot.sum(axis=1) > 0


def _work(args):
    syn, start = args
    elapsed = time.time() - start
    if elapsed < 450:
        kmax, cut = 300, 1e-5
    elif elapsed < 650:
        kmax, cut = 80, 1e-4
    else:
        kmax, cut = 20, 1e-3
    syn = syn.astype(np.int64)
    pred, ok = _run(syn, kmax, cut)
    bad = np.flatnonzero(~ok)
    if len(bad) and elapsed < 600:
        pred[bad] = _run(syn[bad], 3000, 1e-9)[0]
    return pred


def solve():
    steps, nslots, ndet = _build()
    _G["steps"] = steps
    _G["nslots"] = nslots

    def decode(dets):
        start = time.time()
        dets = np.asarray(dets, dtype=bool)
        packed = np.packbits(dets, axis=1)
        view = packed.view(np.dtype((np.void, packed.shape[1]))).ravel()
        _, index, inverse = np.unique(view, return_index=True, return_inverse=True)
        uniq = dets[index]
        # Shuffle so that every chunk has a similar mix of easy and hard syndromes.
        perm = np.random.default_rng(0).permutation(len(uniq))
        size = 200
        tasks = ((uniq[perm[i:i + size]], start) for i in range(0, len(uniq), size))
        with mp.get_context("fork").Pool(4) as pool:
            results = list(pool.imap(_work, tasks))
        pred = np.zeros(len(uniq), dtype=bool)
        pred[perm] = np.concatenate(results)
        return pred[inverse.ravel()]

    return decode
