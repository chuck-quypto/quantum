import time

import numpy as np
import stim


def solve():
    """Near maximum-likelihood decoder.

    About one fault is expected per shot, so for each distinct syndrome we sum
    the probabilities of all explanations with up to 4 faults (two levels of
    branching plus a table of all fault pairs), separately for each value of
    the observable. Unlikely syndromes get a deeper beam search.
    """
    c = stim.Circuit.generated(
        "color_code:memory_xyz",
        distance=5,
        rounds=5,
        after_clifford_depolarization=0.002,
        before_round_data_depolarization=0.002,
        before_measure_flip_probability=0.002,
        after_reset_flip_probability=0.002,
    )
    dem = c.detector_error_model().flattened()
    nd = dem.num_detectors
    assert nd <= 63

    errs = []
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
        if p > 0 and dets:
            errs.append((dets, obs, p / (1 - p)))

    # Bit 0 is the detector touched by the fewest errors, so that branching on
    # the lowest set bit keeps the search tree small.
    cnt = np.zeros(nd, dtype=np.int64)
    for dets, _, _ in errs:
        for d in dets:
            cnt[d] += 1
    order = np.argsort(cnt, kind="stable")
    bit = np.zeros(nd, dtype=np.int64)
    bit[order] = np.arange(nd)

    n = len(errs)
    ek = np.array(
        [sum(1 << int(bit[d]) for d in dets) for dets, _, _ in errs],
        dtype=np.uint64,
    )
    eo = np.array([o for _, o, _ in errs], dtype=np.int64)
    er = np.array([r for _, _, r in errs], dtype=np.float64)

    # Errors adjacent to each detector bit, in CSR form.
    lists = [[] for _ in range(nd)]
    for i, (dets, _, _) in enumerate(errs):
        for d in dets:
            lists[int(bit[d])].append(i)
    deg = np.array([len(x) for x in lists], dtype=np.int64)
    start = np.concatenate([[0], np.cumsum(deg)[:-1]]).astype(np.int64)
    flat = np.array([i for x in lists for i in x], dtype=np.int64)

    # Table of all fault sets of size 0, 1 and 2.
    ia, ib = np.triu_indices(n, 1)
    allk = np.concatenate([np.zeros(1, dtype=np.uint64), ek, ek[ia] ^ ek[ib]])
    allo = np.concatenate([np.zeros(1, dtype=np.int64), eo, eo[ia] ^ eo[ib]])
    allr = np.concatenate([np.ones(1), er, er[ia] * er[ib]])
    tk, inv = np.unique(allk, return_inverse=True)
    inv = inv.reshape(-1)
    t0 = np.bincount(inv, weights=allr * (allo == 0), minlength=len(tk))
    t1 = np.bincount(inv, weights=allr * (allo == 1), minlength=len(tk))
    del ia, ib, allk, allo, allr, inv

    # Hash filter, so that most failing lookups skip the binary search.
    mult = np.uint64(0x9E3779B97F4A7C15)
    shift = np.uint64(64 - 24)
    present = np.zeros(1 << 24, dtype=bool)
    present[((tk * mult) >> shift).astype(np.int64)] = True

    one = np.uint64(1)

    def expand(k, a0, a1):
        low = k & (~k + one)
        b = np.frexp(low.astype(np.float64))[1].astype(np.int64) - 1
        m = deg[b]
        total = int(m.sum())
        rep = np.repeat(np.arange(len(k)), m)
        offs = np.arange(total) - np.repeat(np.cumsum(m) - m, m)
        e = flat[start[b][rep] + offs]
        nk = k[rep] ^ ek[e]
        r = er[e]
        x0 = a0[rep] * r
        x1 = a1[rep] * r
        f = eo[e] == 1
        return nk, np.where(f, x1, x0), np.where(f, x0, x1)

    def strip_zero(k, a0, a1, base):
        z = k == 0
        if z.any():
            base[0] += a0[z].sum()
            base[1] += a1[z].sum()
            nz = ~z
            k, a0, a1 = k[nz], a0[nz], a1[nz]
        return k, a0, a1

    def evaluate(k, a0, a1, base):
        w0, w1 = base
        hit = np.flatnonzero(present[((k * mult) >> shift).astype(np.int64)])
        if len(hit):
            q = k[hit]
            pos = np.minimum(np.searchsorted(tk, q), len(tk) - 1)
            ok = tk[pos] == q
            hit, pos = hit[ok], pos[ok]
            u0, u1, v0, v1 = a0[hit], a1[hit], t0[pos], t1[pos]
            w0 = w0 + float(u0 @ v0 + u1 @ v1)
            w1 = w1 + float(u0 @ v1 + u1 @ v0)
        return w0, w1

    def popcount(x):
        m1 = np.uint64(0x5555555555555555)
        m2 = np.uint64(0x3333333333333333)
        m4 = np.uint64(0x0F0F0F0F0F0F0F0F)
        x = x - ((x >> one) & m1)
        x = (x & m2) + ((x >> np.uint64(2)) & m2)
        x = (x + (x >> np.uint64(4))) & m4
        return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(
            np.float64
        )

    def prune(k, a0, a1, width):
        uk, iv = np.unique(k, return_inverse=True)
        iv = iv.reshape(-1)
        b0 = np.bincount(iv, weights=a0, minlength=len(uk))
        b1 = np.bincount(iv, weights=a1, minlength=len(uk))
        if len(uk) > width:
            score = np.log(b0 + b1 + 1e-300) - 2.3 * popcount(uk)
            keep = np.argpartition(-score, width)[:width]
            uk, b0, b1 = uk[keep], b0[keep], b1[keep]
        return uk, b0, b1

    def decode_one(s, allow_wide, allow_deep):
        k = np.array([s], dtype=np.uint64)
        a0 = np.ones(1)
        a1 = np.zeros(1)
        base = [0.0, 0.0]
        k, a0, a1 = strip_zero(*expand(k, a0, a1), base)
        if not allow_wide or len(k) == 0:
            w = evaluate(k, a0, a1, base)
            return w[1] > w[0]
        k, a0, a1 = strip_zero(*expand(k, a0, a1), base)
        best = evaluate(k, a0, a1, base)
        if allow_deep and best[0] + best[1] < 1e-10:
            for _ in range(6):
                if len(k) == 0:
                    break
                k, a0, a1 = prune(k, a0, a1, 2000)
                k, a0, a1 = strip_zero(*expand(k, a0, a1), base)
                w = evaluate(k, a0, a1, base)
                if w[0] + w[1] > best[0] + best[1]:
                    best = w
                if best[0] + best[1] > 0:
                    break
        return best[1] > best[0]

    weights = (np.uint64(1) << bit.astype(np.uint64)).astype(np.uint64)

    def decoder(dets):
        begin = time.time()
        dets = np.asarray(dets, dtype=bool)
        keys = np.zeros(dets.shape[0], dtype=np.uint64)
        for d in range(nd):
            keys ^= dets[:, d].astype(np.uint64) * weights[d]
        uniq, inverse, counts = np.unique(
            keys, return_inverse=True, return_counts=True
        )
        inverse = inverse.reshape(-1)
        out = np.zeros(len(uniq), dtype=bool)
        # Most frequent syndromes first, in case the time guards trigger.
        for i in np.argsort(-counts, kind="stable"):
            s = uniq[i]
            if s == 0:
                continue
            el = time.time() - begin
            out[i] = decode_one(s, el < 190, el < 140)
        return out[inverse]

    return decoder
