import math
import multiprocessing as mp
import os
import time

import numpy as np
import stim

# Near-maximum-likelihood decoder: beam / A*-style search over error sets, where the
# last two errors are found through a precomputed table of all error pairs.
# Probabilities of all explanations found are summed per logical class.

G = {}
MARGIN = 5.0
BLOOM_MASK = np.uint64((1 << 26) - 1)


def _circuit():
    return stim.Circuit.generated(
        "color_code:memory_xyz",
        distance=7,
        rounds=7,
        after_clifford_depolarization=0.0015,
        before_round_data_depolarization=0.0015,
        before_measure_flip_probability=0.0015,
        after_reset_flip_probability=0.0015,
    )


def _build():
    dem = _circuit().detector_error_model(decompose_errors=False).flattened()
    nd = dem.num_detectors
    merged = {}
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
        if not dets or p <= 0:
            continue
        k = (tuple(sorted(dets)), obs)
        q = merged.get(k, 0.0)
        merged[k] = q * (1 - p) + p * (1 - q)

    errs = list(merged.items())
    ne = len(errs)
    degree = np.zeros(nd, dtype=np.int64)
    for (dets, _), _p in errs:
        for d in dets:
            degree[d] += 1
    # Relabel detectors so the lowest set bit is the one with fewest errors.
    order = np.argsort(degree, kind="stable")
    newid = np.empty(nd, dtype=np.int64)
    newid[order] = np.arange(nd)

    nw = (nd + 63) // 64
    nb = 64 * nw
    rng = np.random.default_rng(987654321)
    zob = rng.integers(1, 2**63 - 1, size=nb, dtype=np.uint64) * np.uint64(2)
    zob ^= rng.integers(0, 2, size=nb, dtype=np.uint64)

    H = np.zeros((nb + 1, ne), dtype=np.uint8)
    eobs = np.zeros(ne, dtype=np.uint8)
    prob = np.zeros(ne)
    for i, ((dets, o), p) in enumerate(errs):
        for d in dets:
            H[newid[d], i] = 1
        eobs[i] = o
        prob[i] = p
    odds = prob / (1 - prob)
    ecost = -np.log(odds)
    size = H.sum(axis=0).astype(np.float64)

    ew = np.packbits(H[:nb].T, axis=1, bitorder="little")
    ew = np.ascontiguousarray(ew).view(np.uint64).reshape(ne, nw).copy()
    ekey = np.zeros(ne, dtype=np.uint64)
    for d in range(nb):
        ekey[H[d] == 1] ^= zob[d]

    deg = H.sum(axis=1, dtype=np.int64)
    maxdeg = int(deg.max())
    nbr = np.full((nb + 1, maxdeg), ne, dtype=np.int64)
    static = np.zeros(nb)
    for d in range(nb):
        ix = np.flatnonzero(H[d])
        if len(ix):
            nbr[d, : len(ix)] = ix
            static[d] = (ecost[ix] / size[ix]).min()

    vals = np.arange(65536)
    stab = np.zeros((4 * nw, 65536), dtype=np.float32)
    for c in range(4 * nw):
        for b in range(16):
            stab[c] += (((vals >> b) & 1) * static[16 * c + b]).astype(np.float32)

    singles = {}
    for i in range(ne):
        e = singles.setdefault(int(ekey[i]), [0.0, 0.0])
        e[int(eobs[i])] += float(odds[i])

    ia, ib = np.triu_indices(ne, 1)
    pk = ekey[ia] ^ ekey[ib]
    pp = odds[ia] * odds[ib]
    po = eobs[ia] ^ eobs[ib]
    del ia, ib
    s = np.argsort(pk)
    pk, pp, po = pk[s], pp[s], po[s]
    del s
    starts = np.flatnonzero(np.concatenate(([True], pk[1:] != pk[:-1])))
    tkey = pk[starts]
    t0 = np.add.reduceat(np.where(po == 0, pp, 0.0), starts)
    t1 = np.add.reduceat(np.where(po == 1, pp, 0.0), starts)
    bloom = np.zeros(1 << 26, dtype=np.bool_)
    bloom[(tkey & BLOOM_MASK).astype(np.int64)] = True

    G.update(
        nd=nd, nw=nw, nb=nb, ne=ne, newid=newid, zob=zob, H=H, eobs=eobs,
        ecost=ecost, inv=(1.0 / ecost).astype(np.float32), ew=ew, ekey=ekey,
        deg=deg, nbr=nbr, stab=stab, singles=singles, tkey=tkey, t0=t0, t1=t1,
        bloom=bloom,
    )


def _static_h(w):
    v = w.view(np.uint16).reshape(len(w), -1)
    stab = G["stab"]
    h = stab[0].take(v[:, 0])
    for c in range(1, v.shape[1]):
        h += stab[c].take(v[:, c])
    return h


def _det_h(w):
    """Admissible bound: each lit detector pays min cost(e) / |e & residual|."""
    n = len(w)
    out = np.zeros(n)
    H, nbr, inv = G["H"], G["nbr"], G["inv"]
    ne, nb = G["ne"], G["nb"]
    for a in range(0, n, 256):
        x = np.ascontiguousarray(w[a:a + 256])
        m = len(x)
        bits = np.unpackbits(x.view(np.uint8).reshape(m, -1), axis=1,
                             bitorder="little")
        cnt = bits.sum(axis=1, dtype=np.int64)
        ml = int(cnt.max())
        if ml == 0:
            continue
        row, col = np.nonzero(bits)
        begin = np.cumsum(cnt) - cnt
        idx = np.full((m, ml), nb, dtype=np.int64)
        idx[row, np.arange(len(row)) - begin[row]] = col
        acc = H[idx[:, 0]]
        for i in range(1, ml):
            acc += H[idx[:, i]]
        r = np.zeros((m, ne + 1), dtype=np.float32)
        np.multiply(acc, inv, out=r[:, :ne])
        flat = r.ravel()
        off = (np.arange(m) * (ne + 1))[:, None]
        h = np.zeros(m)
        for i in range(ml):
            best = flat.take(nbr[idx[:, i]] + off).max(axis=1)
            ok = best > 0
            h[ok] += 1.0 / best[ok]
        out[a:a + 256] = h
    return out


def _lookup(k, o, c, P):
    """Add all two-error completions to P; return the best completion cost."""
    hit = np.flatnonzero(G["bloom"][(k & BLOOM_MASK).astype(np.int64)])
    if not len(hit):
        return math.inf
    tkey = G["tkey"]
    kk = k[hit]
    pos = np.searchsorted(tkey, kk)
    pos[pos == len(tkey)] = 0
    good = tkey[pos] == kk
    if not good.any():
        return math.inf
    hit, pos = hit[good], pos[good]
    f = np.exp(-c[hit])
    a, b = f * G["t0"][pos], f * G["t1"][pos]
    flip = o[hit] == 1
    P[0] += float(np.where(flip, b, a).sum())
    P[1] += float(np.where(flip, a, b).sum())
    return -math.log(max(float(a.max()), float(b.max())))


def _search(w0, K, ub=math.inf):
    ew, ekey, eobs, ecost = G["ew"], G["ekey"], G["eobs"], G["ecost"]
    nbr, deg, nw = G["nbr"], G["deg"], G["nw"]
    w = np.array(w0, dtype=np.uint64).reshape(1, nw)
    bits = np.unpackbits(w.view(np.uint8), bitorder="little")
    k0 = np.uint64(0)
    for d in np.flatnonzero(bits):
        k0 = k0 ^ G["zob"][d]
    k = np.array([k0], dtype=np.uint64)
    o = np.zeros(1, dtype=np.uint8)
    c = np.zeros(1)
    P = [0.0, 0.0]
    best = ub
    trunc = False
    s = G["singles"].get(int(k0))
    if s is not None:
        P[0] += s[0]
        P[1] += s[1]
        best = min(best, -math.log(max(s)))
    best = min(best, _lookup(k, o, c, P))

    for _ in range(18):
        # Branch on the lowest lit detector of every state.
        n = len(w)
        d = np.zeros(n, dtype=np.int64)
        todo = np.ones(n, dtype=bool)
        for j in range(nw):
            x = w[:, j]
            sel = todo & (x != 0)
            if sel.any():
                y = x[sel]
                low = y & (~y + np.uint64(1))
                d[sel] = np.frexp(low.astype(np.float64))[1] - 1 + 64 * j
                todo &= ~sel
        dg = deg[d]
        total = int(dg.sum())
        if total == 0:
            break
        par = np.repeat(np.arange(n), dg)
        slot = np.arange(total) - np.repeat(np.cumsum(dg) - dg, dg)
        e = nbr[d[par], slot]
        cc = c[par] + ecost[e]
        cw = w[par] ^ ew[e]
        hs = _static_h(cw)
        ck = k[par] ^ ekey[e]
        co = o[par] ^ eobs[e]
        keep = np.flatnonzero((cc + hs <= best + MARGIN) & (ck != 0))
        if not len(keep):
            break
        cc, cw, hs, ck, co = cc[keep], cw[keep], hs[keep], ck[keep], co[keep]

        # Merge states with equal residual and logical value.
        mk = ck ^ (co.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15))
        srt = np.argsort(mk)
        ms = mk[srt]
        st = np.flatnonzero(np.concatenate(([True], ms[1:] != ms[:-1])))
        if len(st) < len(ms):
            pr = np.add.reduceat(np.exp(-cc[srt]), st)
            f = srt[st]
            cc = -np.log(pr)
            cw, hs, ck, co = cw[f], hs[f], ck[f], co[f]

        best = min(best, _lookup(ck, co, cc, P))

        keep = np.flatnonzero(cc + hs <= best + MARGIN)
        if not len(keep):
            break
        if len(keep) > 4 * K:
            trunc = True
            sc = cc[keep] + 1.3 * hs[keep]
            keep = keep[np.argpartition(sc, 4 * K)[: 4 * K]]
        cw, ck, co, cc = cw[keep], ck[keep], co[keep], cc[keep]
        h = _det_h(cw)
        keep = np.flatnonzero(cc + h <= best + MARGIN)
        if not len(keep):
            break
        if len(keep) > K:
            trunc = True
            sc = cc[keep] + 1.15 * h[keep]
            keep = keep[np.argpartition(sc, K)[:K]]
        w, k, o, c = cw[keep], ck[keep], co[keep], cc[keep]
    return P[0], P[1], best, trunc


def _job(args):
    i, w, K, ub, soft, hard = args
    now = time.time()
    if now > hard:
        return i, None
    if now > soft:
        K = min(K, 8)
    return i, _search(w, K, ub)


def _llr(r):
    a, b = r[0], r[1]
    if a <= 0 and b <= 0:
        return 0.0
    if a <= 0 or b <= 0:
        return 10.0
    return min(10.0, abs(math.log(a / b)))


def solve():
    t_start = time.time()
    _build()

    def decoder(dets):
        dets = np.asarray(dets, dtype=np.bool_)
        shots = dets.shape[0]
        if shots == 0:
            return np.zeros(0, dtype=np.bool_)
        now = time.time()
        final = min(now + 5 + 0.021 * shots, t_start + 900)
        final = max(final, now + 5)
        span = final - now
        soft = now + 0.5 * span

        full = np.zeros((shots, G["nb"]), dtype=np.uint8)
        full[:, G["newid"]] = dets
        packed = np.packbits(full, axis=1, bitorder="little")
        words = np.ascontiguousarray(packed).view(np.uint64).reshape(shots, -1)
        uniq, inverse = np.unique(words, axis=0, return_inverse=True)
        inverse = np.asarray(inverse).reshape(-1)
        n = len(uniq)
        res = [None] * n
        live = np.flatnonzero((uniq != 0).any(axis=1)).tolist()

        ctx = mp.get_context("fork")
        nproc = max(1, min(4, os.cpu_count() or 1))
        with ctx.Pool(nproc) as pool:
            jobs = ((i, uniq[i], 60, math.inf, soft, final) for i in live)
            for i, r in pool.imap_unordered(_job, jobs, chunksize=32):
                res[i] = r

            # Wider beams for unresolved shots, least certain first.
            for K, limit in ((1000, 11.0), (5000, 4.0)):
                if time.time() > final:
                    break
                cand = []
                for i in live:
                    r = res[i]
                    if r is None:
                        cand.append((-100.0, i))
                    elif r[3]:
                        q = _llr(r)
                        if q < limit:
                            b = r[2] if math.isfinite(r[2]) else 100.0
                            cand.append((q - 0.1 * b, i))
                cand.sort()
                jobs = [
                    (i, uniq[i], K,
                     res[i][2] if res[i] is not None else math.inf,
                     math.inf, final)
                    for _, i in cand
                ]
                for i, r in pool.imap_unordered(_job, jobs, chunksize=1):
                    if r is None:
                        continue
                    old = res[i]
                    if old is None or r[0] + r[1] >= 0.999 * (old[0] + old[1]):
                        res[i] = r

        pred = np.zeros(n, dtype=np.bool_)
        for i in live:
            r = res[i]
            if r is not None:
                pred[i] = r[1] > r[0]
        return pred[inverse]

    return decoder
