import math
import mmap
import multiprocessing as mp
import time

import numpy as np
import pymatching
import stim

# Beam search over error sets. Each step takes the first unexplained detector of
# every state and branches on all mechanisms touching it. States with equal
# residual syndrome and logical class are merged by adding their probabilities,
# so the result approximates maximum-likelihood (coset) decoding.

N_PROC = 4
HI = np.uint64(((1 << 46) - 1) << 18)
SH = np.uint64(46)


def _circuit():
    return stim.Circuit(
        str(
            stim.Circuit.generated(
                "surface_code:rotated_memory_x",
                distance=7,
                rounds=7,
                after_clifford_depolarization=0.001,
                before_round_data_depolarization=0.015,
                before_measure_flip_probability=0.002,
            )
        ).replace("DEPOLARIZE1(0.015)", "PAULI_CHANNEL_1(0.000375, 0.015, 0.000375)")
    )


def _parse(dem):
    probs = {}
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        if p <= 0:
            continue
        dets, obs = set(), 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets ^= {t.val}
            elif t.is_logical_observable_id():
                obs ^= 1
        if not dets:
            continue
        key = (tuple(sorted(dets)), obs)
        q = probs.get(key, 0.0)
        probs[key] = p * (1 - q) + q * (1 - p)
    return [(k[0], k[1], p) for k, p in probs.items()]


class _Tables:
    def __init__(self, errors, nd, perm, seed):
        rng = np.random.default_rng(seed)

        def rnd(n):
            return rng.integers(1, 2**63 - 1, size=n, dtype=np.uint64) * np.uint64(
                2
            ) + rng.integers(0, 2, size=n, dtype=np.uint64)

        self.nd = nd
        self.perm = np.asarray(perm)
        rank = np.empty(nd, dtype=np.int64)
        rank[self.perm] = np.arange(nd)
        ne = len(errors)
        D = max(len(e[0]) for e in errors)
        self.edets = np.full((ne + 1, D), nd, dtype=np.int64)
        self.eobs = np.zeros(ne + 1, dtype=np.int64)
        lo = np.full(ne + 1, -1e9)
        self.zd = rnd(nd)
        self.zl = rnd(1)[0]
        self.zs = rnd(4096)
        self.ekey = rnd(ne + 1)
        self.erk = np.zeros(ne + 1, dtype=np.uint64)
        cost = np.full(nd + 1, np.inf)
        by_det = [[] for _ in range(nd)]
        for i, (dets, obs, p) in enumerate(errors):
            lo[i] = math.log(p / (1 - p))
            self.eobs[i] = obs
            k = self.zl if obs else np.uint64(0)
            for j, d in enumerate(dets):
                r = rank[d]
                self.edets[i, j] = r
                k = k ^ self.zd[r]
                cost[r] = min(cost[r], -lo[i] / len(dets))
                by_det[r].append(i)
            self.erk[i] = k
        cost[~np.isfinite(cost)] = 0.0
        self.cost = cost
        M = max(len(b) for b in by_det)
        self.berr = np.full((nd, M), ne, dtype=np.int64)
        for d, b in enumerate(by_det):
            self.berr[d, : len(b)] = b
        self.bdet = self.edets[self.berr]
        self.bcost = cost[self.bdet].astype(np.float32)
        self.bsum = self.bcost.sum(axis=2).astype(np.float64)
        self.blo = lo[self.berr]
        self.lo = lo


def _beam(T, synd, K, window, cwindow, max_steps=80):
    """Return log weights, shape (shots, 2), of the two logical classes."""
    n, nd = synd.shape
    W = nd + 1
    tot = np.zeros((n, 2))
    R = np.zeros((n, W), dtype=bool)
    R[:, :nd] = synd[:, T.perm]
    empty = ~R.any(axis=1)
    tot[empty, 0] = 1.0
    sid = np.flatnonzero(~empty)
    R = R[sid]
    zs = T.zs[:n]
    if len(sid):
        rk = np.bitwise_xor.reduce(
            np.where(R[:, :nd], T.zd[None, :], np.uint64(0)), axis=1
        ) ^ zs[sid]
    ek = np.zeros(len(sid), dtype=np.uint64)
    L = np.zeros(len(sid), dtype=np.int64)
    lp = np.zeros(len(sid))
    h = R @ T.cost

    for _ in range(max_steps):
        S = len(sid)
        if S == 0:
            break
        d = R.argmax(axis=1)
        idx = T.bdet[d]
        idx += (np.arange(S) * W)[:, None, None]
        r = R.take(idx).astype(np.float32)
        g = np.einsum("smd,smd->sm", T.bcost[d], r)
        hc = h[:, None] + T.bsum[d] - 2.0 * g
        f = lp[:, None] + T.blo[d] - hc
        best = np.full(n, -np.inf)
        np.maximum.at(best, sid, f.max(axis=1))
        with np.errstate(divide="ignore"):
            done = np.log(tot.sum(axis=1))
        thr = np.maximum(best - window, done - cwindow)
        si, mi = np.nonzero(f > thr[sid][:, None])
        if len(si) == 0:
            break
        e = T.berr[d[si], mi]
        crk = rk[si] ^ T.erk[e]
        cek = ek[si] ^ T.ekey[e]
        clp = lp[si] + T.lo[e]

        # Sort by residual key, with the error-set key in the low bits.
        key = (crk & HI) | (cek >> SH)
        o = np.argsort(key)
        key = key[o]
        p = np.exp(clp[o])
        # The same error set reached in different orders counts once.
        new = np.ones(len(o), dtype=bool)
        new[1:] = key[1:] != key[:-1]
        st = np.flatnonzero(new)
        p = np.maximum.reduceat(p, st)
        o = o[st]
        key = key[st] & HI
        # Different error sets with equal residual and class are summed.
        new = np.ones(len(o), dtype=bool)
        new[1:] = key[1:] != key[:-1]
        st = np.flatnonzero(new)
        gid = np.cumsum(new) - 1
        ps = np.add.reduceat(p, st)
        pm = np.maximum.reduceat(p, st)
        pos = np.flatnonzero(p == pm[gid])
        rep = np.empty(len(st), dtype=np.int64)
        rep[gid[pos][::-1]] = pos[::-1]
        o = o[rep]

        csi = si[o]
        ce = e[o]
        csid = sid[csi]
        crk = crk[o]
        cek = cek[o]
        cL = L[csi] ^ T.eobs[ce]
        ch = hc[csi, mi[o]]

        base = crk ^ zs[csid]
        fin = (base == 0) | (base == T.zl)
        if fin.any():
            np.add.at(tot, (csid[fin], cL[fin]), ps[fin])
            a = np.flatnonzero(~fin)
        else:
            a = np.arange(len(o))
        if len(a) == 0:
            break
        nlp = np.log(ps[a])
        s = csid[a]
        q = np.argsort(s * 1e5 - (nlp - ch[a]))
        ss = s[q]
        cnt = np.bincount(ss, minlength=n)
        start = np.cumsum(cnt) - cnt
        q = q[np.arange(len(q)) - start[ss] < K]
        a = a[q]
        lp = nlp[q]

        sid = csid[a]
        rk = crk[a]
        ek = cek[a]
        L = cL[a]
        h = ch[a]
        R = R[csi[a]]
        R[np.arange(len(a))[:, None], T.edets[ce[a]]] ^= True
        R[:, nd] = False

    with np.errstate(divide="ignore"):
        return np.log(tot)


def _parallel(T, dets, ids, K, window, cwindow, chunk, deadline):
    """Beam-decode dets[ids]. Rows not reached before the deadline are NaN."""
    m = len(ids)
    if m == 0:
        return np.zeros((0, 2))
    buf = mmap.mmap(-1, m * 16)
    out = np.frombuffer(buf, dtype=np.float64).reshape(m, 2)
    out[:] = np.nan
    ctx = mp.get_context("fork")
    counter = ctx.Value("q", 0)

    def work():
        while time.time() < deadline:
            with counter.get_lock():
                a = counter.value
                counter.value = a + chunk
            if a >= m:
                return
            b = min(m, a + chunk)
            out[a:b] = _beam(T, dets[ids[a:b]], K, window, cwindow)

    procs = [ctx.Process(target=work) for _ in range(N_PROC)]
    for pr in procs:
        pr.start()
    for pr in procs:
        pr.join()
    return np.array(out)


def solve():
    c = _circuit()
    nd = c.num_detectors
    errors = _parse(c.detector_error_model(approximate_disjoint_errors=True))
    co = c.get_detector_coordinates()
    fwd = sorted(range(nd), key=lambda i: (co[i][2], co[i][0], co[i][1]))
    bwd = sorted(range(nd), key=lambda i: (-co[i][2], -co[i][1], -co[i][0]))
    tf = _Tables(errors, nd, fwd, 1)
    tb = _Tables(errors, nd, bwd, 2)

    gdem = c.detector_error_model(
        decompose_errors=True, approximate_disjoint_errors=True
    )
    try:
        matcher = pymatching.Matching.from_detector_error_model(
            gdem, enable_correlations=True
        )
        matcher.decode_batch(np.zeros((1, nd), dtype=bool), enable_correlations=True)
        kwargs = {"enable_correlations": True}
    except Exception:
        matcher = pymatching.Matching.from_detector_error_model(gdem)
        kwargs = {}

    def decoder(dets):
        t0 = time.time()
        dets = np.asarray(dets, dtype=bool)
        n = len(dets)
        if n == 0:
            return np.zeros(0, dtype=bool)
        mpred = np.asarray(matcher.decode_batch(dets, **kwargs))
        mpred = mpred.reshape(n, -1)[:, 0].astype(bool)

        logs = np.full((n, 2), -np.inf)

        def update(ids, res):
            res = np.where(np.isnan(res), -np.inf, res)
            logs[ids] = np.maximum(logs[ids], res)

        def state():
            ok = np.isfinite(logs).any(axis=1)
            pred = np.where(ok, logs[:, 1] > logs[:, 0], mpred)
            margin = np.zeros(n)
            margin[ok] = np.abs(logs[ok, 0] - logs[ok, 1])
            return pred, margin

        # Stage 1: narrow beam on every shot.
        ids = np.arange(n)
        update(ids, _parallel(tf, dets, ids, 100, 13.0, 8.0, 32, t0 + 600))

        # Stage 2: ambiguous shots, wider beam sweeping the other way.
        pred, margin = state()
        score = np.where(pred != mpred, np.minimum(margin, 3.0), margin)
        ids = np.flatnonzero(score < 7.0)
        ids = ids[np.argsort(score[ids], kind="stable")]
        update(ids, _parallel(tb, dets, ids, 600, 16.0, 9.0, 6, t0 + 800))

        # Stage 3: shots that are still close, very wide beam.
        pred, margin = state()
        ids = np.flatnonzero(margin < 3.5)
        ids = ids[np.argsort(margin[ids], kind="stable")]
        update(ids, _parallel(tf, dets, ids, 3000, 20.0, 10.0, 2, t0 + 980))

        return state()[0].astype(bool)

    return decoder
