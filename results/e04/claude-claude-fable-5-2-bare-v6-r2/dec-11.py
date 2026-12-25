import os
import time
import queue
import multiprocessing as mp

import numpy as np
import stim

_G = {}
_LMAX = 9
_ALPHA = 2.0
_PC8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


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
    c = _circuit()
    dem = c.detector_error_model()
    D = int(dem.num_detectors)
    sig = {}
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = float(inst.args_copy()[0])
        if p <= 0:
            continue
        if p > 0.49:
            p = 0.49
        dets = set()
        obs = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                v = int(t.val)
                if v in dets:
                    dets.remove(v)
                else:
                    dets.add(v)
            elif t.is_logical_observable_id():
                if int(t.val) == 0:
                    obs ^= 1
        if not dets:
            continue
        key = tuple(sorted(dets))
        ent = sig.get(key)
        if ent is None:
            ent = [0.0, 0.0]
            sig[key] = ent
        ent[obs] = ent[obs] * (1 - p) + p * (1 - ent[obs])

    klist = list(sig.keys())
    U = len(klist)
    deg = np.zeros(max(D, 1), dtype=np.int64)
    for key in klist:
        for d in key:
            deg[d] += 1
    deg = deg[:D]
    order = np.argsort(deg, kind="stable")  # order[new] = old
    newidx = np.zeros(D, dtype=np.int64)
    newidx[order] = np.arange(D)
    W = max(1, (D + 63) // 64)

    rng = np.random.default_rng(987654321)
    r = (rng.integers(0, 2 ** 32, size=max(D, 1), dtype=np.uint64) << np.uint64(32)) | rng.integers(
        0, 2 ** 32, size=max(D, 1), dtype=np.uint64
    )
    r = r[:D] if D > 0 else r
    r_py = [int(v) for v in r]

    B = np.zeros((U, W), dtype=np.uint64)
    h = np.zeros(U, dtype=np.uint64)
    q0 = np.zeros(U, dtype=np.float64)
    q1 = np.zeros(U, dtype=np.float64)
    adjl = [[] for _ in range(D)]
    sigdets = []
    for u, key in enumerate(klist):
        words = [0] * W
        hv = 0
        nds = []
        for d in key:
            nd = int(newidx[d])
            words[nd >> 6] |= 1 << (nd & 63)
            hv ^= r_py[nd]
            nds.append(nd)
            adjl[nd].append(u)
        for w in range(W):
            B[u, w] = words[w]
        h[u] = hv
        sigdets.append(nds)
        p0, p1 = sig[key]
        q0[u] = p0 / (1 - p0)
        q1[u] = p1 / (1 - p1)

    adj_cnt = np.array([len(a) for a in adjl], dtype=np.int64)
    adj_start = np.zeros(D, dtype=np.int64)
    if D > 0:
        adj_start[1:] = np.cumsum(adj_cnt)[:-1]
    if U > 0:
        adj = np.concatenate([np.array(a, dtype=np.int64) for a in adjl] + [np.zeros(0, dtype=np.int64)])
    else:
        adj = np.zeros(0, dtype=np.int64)

    order1 = np.argsort(h, kind="stable")
    h_sorted = h[order1]

    npairs = U * (U - 1) // 2
    if npairs > 150_000_000 or U < 2:
        keys = np.zeros(0, dtype=np.uint64)
    else:
        keys = np.empty(npairs, dtype=np.uint64)
        off = 0
        for u in range(U - 1):
            m = U - u - 1
            keys[off:off + m] = h[u + 1:] ^ h[u]
            off += m
        keys.sort()

    NB = 30 if keys.size > 4_000_000 else 27
    SH = np.uint64(64 - NB)
    bloom = np.zeros(1 << (NB - 3), dtype=np.uint8)
    CH = 4_000_000
    for st in range(0, keys.size, CH):
        idx = keys[st:st + CH] >> SH
        keep = np.ones(idx.size, dtype=bool)
        keep[1:] = idx[1:] != idx[:-1]
        idx = idx[keep]
        byte = (idx >> np.uint64(3)).astype(np.int64)
        bit = np.left_shift(np.ones(idx.size, dtype=np.uint8), (idx & np.uint64(7)).astype(np.uint8))
        first = np.ones(byte.size, dtype=bool)
        first[1:] = byte[1:] != byte[:-1]
        starts = np.flatnonzero(first)
        vals = np.bitwise_or.reduceat(bit, starts)
        ub = byte[starts]
        bloom[ub] = bloom[ub] | vals

    nzdet = int((adj_cnt > 0).sum())
    mean_branch = float(adj.size) / max(1, nzdet)
    K = int(min(10000, max(200, 1.2e6 / max(1.0, mean_branch))))

    _G.update(
        D=D, W=W, U=U, order=order, r=r, B=B, h=h, q0=q0, q1=q1,
        adj=adj, adj_start=adj_start, adj_cnt=adj_cnt, order1=order1,
        h_sorted=h_sorted, keys=keys, bloom=bloom, SH=SH, K=K, sigdets=sigdets,
    )


def _anchor1(yb):
    for w in range(yb.shape[0]):
        v = int(yb[w])
        if v:
            return 64 * w + ((v & -v).bit_length() - 1)
    return -1


def _anchors(xb):
    n, W = xb.shape
    a = np.full(n, -1, dtype=np.int64)
    for w in range(W - 1, -1, -1):
        v = xb[:, w]
        nzm = v != 0
        if nzm.any():
            vv = v[nzm]
            low = vv & (~vv + np.uint64(1))
            e = np.frexp(low.astype(np.float64))[1]
            a[nzm] = 64 * w + e.astype(np.int64) - 1
    return a


def _popcount(yb):
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(yb).sum(axis=1, dtype=np.int64)
    v = np.ascontiguousarray(yb).view(np.uint8).reshape(yb.shape[0], -1)
    return _PC8[v].sum(axis=1, dtype=np.int64)


def _t2_hits(x):
    keys = _G["keys"]
    if keys.size == 0 or x.size == 0:
        return np.zeros(0, dtype=np.int64)
    bloom = _G["bloom"]
    idx = x >> _G["SH"]
    by = bloom[(idx >> np.uint64(3)).astype(np.int64)]
    m = (by >> (idx & np.uint64(7)).astype(np.uint8)) & np.uint8(1)
    cand = np.flatnonzero(m)
    if cand.size == 0:
        return cand
    xc = x[cand]
    pos = np.searchsorted(keys, xc)
    pos = np.minimum(pos, keys.size - 1)
    ok = keys[pos] == xc
    return cand[ok]


def _pairs(yb, yh):
    a = _anchor1(yb)
    if a < 0:
        return 0.0, 0.0
    st = int(_G["adj_start"][a])
    cn = int(_G["adj_cnt"][a])
    if cn == 0:
        return 0.0, 0.0
    E = _G["adj"][st:st + cn]
    h = _G["h"]
    hs = _G["h_sorted"]
    z = h[E] ^ np.uint64(yh)
    pos = np.searchsorted(hs, z)
    pos = np.minimum(pos, hs.size - 1)
    ok = hs[pos] == z
    if not ok.any():
        return 0.0, 0.0
    k = E[ok]
    l = _G["order1"][pos[ok]]
    q0 = _G["q0"]
    q1 = _G["q1"]
    r0 = float((q0[k] * q0[l] + q1[k] * q1[l]).sum())
    r1 = float((q0[k] * q1[l] + q1[k] * q0[l]).sum())
    return r0, r1


def _expand(x, xb):
    a = _anchors(xb)
    cnt = _G["adj_cnt"][a]
    st = _G["adj_start"][a]
    tot = int(cnt.sum())
    n = x.shape[0]
    parent = np.repeat(np.arange(n, dtype=np.int64), cnt)
    offs = np.arange(tot, dtype=np.int64) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    e = _G["adj"][st[parent] + offs]
    y = x[parent] ^ _G["h"][e]
    return parent, e, y


def _search(sb, sh, t_end):
    h = _G["h"]
    hs = _G["h_sorted"]
    q0 = _G["q0"]
    q1 = _G["q1"]
    B = _G["B"]
    U = _G["U"]
    sh = np.uint64(sh)
    P0 = 0.0
    P1 = 0.0
    pos = int(np.searchsorted(hs, sh))
    if pos < U and hs[pos] == sh:
        u = int(_G["order1"][pos])
        P0 += float(q0[u])
        P1 += float(q1[u])
    r0, r1 = _pairs(sb, sh)
    P0 += r0
    P1 += r1
    if P0 + P1 > 0:
        return P0, P1

    a = _anchor1(sb)
    if a < 0:
        return 1.0, 0.0
    st = int(_G["adj_start"][a])
    cn = int(_G["adj_cnt"][a])
    if cn == 0:
        return None
    E = _G["adj"][st:st + cn]
    px = h[E] ^ sh
    pxb = B[E] ^ sb[None, :]
    pc0 = q0[E].copy()
    pc1 = q1[E].copy()
    nz = pxb.any(axis=1)
    if not nz.all():
        px = px[nz]
        pxb = pxb[nz]
        pc0 = pc0[nz]
        pc1 = pc1[nz]
    if px.size == 0:
        return None

    # level 3
    for i in _t2_hits(px):
        i = int(i)
        r0, r1 = _pairs(pxb[i], px[i])
        P0 += pc0[i] * r0 + pc1[i] * r1
        P1 += pc0[i] * r1 + pc1[i] * r0

    K = _G["K"]
    L = 4
    while True:
        parent, e, y = _expand(px, pxb)
        if y.size == 0:
            if P0 + P1 > 0:
                return P0, P1
            return None
        cc0 = pc0[parent] * q0[e] + pc1[parent] * q1[e]
        cc1 = pc0[parent] * q1[e] + pc1[parent] * q0[e]
        for i in _t2_hits(y):
            i = int(i)
            bits = pxb[parent[i]] ^ B[e[i]]
            r0, r1 = _pairs(bits, y[i])
            P0 += cc0[i] * r0 + cc1[i] * r1
            P1 += cc0[i] * r1 + cc1[i] * r0
        if P0 + P1 > 0:
            return P0, P1
        L += 1
        if L > _LMAX:
            return None
        if time.time() > t_end:
            return None
        yb = pxb[parent] ^ B[e]
        pc = _popcount(yb)
        score = _ALPHA * pc - np.log(cc0 + cc1)
        score[pc == 0] = np.inf
        if score.size > K:
            sel = np.argpartition(score, K)[:K]
        else:
            sel = np.arange(score.size)
        sel = sel[np.isfinite(score[sel])]
        if sel.size == 0:
            return None
        px = y[sel]
        pxb = yb[sel]
        pc0 = cc0[sel]
        pc1 = cc1[sel]
        del yb, parent, e, y, cc0, cc1, score, pc


def _fb_init():
    if "fb" in _G:
        return _G["fb"]
    fb = None
    try:
        import scipy.sparse as sp
        from ldpc import BpOsdDecoder

        D = _G["D"]
        q0 = _G["q0"]
        q1 = _G["q1"]
        sigdets = _G["sigdets"]
        rows = []
        cols = []
        ps = []
        n = 0
        for u in range(_G["U"]):
            for cls, qq in ((0, float(q0[u])), (1, float(q1[u]))):
                if qq > 0:
                    for d in sigdets[u]:
                        rows.append(d)
                        cols.append(n)
                    if cls:
                        rows.append(D)
                        cols.append(n)
                    ps.append(qq / (1 + qq))
                    n += 1
        H = sp.csr_matrix(
            (np.ones(len(rows), dtype=np.uint8), (np.array(rows), np.array(cols))),
            shape=(D + 1, n),
            dtype=np.uint8,
        )
        psa = np.array(ps, dtype=np.float64)
        w = np.log((1 - psa) / psa)
        decs = []
        for bm, sf, mi in (("minimum_sum", 0.625, 40), ("minimum_sum", 0.9, 100), ("product_sum", 1.0, 60)):
            try:
                decs.append(
                    BpOsdDecoder(
                        H,
                        error_channel=[float(v) for v in ps],
                        max_iter=mi,
                        bp_method=bm,
                        ms_scaling_factor=sf,
                        schedule="parallel",
                        osd_method="OSD_CS",
                        osd_order=10,
                    )
                )
            except Exception:
                pass
        if decs:
            fb = (sp.csr_matrix(H, dtype=np.int64), w, decs)
    except Exception:
        fb = None
    _G["fb"] = fb
    return fb


def _fallback(sb, t_hard):
    if time.time() > t_hard:
        return 0
    try:
        fb = _fb_init()
        if fb is None:
            return 0
        Hi, w, decs = fb
        D = _G["D"]
        bits = np.unpackbits(np.ascontiguousarray(sb.astype("<u8")).view(np.uint8), bitorder="little")[:D]
        best = None
        bestc = 0
        for cls in (0, 1):
            synd = np.zeros(D + 1, dtype=np.uint8)
            synd[:D] = bits
            synd[D] = cls
            for dec in decs:
                try:
                    e = np.asarray(dec.decode(synd)).astype(np.int64).ravel()
                    chk = np.asarray(Hi.dot(e)).ravel() % 2
                    if not np.array_equal(chk.astype(np.uint8), synd):
                        continue
                    wt = float(w[e != 0].sum())
                    if best is None or wt < best:
                        best = wt
                        bestc = cls
                except Exception:
                    continue
        return bestc
    except Exception:
        return 0


def _work(ids, uq, hv, t_end, t_hard):
    res = np.zeros(len(ids), dtype=np.uint8)
    pend = []
    for n_, i in enumerate(ids):
        out = None
        if time.time() < t_end:
            try:
                out = _search(uq[i], hv[i], t_end)
            except Exception:
                out = None
        if out is None:
            pend.append(n_)
        else:
            res[n_] = 1 if out[1] > out[0] else 0
    for n_ in pend:
        res[n_] = _fallback(uq[ids[n_]], t_hard)
    return res


def _run(ids, uq, hv, res, t_end, t_hard):
    nproc = min(4, os.cpu_count() or 1)
    if nproc <= 1 or len(ids) < 400:
        res[ids] = _work(ids, uq, hv, t_end, t_hard)
        return
    parts = [ids[j::nproc] for j in range(nproc)]
    results = {}
    try:
        ctx = mp.get_context("fork")
        q = ctx.Queue()

        def target(j):
            try:
                rr = _work(parts[j], uq, hv, t_end, t_hard)
                q.put((j, rr))
            except BaseException:
                try:
                    q.put((j, None))
                except BaseException:
                    pass

        procs = []
        for j in range(nproc):
            p = ctx.Process(target=target, args=(j,))
            p.daemon = True
            p.start()
            procs.append(p)
        got = 0
        dead_rounds = 0
        while got < nproc:
            try:
                j, rr = q.get(timeout=2.0)
                got += 1
                if rr is not None:
                    results[j] = rr
            except queue.Empty:
                if not any(p.is_alive() for p in procs):
                    dead_rounds += 1
                    if dead_rounds >= 2:
                        break
                if time.time() > t_hard + 120:
                    break
        for p in procs:
            try:
                p.join(timeout=2.0)
                if p.is_alive():
                    p.terminate()
            except Exception:
                pass
    except Exception:
        pass
    for j in range(nproc):
        if j in results and len(results[j]) == len(parts[j]):
            res[parts[j]] = results[j]
        else:
            try:
                res[parts[j]] = _work(parts[j], uq, hv, t_end, t_hard)
            except Exception:
                pass


def _decode(dets):
    tstart = time.time()
    dets = np.asarray(dets)
    if dets.ndim == 1:
        dets = dets.reshape(1, -1)
    dets = dets.astype(bool)
    n = dets.shape[0]
    if n == 0:
        return np.zeros(0, dtype=bool)
    D = _G["D"]
    W = _G["W"]
    tmp = np.zeros((n, 64 * W), dtype=bool)
    tmp[:, :D] = dets[:, _G["order"]]
    packed = np.packbits(tmp, axis=1, bitorder="little")
    words = np.ascontiguousarray(packed).view("<u8").astype(np.uint64)
    uq, first, inv = np.unique(words, axis=0, return_index=True, return_inverse=True)
    inv = np.asarray(inv).ravel()
    uq = np.ascontiguousarray(uq)
    nu = uq.shape[0]
    r = _G["r"]
    hv = np.zeros(nu, dtype=np.uint64)
    wt = np.zeros(nu, dtype=np.int64)
    for s in range(0, nu, 4096):
        blk = tmp[first[s:s + 4096]][:, :D]
        hv[s:s + 4096] = np.bitwise_xor.reduce(np.where(blk, r[None, :], np.uint64(0)), axis=1)
        wt[s:s + 4096] = blk.sum(axis=1)
    del tmp, packed
    ids = np.argsort(wt, kind="stable")
    ids = ids[wt[ids] > 0]
    res = np.zeros(nu, dtype=np.uint8)
    t_end = tstart + _G["search_left"]
    t_hard = t_end + _G["hard_extra"]
    if ids.size > 0:
        _run(ids, uq, hv, res, t_end, t_hard)
    _G["search_left"] = max(5.0, _G["search_left"] - (time.time() - tstart))
    return res[inv].astype(bool)


def solve():
    t0 = time.time()
    _build()
    st = time.time() - t0
    _G["search_left"] = max(60.0, 800.0 - st)
    _G["hard_extra"] = 90.0
    return _decode
