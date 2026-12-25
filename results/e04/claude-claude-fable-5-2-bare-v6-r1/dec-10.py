import math
import time
import multiprocessing as mp

import numpy as np
import stim
import pymatching

_MAX_ITER = 30
_BATCH = 400
_NPROC = 4
_TIME_BUDGET = 850.0  # per-worker soft budget (seconds) before reducing BP iterations


def _build_circuit():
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


def _build_model():
    c = _build_circuit()
    try:
        dem = c.detector_error_model(decompose_errors=True)
    except Exception:
        dem = c.detector_error_model()
    num_dets = c.num_detectors

    # ---- identify X-type detectors (those present in the first round) ----
    coords = c.get_detector_coordinates()
    isX = np.ones(num_dets, dtype=bool)
    try:
        tmin = min(coords[i][2] for i in range(num_dets))
        xy = set()
        for i in range(num_dets):
            if coords[i][2] == tmin:
                xy.add((coords[i][0], coords[i][1]))
        for i in range(num_dets):
            isX[i] = (coords[i][0], coords[i][1]) in xy
    except Exception:
        isX[:] = True

    # ---- parse error mechanisms ----
    mech = {}
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = float(inst.args_copy()[0])
        if p <= 0:
            continue
        comps = []
        cur_d = []
        cur_l = False
        for tg in inst.targets_copy():
            if tg.is_separator():
                comps.append((cur_d, cur_l))
                cur_d = []
                cur_l = False
            elif tg.is_relative_detector_id():
                cur_d.append(int(tg.val))
            elif tg.is_logical_observable_id():
                if int(tg.val) == 0:
                    cur_l = not cur_l
        comps.append((cur_d, cur_l))
        full = set()
        L = False
        for cd, cl in comps:
            for d in cd:
                if d in full:
                    full.remove(d)
                else:
                    full.add(d)
            L ^= cl
        if not full:
            continue
        key = (tuple(sorted(full)), L)
        if key in mech:
            q = mech[key][0]
            mech[key][0] = q * (1 - p) + p * (1 - q)
        else:
            mech[key] = [p, comps]

    items = list(mech.items())
    n = len(items)

    # ---- BP structures ----
    rows = []
    cols = []
    probs = np.zeros(n, dtype=np.float64)
    Lflags = np.zeros(n, dtype=bool)
    for h, (key, val) in enumerate(items):
        dets, L = key
        probs[h] = val[0]
        Lflags[h] = L
        for d in dets:
            rows.append(d)
            cols.append(h)
    rows = np.array(rows, dtype=np.int64)
    cols = np.array(cols, dtype=np.int64)
    order = np.lexsort((cols, rows))
    rows = rows[order]
    cols = cols[order]
    urows, erow = np.unique(rows, return_inverse=True)
    erow = erow.astype(np.int64).ravel()
    cstarts = np.searchsorted(erow, np.arange(len(urows))).astype(np.int64)
    permV = np.argsort(cols, kind="stable").astype(np.int64)
    vstarts = np.searchsorted(cols[permV], np.arange(n)).astype(np.int64)
    probs = np.clip(probs, 1e-9, 0.499)
    llr = np.log((1 - probs) / probs).astype(np.float32)
    llr_e = llr[cols].copy()

    # ---- X-graph edges ----
    acc = {}
    for h, (key, val) in enumerate(items):
        dets, L = key
        p, comps = val
        S = [d for d in dets if isX[d]]
        if len(S) == 0:
            continue
        if len(S) <= 2:
            pieces = [(tuple(S), L)]
        else:
            pieces = []
            for cd, cl in comps:
                Sc = sorted(set(d for d in cd if isX[d]))
                first = True
                for i in range(0, len(Sc), 2):
                    pieces.append((tuple(Sc[i:i + 2]), cl if first else False))
                    first = False
        for S2, L2 in pieces:
            if len(S2) == 0:
                continue
            e = acc.setdefault(S2, {})
            r = e.setdefault(bool(L2), [0.0, []])
            r[0] += p
            r[1].append(h)

    xs = sorted(set(d for k in acc for d in k))
    loc = {d: i for i, d in enumerate(xs)}
    internal = []
    boundary = []
    for k, e in acc.items():
        bestL = max(e.keys(), key=lambda l: e[l][0])
        hs = sorted(set(e[bestL][1]))
        if len(k) == 2:
            internal.append((loc[k[0]], loc[k[1]], bestL, hs))
        else:
            boundary.append((loc[k[0]], -1, bestL, hs))
    alledges = internal + boundary
    pair_h = []
    estarts = []
    for (u, v, f, hs) in alledges:
        estarts.append(len(pair_h))
        pair_h.extend(hs)
    int_edges = [(u, v, ({0} if f else set())) for (u, v, f, hs) in internal]
    bnd_edges = [(u, ({0} if f else set())) for (u, v, f, hs) in boundary]

    M = dict(
        num_dets=num_dets,
        n=n,
        E=len(rows),
        urows=urows.astype(np.int64),
        erow=erow,
        ecol=cols,
        cstarts=cstarts,
        permV=permV,
        vstarts=vstarts,
        llr=llr,
        llr_e=llr_e,
        Lidx=np.nonzero(Lflags)[0].astype(np.int64),
        xcols=np.array(xs, dtype=np.int64),
        pair_h=np.array(pair_h, dtype=np.int64),
        estarts=np.array(estarts, dtype=np.int64),
        int_edges=int_edges,
        bnd_edges=bnd_edges,
        nI=len(int_edges),
    )
    return M


def _bp(M, syn, max_iter):
    B = syn.shape[0]
    E = M["E"]
    erow = M["erow"]
    ecol = M["ecol"]
    cstarts = M["cstarts"]
    permV = M["permV"]
    vstarts = M["vstarts"]
    llr = M["llr"]
    Lidx = M["Lidx"]
    half = np.float32(0.5)
    two = np.float32(2.0)
    tiny = np.float32(1e-6)
    CL = np.float32(0.9999998)

    syn8 = np.ascontiguousarray(syn[:, M["urows"]]).astype(np.uint8)
    sgn = (1.0 - 2.0 * syn8).astype(np.float32)
    v2c = np.broadcast_to(M["llr_e"], (B, E))
    active = np.arange(B)
    obs = np.zeros(B, dtype=bool)
    tot = None
    for it in range(max_iter):
        t = np.tanh(v2c * half)
        a = np.abs(t)
        np.maximum(a, tiny, out=a)
        np.copysign(a, t, out=t)
        P = np.multiply.reduceat(t, cstarts, axis=1)
        P *= sgn
        c2v = np.take(P, erow, axis=1)
        c2v /= t
        np.clip(c2v, -CL, CL, out=c2v)
        np.arctanh(c2v, out=c2v)
        c2v *= two
        tot = np.add.reduceat(np.take(c2v, permV, axis=1), vstarts, axis=1)
        tot += llr
        hard = tot < 0
        par = np.bitwise_xor.reduceat(
            np.take(hard.view(np.uint8), ecol, axis=1), cstarts, axis=1
        )
        conv = (par == syn8).all(axis=1)
        if conv.any():
            ci = np.nonzero(conv)[0]
            if Lidx.size:
                obs[active[ci]] = (
                    np.take(hard[ci], Lidx, axis=1).sum(axis=1) & 1
                ).astype(bool)
            keep = ~conv
            active = active[keep]
            if active.size == 0:
                tot = None
                break
            c2v = c2v[keep]
            tot = tot[keep]
            sgn = sgn[keep]
            syn8 = syn8[keep]
        if it + 1 < max_iter:
            v2c = np.take(tot, ecol, axis=1)
            v2c -= c2v
    if active.size == 0 or tot is None:
        return obs, active, None
    tot = np.nan_to_num(tot, nan=30.0, posinf=30.0, neginf=-30.0)
    np.clip(tot, -30.0, 30.0, out=tot)
    post = 1.0 / (1.0 + np.exp(tot.astype(np.float64)))
    return obs, active, post


def _match_shots(M, post, synx):
    pe = np.add.reduceat(np.take(post, M["pair_h"], axis=1), M["estarts"], axis=1)
    pe = np.nan_to_num(pe, nan=1e-14)
    np.clip(pe, 1e-14, 1.0, out=pe)
    W = -np.log(pe)
    np.maximum(W, 0.0, out=W)
    int_edges = M["int_edges"]
    bnd_edges = M["bnd_edges"]
    nI = M["nI"]
    out = np.zeros(post.shape[0], dtype=bool)
    for k in range(post.shape[0]):
        sx = synx[k]
        if not sx.any():
            continue
        try:
            wl = W[k].tolist()
            m = pymatching.Matching()
            for (u, v, f), wi in zip(int_edges, wl[:nI]):
                m.add_edge(u, v, fault_ids=f, weight=wi)
            for (u, f), wi in zip(bnd_edges, wl[nI:]):
                m.add_boundary_edge(u, fault_ids=f, weight=wi)
            r = m.decode(sx)
            out[k] = bool(r[0])
        except Exception:
            out[k] = False
    return out


def _decode_chunk(M, dets):
    n = dets.shape[0]
    out = np.zeros(n, dtype=bool)
    max_iter = _MAX_ITER
    t0 = time.time()
    pos = 0
    while pos < n:
        end = min(n, pos + _BATCH)
        syn = dets[pos:end]
        obs, active, post = _bp(M, syn, max_iter)
        if post is not None and active.size > 0:
            synx = np.ascontiguousarray(syn[active][:, M["xcols"]]).astype(np.uint8)
            obs[active] = _match_shots(M, post, synx)
        out[pos:end] = obs
        pos = end
        el = time.time() - t0
        if pos < n and el > 5.0:
            proj = el * n / pos
            if proj > _TIME_BUDGET and max_iter > 8:
                max_iter = max(8, int(max_iter * _TIME_BUDGET / proj * 0.9))
    return out


def _worker(M, dets, conn):
    try:
        res = _decode_chunk(M, dets)
        conn.send(res)
    except Exception:
        try:
            conn.send(None)
        except Exception:
            pass
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _decode(M, dets):
    dets = np.asarray(dets)
    if dets.dtype != np.bool_:
        dets = dets.astype(bool)
    if dets.ndim == 1:
        dets = dets.reshape(1, -1)
    n = dets.shape[0]
    if n == 0:
        return np.zeros(0, dtype=bool)
    if n < 2000:
        return _decode_chunk(M, dets)
    out = np.zeros(n, dtype=bool)
    try:
        ctx = mp.get_context("fork")
        bounds = np.linspace(0, n, _NPROC + 1).astype(int)
        procs = []
        for i in range(_NPROC):
            a, b = int(bounds[i]), int(bounds[i + 1])
            r, w = ctx.Pipe(duplex=False)
            p = ctx.Process(target=_worker, args=(M, dets[a:b], w))
            p.daemon = True
            p.start()
            w.close()
            procs.append((p, r, a, b))
    except Exception:
        return _decode_chunk(M, dets)
    for p, r, a, b in procs:
        res = None
        try:
            res = r.recv()
        except Exception:
            res = None
        try:
            p.join()
        except Exception:
            pass
        if res is None or len(res) != (b - a):
            res = _decode_chunk(M, dets[a:b])
        out[a:b] = res
    return out


def solve():
    M = _build_model()

    def decoder(dets):
        return _decode(M, dets)

    return decoder
