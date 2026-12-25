import os
import time
import queue as _queue
import multiprocessing as mp

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog
import stim

LOG3 = float(np.log(3.0))
ALPHA = 1.5  # inflation of the admissible heuristic, used for beam ranking only


class _Tables:
    """Precomputed data for a beam search that sums probability over error sets."""

    def __init__(self, dem):
        D = dem.num_detectors
        merged = {}
        for inst in dem.flattened():
            if inst.type != "error":
                continue
            p = inst.args_copy()[0]
            dets, ob = set(), 0
            for t in inst.targets_copy():
                if t.is_relative_detector_id():
                    dets ^= {t.val}
                elif t.is_logical_observable_id() and t.val == 0:
                    ob ^= 1
            if not dets or p <= 0:
                continue
            key = (tuple(sorted(dets)), ob)
            q = merged.get(key, 0.0)
            merged[key] = p * (1 - q) + q * (1 - p)
        keys = list(merged)
        E = len(keys)
        self.D = D
        p = np.array([merged[k] for k in keys])
        self.w = np.log((1 - p) / p)
        self.obs = np.array([k[1] for k in keys], dtype=np.int64)
        H = np.zeros((D, E), dtype=np.uint8)
        for j, k in enumerate(keys):
            H[list(k[0]), j] = 1
        self.H = H

        # Admissible linear heuristic: maximise sum(c) with sum_{d in e} c_d <= w_e
        size = H.sum(0)
        ratio = self.w / size
        low = np.zeros(D)
        for d in range(D):
            es = np.nonzero(H[d])[0]
            if len(es):
                low[d] = 0.5 * ratio[es].min()
        c = 2 * low
        try:
            res = linprog(
                -np.ones(D),
                A_ub=sp.csr_matrix(H.T.astype(float)),
                b_ub=self.w,
                bounds=[(l, 50.0) for l in low],
                method="highs",
            )
            if res.x is not None and res.status == 0:
                c = np.asarray(res.x)
        except Exception:
            pass
        self.c = c

        rng = np.random.default_rng(987654321)
        top = np.iinfo(np.uint64).max
        self.dhash = rng.integers(1, top, size=D, dtype=np.uint64)
        self.ohash = rng.integers(1, top, size=2, dtype=np.uint64)
        self.ohash[0] = 0
        self.shash = rng.integers(1, top, size=4096, dtype=np.uint64)
        self.ehash = np.bitwise_xor.reduce(
            np.where(H.T > 0, self.dhash[None, :], np.uint64(0)), axis=1
        )

        self.groups = []
        for d in range(D):
            es = np.nonzero(H[d])[0]
            if len(es) == 0:
                self.groups.append(None)
                continue
            sub = H[:, es]
            rows = np.nonzero(sub.any(axis=1))[0]
            G = sp.csr_matrix(
                (sub[rows] * c[rows][:, None]).T.astype(np.float32)
            )
            brows = rows[rows < d]
            B = None
            if len(brows):
                B = sp.csr_matrix(sub[brows].T.astype(np.float32))
            self.groups.append((es, rows, G, self.w[es][:, None], brows, B))


def _decode_batch(T, S, K, delta, win, max_levels=30):
    """Returns log(P(obs=1)/P(obs=0)) per shot, nan when nothing was found."""
    n = S.shape[0]
    S0 = S.T.astype(np.float32)
    R = S.T.astype(np.uint8)
    shot = np.arange(n)
    C = np.zeros(n)
    h = T.c @ R
    obs = np.zeros(n, dtype=np.int64)
    rh = np.bitwise_xor.reduce(
        np.where(S, T.dhash[None, :], np.uint64(0)), axis=1
    )
    acc = np.zeros((n, 2))
    thr = np.full(n, np.inf)

    for _ in range(max_levels):
        if shot.size == 0:
            break
        piv = R.argmax(axis=0)
        order = np.argsort(piv, kind="stable")
        ps = piv[order]
        cuts = np.nonzero(np.diff(ps))[0] + 1
        best = np.full(n, np.inf)
        stash = []
        for idx in np.split(order, cuts):
            g = T.groups[piv[idx[0]]]
            if g is None:
                continue
            es, rows, G, w, brows, B = g
            sh = shot[idx]
            sub = 1.0 - 2.0 * R[np.ix_(rows, idx)].astype(np.float32)
            hc = h[idx] + (G @ sub)
            Cc = C[idx] + w
            if B is not None:
                # A cleared detector being flipped again means the same error
                # set is reachable through three different orderings.
                Cc = Cc + LOG3 * ((B @ S0[np.ix_(brows, sh)]) > 0.5)
            rk = Cc + ALPHA * hc
            rk[(Cc + hc) > thr[sh]] = np.inf
            np.minimum.at(best, sh, rk.min(axis=0))
            stash.append((idx, es, sh, hc, Cc, rk))

        parts = []
        for idx, es, sh, hc, Cc, rk in stash:
            m = (rk <= best[sh] + win) & np.isfinite(rk)
            ei, ci = np.nonzero(m)
            if ei.size:
                parts.append(
                    (idx[ci], es[ei], hc[ei, ci], Cc[ei, ci], rk[ei, ci])
                )
        del stash
        if not parts:
            break
        par = np.concatenate([x[0] for x in parts])
        err = np.concatenate([x[1] for x in parts])
        hn = np.concatenate([x[2] for x in parts])
        Cn = np.concatenate([x[3] for x in parts])
        rn = np.concatenate([x[4] for x in parts])
        del parts
        shn = shot[par]
        on = obs[par] ^ T.obs[err]
        rhn = rh[par] ^ T.ehash[err]

        # Completed explanations
        fin = rhn == 0
        if fin.any():
            acc += np.bincount(
                shn[fin] * 2 + on[fin], weights=np.exp(-Cn[fin]), minlength=2 * n
            ).reshape(n, 2)
            tot = acc.sum(axis=1)
            got = tot > 0
            thr[got] = -np.log(tot[got]) + delta
        keep = np.nonzero(~fin & (Cn + hn <= thr[shn]))[0]
        if keep.size == 0:
            break

        # Merge identical (shot, residual, observable) states, adding probability
        key = rhn[keep] ^ T.shash[shn[keep]] ^ T.ohash[on[keep]]
        o = np.argsort(key)
        key = key[o]
        keep = keep[o]
        first = np.ones(len(key), dtype=bool)
        first[1:] = key[1:] != key[:-1]
        starts = np.nonzero(first)[0]
        Cm = -np.log(np.add.reduceat(np.exp(-Cn[keep]), starts))
        rep = keep[starts]
        hm = hn[rep]
        sm = shn[rep]

        # Keep the best K states of every shot
        o = np.argsort(sm * 1.0e5 + (Cm + ALPHA * hm))
        ss = sm[o]
        pos = np.arange(len(o)) - np.searchsorted(ss, ss, side="left")
        o = o[pos < K]
        rep = rep[o]
        C = Cm[o]
        h = hm[o]
        shot = sm[o]
        obs = on[rep]
        rh = rhn[rep]
        R = R[:, par[rep]] ^ T.H[:, err[rep]]

    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.log(acc[:, 1]) - np.log(acc[:, 0])
    out[acc.sum(axis=1) == 0] = np.nan
    return out


def _run_parallel(T, S, batch, K, delta, win, deadline, nproc=4):
    n = S.shape[0]
    result = np.full(n, np.nan)
    if n == 0:
        return result
    tasks = [np.arange(i, min(i + batch, n)) for i in range(0, n, batch)]
    ctx = mp.get_context("fork")
    counter = ctx.Value("i", 0)
    out = ctx.Queue()

    def loop():
        while time.time() < deadline:
            with counter.get_lock():
                i = counter.value
                counter.value += 1
            if i >= len(tasks):
                break
            try:
                r = _decode_batch(T, S[tasks[i]], K, delta, win)
            except MemoryError:
                r = np.full(len(tasks[i]), np.nan)
            out.put((i, r))

    procs = [ctx.Process(target=loop) for _ in range(nproc)]
    for q in procs:
        q.start()
    done = 0
    while done < len(tasks):
        try:
            i, r = out.get(timeout=2.0)
        except _queue.Empty:
            if time.time() > deadline + 20:
                break
            if not any(q.is_alive() for q in procs):
                try:
                    while True:
                        i, r = out.get(timeout=1.0)
                        result[tasks[i]] = r
                        done += 1
                except _queue.Empty:
                    pass
                break
            continue
        result[tasks[i]] = r
        done += 1
    for q in procs:
        q.join(timeout=2.0)
        if q.is_alive():
            q.terminate()
    return result


def solve():
    c = stim.Circuit.generated(
        "color_code:memory_xyz",
        distance=7,
        rounds=7,
        after_clifford_depolarization=0.0015,
        before_round_data_depolarization=0.0015,
        before_measure_flip_probability=0.0015,
        after_reset_flip_probability=0.0015,
    )
    T = _Tables(c.detector_error_model())
    nproc = max(1, min(4, os.cpu_count() or 1))

    def decode(dets):
        t0 = time.time()
        dets = np.asarray(dets).astype(bool)
        shots = dets.shape[0]
        if shots == 0:
            return np.zeros(0, dtype=bool)
        packed = np.packbits(dets, axis=1)
        _, first, inv = np.unique(
            packed, axis=0, return_index=True, return_inverse=True
        )
        inv = np.asarray(inv).reshape(-1)
        U = dets[first]
        llr = np.full(len(U), -50.0)
        # Heaviest syndromes first, so the slow batches do not finish last
        weight = U.sum(axis=1)
        active = np.nonzero(weight > 0)[0]
        active = active[np.argsort(-weight[active], kind="stable")]

        llr[active] = _run_parallel(
            T, U[active], 48, 300, 9.0, 16.0, t0 + 800, nproc
        )

        # Repeat the ambiguous or unsolved syndromes with a much wider beam
        if time.time() - t0 < 700:
            a = llr[active]
            hard = active[np.isnan(a) | (np.abs(a) < 3.0)]
            again = _run_parallel(
                T, U[hard], 6, 2500, 11.0, 22.0, t0 + 980, nproc
            )
            good = ~np.isnan(again)
            llr[hard[good]] = again[good]

        pred = np.nan_to_num(llr, nan=-1.0, posinf=50.0, neginf=-50.0) > 0
        return pred[inv]

    return decode
