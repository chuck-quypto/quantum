import os
import time
import tempfile

import numpy as np
import stim
import pymatching
import scipy.sparse as sp


def _make_circuit():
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


class _BeliefMatching:
    """Product-sum BP on the full (hyperedge) detector error model, followed by
    matching on the X-detector graph with BP posterior weights for shots where
    BP did not converge."""

    BATCH = 256
    MAX_ITER = 48
    AVG_K = 8
    BUDGET = 700.0

    def __init__(self):
        f32 = np.float32
        c = _make_circuit()
        try:
            dem = c.detector_error_model(decompose_errors=True)
        except Exception:
            dem = c.detector_error_model(
                decompose_errors=True, ignore_decomposition_failures=True
            )
        self.fallback = pymatching.Matching.from_detector_error_model(dem)
        self.ok = False
        try:
            self._build(c, dem)
            self.ok = True
        except Exception:
            self.ok = False

    def _build(self, c, dem):
        f32 = np.float32
        D = c.num_detectors
        self.D = D
        coords = c.get_detector_coordinates()
        tmin = min(v[-1] for v in coords.values())
        xpos = {tuple(v[:-1]) for v in coords.values() if v[-1] == tmin}
        isX = [tuple(coords[d][:-1]) in xpos for d in range(D)]
        xdets = [d for d in range(D) if isX[d]]
        if len(xdets) == 0 or len(xdets) == D:
            raise RuntimeError("cannot classify detectors")
        xnode = {d: i for i, d in enumerate(xdets)}
        nX = len(xdets)
        self.xdets = np.array(xdets, dtype=np.int64)
        self.nX = nX

        mech = {}
        for inst in dem.flattened():
            if inst.type != "error":
                continue
            p = float(inst.args_copy()[0])
            comps = []
            cur_d = []
            cur_o = False
            for t in inst.targets_copy():
                if t.is_separator():
                    comps.append((cur_d, cur_o))
                    cur_d = []
                    cur_o = False
                elif t.is_relative_detector_id():
                    cur_d.append(t.val)
                elif t.is_logical_observable_id():
                    if t.val == 0:
                        cur_o = not cur_o
            comps.append((cur_d, cur_o))
            full = set()
            fo = False
            for d, o in comps:
                full.symmetric_difference_update(set(d))
                fo ^= o
            if not full:
                continue
            key = (frozenset(full), fo)
            if key in mech:
                q = mech[key][0]
                mech[key][0] = q * (1 - p) + p * (1 - q)
            else:
                mech[key] = [p, comps]

        keys = list(mech.keys())
        N = len(keys)
        self.N = N
        probs = np.array([mech[k][0] for k in keys], dtype=np.float64)
        probs = np.clip(probs, 1e-12, 0.499)
        self.prior = np.log((1 - probs) / probs).astype(f32)
        self.obs_vars = np.array(
            [v for v, k in enumerate(keys) if k[1]], dtype=np.int64
        )

        # Tanner graph edges, sorted by check
        ev = []
        ec = []
        for v, k in enumerate(keys):
            for d in k[0]:
                ec.append(d)
                ev.append(v)
        ev = np.array(ev, dtype=np.int64)
        ec = np.array(ec, dtype=np.int64)
        order = np.lexsort((ev, ec))
        ev = ev[order]
        ec = ec[order]
        E = len(ev)
        self.ev = ev
        self.ec = ec
        self.cs = [int(x) for x in np.searchsorted(ec, np.arange(D + 1))]
        self.prior_e = np.ascontiguousarray(self.prior[ev])
        self.V = sp.csr_matrix(
            (np.ones(E, dtype=f32), (ev, np.arange(E))), shape=(N, E)
        )
        self.Hm = sp.csr_matrix((np.ones(E, dtype=f32), (ec, ev)), shape=(D, N))

        # X-detector matching graph edges
        edge_id = {}
        e_nodes = []
        e_obs = []
        rows = []
        cols = []
        for v, k in enumerate(keys):
            comps = mech[k][1]
            cnt = {}
            for d, o in comps:
                xd = tuple(sorted(xnode[x] for x in set(d) if isX[x]))
                if len(xd) == 0 or len(xd) > 2:
                    continue
                g = edge_id.get(xd)
                if g is None:
                    g = len(e_nodes)
                    edge_id[xd] = g
                    e_nodes.append(xd)
                    e_obs.append(bool(o))
                cnt[g] = cnt.get(g, 0) ^ 1
            for g, kk in cnt.items():
                if kk:
                    rows.append(g)
                    cols.append(v)
        G = len(e_nodes)
        self.G = G
        self.M = sp.csr_matrix(
            (np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(G, N)
        )
        self.e1 = [int(x[0]) for x in e_nodes]
        self.e2 = [int(x[1]) if len(x) == 2 else -1 for x in e_nodes]
        self.efid = [{0} if o else None for o in e_obs]
        self.e_obs = np.array(e_obs, dtype=bool)
        ir = []
        ic = []
        for g, x in enumerate(e_nodes):
            for a in x:
                ir.append(a)
                ic.append(g)
        self.IncT = sp.csr_matrix(
            (np.ones(len(ir), dtype=np.float64), (ir, ic)), shape=(nX, G)
        )

    # ------------------------------------------------------------------ BP
    def _bp(self, S, max_iter):
        f32 = np.float32
        B = S.shape[0]
        D = self.D
        cs = self.cs
        synf = np.ascontiguousarray(S.T.astype(f32))
        sgn = (1 - 2 * synf).astype(f32)
        Mvc = np.repeat(self.prior_e[:, None], B, axis=1)
        active = np.arange(B)
        pred = np.zeros(B, dtype=bool)
        K = min(self.AVG_K, max_iter)
        acc_start = max_iter - K
        Lacc = None
        lim = f32(0.999999)
        prior_col = self.prior[:, None]
        with np.errstate(all="ignore"):
            for it in range(max_iter):
                Ba = active.size
                T = np.exp(Mvc)
                T += f32(1)
                np.divide(f32(-2), T, out=T)
                T += f32(1)
                np.putmask(T, T == 0, f32(1e-10))
                P = np.empty((D, Ba), dtype=f32)
                for ci in range(D):
                    np.multiply.reduce(T[cs[ci]:cs[ci + 1]], axis=0, out=P[ci])
                P *= sgn
                C = P[self.ec]
                C /= T
                np.clip(C, -lim, lim, out=C)
                np.subtract(f32(1), C, out=T)
                C += f32(1)
                C /= T
                np.log(C, out=C)
                L = self.V @ C
                L += prior_col
                hard = (L < 0).astype(f32)
                par = self.Hm @ hard
                ok = (np.mod(par, 2) == synf).all(axis=0)
                if it >= acc_start:
                    if Lacc is None:
                        Lacc = L.copy()
                    else:
                        Lacc += L
                if ok.any():
                    idx = active[ok]
                    if self.obs_vars.size:
                        pred[idx] = (
                            hard[self.obs_vars][:, ok].sum(axis=0) % 2
                        ) > 0.5
                    keep = ~ok
                    active = active[keep]
                    if active.size == 0:
                        return pred, active, None
                    synf = np.ascontiguousarray(synf[:, keep])
                    sgn = np.ascontiguousarray(sgn[:, keep])
                    L = L[:, keep]
                    C = C[:, keep]
                    if Lacc is not None:
                        Lacc = Lacc[:, keep]
                if it == max_iter - 1:
                    break
                Mvc = L[self.ev]
                Mvc -= C
        Lrem = Lacc / f32(K)
        return pred, active, Lrem

    # ------------------------------------------------------------ matching
    def _match(self, S, L):
        # S: (Br, D) bool, L: (N, Br) posterior LLRs
        Br = S.shape[0]
        L = np.nan_to_num(L.astype(np.float64), nan=0.0, posinf=60.0, neginf=-60.0)
        with np.errstate(all="ignore"):
            t = np.abs(np.tanh(L / 2))
            a = np.log(np.maximum(t, 1e-30))
            neg = (L < 0).astype(np.float64)
            Lg = self.M @ a
            ng = self.M @ neg
            sg = 1 - 2 * (np.rint(ng) % 2)
            pg = 0.5 * (1 - sg * np.exp(Lg))
            pg = np.clip(pg, 1e-12, 1 - 1e-12)
            w = np.log((1 - pg) / pg)
        flip = w < 0
        wabs = np.abs(w)
        fx = self.IncT @ flip.astype(np.float64)
        fxb = ((np.rint(fx) % 2) > 0.5).T
        sx = (S[:, self.xdets] ^ fxb).astype(np.uint8)
        base = (flip[self.e_obs].sum(axis=0) % 2).astype(bool)
        out = np.zeros(Br, dtype=bool)
        e1 = self.e1
        e2 = self.e2
        efid = self.efid
        for j in range(Br):
            try:
                m = pymatching.Matching()
                wl = wabs[:, j].tolist()
                for a_, b_, f_, wt in zip(e1, e2, efid, wl):
                    if b_ < 0:
                        m.add_boundary_edge(a_, fault_ids=f_, weight=wt)
                    else:
                        m.add_edge(a_, b_, fault_ids=f_, weight=wt)
                r = m.decode(sx[j])
                res = bool(r[0]) if len(r) else False
                out[j] = res ^ bool(base[j])
            except Exception:
                r = self.fallback.decode(S[j].astype(np.uint8))
                out[j] = bool(r[0]) if len(r) else False
        return out

    # --------------------------------------------------------------- chunk
    def _chunk_inner(self, dets):
        n = dets.shape[0]
        pred = np.zeros(n, dtype=bool)
        B = self.BATCH
        nb = (n + B - 1) // B
        max_iter = self.MAX_ITER
        t0 = time.time()
        for bi in range(nb):
            start = bi * B
            S = dets[start:start + B]
            p, rem, Lrem = self._bp(S, max_iter)
            if rem.size:
                p[rem] = self._match(S[rem], Lrem)
            pred[start:start + S.shape[0]] = p
            done = bi + 1
            left_b = nb - done
            if left_b > 0 and done >= 2:
                el = time.time() - t0
                proj = el / done * left_b
                left = self.BUDGET - el
                if proj > left:
                    max_iter = max(6, int(max_iter * max(left, 1.0) / proj))
        return pred

    def _chunk(self, dets):
        if dets.shape[0] == 0:
            return np.zeros(0, dtype=bool)
        if self.ok:
            try:
                return self._chunk_inner(dets)
            except Exception:
                pass
        r = self.fallback.decode_batch(dets.astype(np.uint8))
        r = np.asarray(r)
        if r.ndim == 2:
            r = r[:, 0]
        return r.astype(bool)

    # -------------------------------------------------------------- decode
    def decode(self, dets):
        dets = np.asarray(dets)
        if dets.ndim == 1:
            dets = dets[None, :]
        dets = np.ascontiguousarray(dets.astype(bool))
        n = dets.shape[0]
        nproc = min(4, os.cpu_count() or 1)
        if n < 2000 or nproc < 2 or not hasattr(os, "fork"):
            return self._chunk(dets)
        bounds = [int(x) for x in np.linspace(0, n, nproc + 1)]
        try:
            tmpdir = tempfile.mkdtemp()
        except Exception:
            return self._chunk(dets)
        jobs = []
        for i in range(1, nproc):
            path = os.path.join(tmpdir, "r%d.npy" % i)
            try:
                pid = os.fork()
            except Exception:
                pid = -1
            if pid == 0:
                code = 1
                try:
                    r = self._chunk(dets[bounds[i]:bounds[i + 1]])
                    tmp = os.path.join(tmpdir, "t%d.npy" % i)
                    np.save(tmp, r)
                    os.replace(tmp, path)
                    code = 0
                except BaseException:
                    code = 1
                finally:
                    os._exit(code)
            jobs.append((pid, path, i))
        out = np.zeros(n, dtype=bool)
        out[bounds[0]:bounds[1]] = self._chunk(dets[bounds[0]:bounds[1]])
        for pid, path, i in jobs:
            r = None
            if pid > 0:
                try:
                    os.waitpid(pid, 0)
                except Exception:
                    pass
                try:
                    r = np.load(path).astype(bool)
                    if r.shape[0] != bounds[i + 1] - bounds[i]:
                        r = None
                except Exception:
                    r = None
            if r is None:
                r = self._chunk(dets[bounds[i]:bounds[i + 1]])
            out[bounds[i]:bounds[i + 1]] = r
            try:
                if os.path.exists(path):
                    os.remove(path)
            except Exception:
                pass
        try:
            os.rmdir(tmpdir)
        except Exception:
            pass
        return out


def solve():
    dec = _BeliefMatching()

    def decoder(dets):
        return dec.decode(dets)

    return decoder
