import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import stim

_CAP = 16_000_000      # max number of weight-3 configurations stored in the table
_PATH_CAP = 2_000_000  # max number of search paths per chunk
_CHUNK_PATHS = 500_000


def _make_circuit():
    return stim.Circuit.generated(
        "color_code:memory_xyz",
        distance=5,
        rounds=5,
        after_clifford_depolarization=0.002,
        before_round_data_depolarization=0.002,
        before_measure_flip_probability=0.002,
        after_reset_flip_probability=0.002,
    )


class _Decoder:
    def __init__(self, circuit):
        self.nd = circuit.num_detectors
        if self.nd > 64:
            raise ValueError("too many detectors for this decoder")
        dem = circuit.detector_error_model()
        try:
            dem = dem.flattened()
        except Exception:
            dem = circuit.detector_error_model(flatten_loops=True)
        merged = {}
        for inst in dem:
            if not hasattr(inst, "type") or inst.type != "error":
                continue
            p = float(inst.args_copy()[0])
            dets = set()
            ob = 0
            for t in inst.targets_copy():
                if t.is_relative_detector_id():
                    dets ^= {int(t.val)}
                elif t.is_logical_observable_id():
                    if t.val == 0:
                        ob ^= 1
            if not dets or p <= 0:
                continue
            key = (tuple(sorted(dets)), ob)
            q = merged.get(key, 0.0)
            merged[key] = q * (1 - p) + p * (1 - q)

        deg = np.zeros(self.nd, dtype=np.int64)
        for (dets, ob) in merged:
            for d in dets:
                deg[d] += 1
        rank = np.argsort(deg, kind="stable")
        pos = np.zeros(self.nd, dtype=np.int64)
        pos[rank] = np.arange(self.nd)
        self.bitval = np.array([1 << int(p) for p in pos], dtype=np.uint64)

        masks, obs, ws = [], [], []
        for (dets, ob), p in merged.items():
            m = 0
            for d in dets:
                m |= 1 << int(pos[d])
            p = min(p, 0.499999)
            masks.append(m)
            obs.append(ob)
            ws.append(p / (1 - p))
        ws = np.array(ws, dtype=np.float64)
        order = np.argsort(-ws, kind="stable")
        self.em = np.array(masks, dtype=np.uint64)[order]
        self.eo = np.array(obs, dtype=np.uint8)[order]
        self.ew = ws[order]
        self.N = len(self.ew)

        lists = []
        for b in range(64):
            sel = np.flatnonzero((self.em >> np.uint64(b)) & np.uint64(1))
            lists.append(sel.astype(np.int64))
        self.cs_cnt = np.array([len(x) for x in lists], dtype=np.int64)
        self.cs_start = np.concatenate([[0], np.cumsum(self.cs_cnt)[:-1]]).astype(np.int64)
        self.cs_idx = np.concatenate(lists).astype(np.int64)
        nzc = self.cs_cnt[self.cs_cnt > 0]
        self.g = float(nzc.mean()) if len(nzc) else 1.0

        self._built = False
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ table
    def _build(self):
        em, eo, ew, N = self.em, self.eo, self.ew, self.N
        I, J = np.triu_indices(N, 1)
        pw = ew[I] * ew[J]
        ordp = np.argsort(-pw, kind="stable")
        pw_s = pw[ordp]
        pm_s = (em[I] ^ em[J])[ordp]
        po_s = (eo[I] ^ eo[J])[ordp]
        pI_s = I[ordp]
        del I, J, pw, ordp
        npairs = len(pw_s)
        negpw = -pw_s

        ntri = N * (N - 1) * (N - 2) // 6
        if ntri <= _CAP:
            tau = 0.0
            cnt = np.full(N, npairs, dtype=np.int64)
        else:
            def counts(t):
                return np.searchsorted(negpw, -(t / ew), side="right")
            lo = float(ew.min()) ** 3 * 0.5
            hi = float(ew.max()) ** 3 * 2.0
            for _ in range(50):
                mid = float(np.sqrt(lo * hi))
                if counts(mid).sum() / 3.0 > _CAP:
                    lo = mid
                else:
                    hi = mid
            tau = hi
            cnt = counts(tau)
        complete = (tau == 0.0)

        tk, to, tw = [], [], []
        total = 0
        for i in range(max(N - 2, 0)):
            c = int(cnt[i])
            if c == 0:
                continue
            sel = np.flatnonzero(pI_s[:c] > i)
            if len(sel) == 0:
                continue
            tk.append(em[i] ^ pm_s[sel])
            to.append(eo[i] ^ po_s[sel])
            tw.append((ew[i] * pw_s[sel]).astype(np.float32))
            total += len(sel)
            if total > 1.5 * _CAP:
                complete = False
                break

        nbase = 1 + N + npairs
        keys = np.concatenate([np.zeros(1, dtype=np.uint64), em, pm_s] + tk)
        del tk
        obs = np.concatenate([np.zeros(1, dtype=np.uint8), eo, po_s] + to)
        del to
        w = np.concatenate(
            [np.ones(1, dtype=np.float32), ew.astype(np.float32), pw_s.astype(np.float32)] + tw
        )
        del tw, pm_s, po_s, pw_s, pI_s, negpw
        flag = np.zeros(len(keys), dtype=np.uint8)
        flag[:nbase] = 1
        if complete:
            flag[:] = 1

        order = np.argsort(keys)
        ks = keys[order]
        del keys
        new = np.empty(len(ks), dtype=bool)
        new[0] = True
        np.not_equal(ks[1:], ks[:-1], out=new[1:])
        starts = np.flatnonzero(new)
        del new
        self.K = ks[starts].copy()
        del ks
        obs_s = obs[order]
        del obs
        w_s = w[order]
        del w
        tmp = np.where(obs_s == 0, w_s, np.float32(0))
        self.U0 = np.add.reduceat(tmp, starts)
        tmp = np.where(obs_s != 0, w_s, np.float32(0))
        self.U1 = np.add.reduceat(tmp, starts)
        del tmp, obs_s, w_s
        fs = flag[order]
        del flag, order
        self.F = np.maximum.reduceat(fs, starts).astype(bool)
        del fs
        self._built = True

    # ----------------------------------------------------------------- search
    def _search(self, synd, D, cap):
        n = len(synd)
        P0 = np.zeros(n, dtype=np.float64)
        P1 = np.zeros(n, dtype=np.float64)
        comp = np.zeros(n, dtype=bool)
        K, U0, U1, F = self.K, self.U0, self.U1, self.F
        nk = len(K)
        one = np.uint64(1)

        def acc(ids, r, o, pw):
            idx = np.searchsorted(K, r)
            idx[idx >= nk] = 0
            hit = K[idx] == r
            if not hit.any():
                return
            ih = ids[hit]
            ix = idx[hit]
            pwh = pw[hit]
            sw = o[hit] != 0
            a0 = pwh * U0[ix]
            a1 = pwh * U1[ix]
            c0 = np.where(sw, a1, a0)
            c1 = np.where(sw, a0, a1)
            P0[:] += np.bincount(ih, weights=c0, minlength=n)
            P1[:] += np.bincount(ih, weights=c1, minlength=n)
            comp[ih[F[ix]]] = True

        ids = np.arange(n, dtype=np.int64)
        r = np.array(synd, dtype=np.uint64)
        o = np.zeros(n, dtype=np.uint8)
        pw = np.ones(n, dtype=np.float64)
        for depth in range(D + 1):
            if len(r) == 0:
                break
            if depth == D:
                acc(ids, r, o, pw)
                break
            z = r == 0
            if z.any():
                acc(ids[z], r[z], o[z], pw[z])
                nz = ~z
                ids, r, o, pw = ids[nz], r[nz], o[nz], pw[nz]
                if len(r) == 0:
                    break
            lb = r & (~r + one)
            _, ex = np.frexp(lb.astype(np.float64))
            bit = ex.astype(np.int64) - 1
            cnt = self.cs_cnt[bit]
            st = self.cs_start[bit]
            tot = int(cnt.sum())
            if tot == 0:
                break
            if tot > cap:
                od = np.argsort(-pw)
                cs = np.cumsum(cnt[od])
                k = int(np.searchsorted(cs, cap, side="right"))
                k = max(k, 1)
                keep = od[:k]
                ids, r, o, pw, cnt, st = ids[keep], r[keep], o[keep], pw[keep], cnt[keep], st[keep]
                tot = int(cnt.sum())
            rep = np.repeat(np.arange(len(r), dtype=np.int64), cnt)
            off = np.arange(tot, dtype=np.int64) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            e = self.cs_idx[np.repeat(st, cnt) + off]
            del off
            r = r[rep] ^ self.em[e]
            o = o[rep] ^ self.eo[e]
            pw = pw[rep] * self.ew[e]
            ids = ids[rep]
            del rep, e
        return np.stack([P0, P1], axis=1), comp

    def _run(self, synd, D, deadline, cap=_PATH_CAP):
        n = len(synd)
        P = np.zeros((n, 2), dtype=np.float64)
        comp = np.zeros(n, dtype=bool)
        done = np.zeros(n, dtype=bool)
        if n == 0:
            return P, comp, done
        chunk = max(1, int(_CHUNK_PATHS / (self.g ** D)))
        ranges = [(a, min(a + chunk, n)) for a in range(0, n, chunk)]

        def work(rg):
            if time.time() > deadline:
                return None
            return self._search(synd[rg[0]:rg[1]], D, cap)

        with ThreadPoolExecutor(max_workers=4) as ex:
            for rg, res in zip(ranges, ex.map(work, ranges)):
                if res is None:
                    continue
                a, b = rg
                P[a:b] = res[0]
                comp[a:b] = res[1]
                done[a:b] = True
        return P, comp, done

    # ----------------------------------------------------------------- decode
    def decode(self, dets):
        with self._lock:
            if not self._built:
                self._build()
        t0 = time.time()
        dets = np.asarray(dets)
        if dets.ndim == 1:
            dets = dets.reshape(1, -1)
        dets = dets.astype(bool)
        nshots = dets.shape[0]
        if nshots == 0:
            return np.zeros(0, dtype=bool)
        s = np.zeros(nshots, dtype=np.uint64)
        for d in range(min(self.nd, dets.shape[1])):
            s += dets[:, d].astype(np.uint64) * self.bitval[d]
        us, inv = np.unique(s, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        m = len(us)
        B = max(20.0, 400.0 * nshots / 100000.0)

        P, comp, done = self._run(us, 1, t0 + 1e9)
        depth = np.ones(m, dtype=np.int64)

        def upd(idx, p, c, dn, D):
            ok = dn & (p.sum(1) >= P[idx].sum(1))
            j = idx[ok]
            P[j] = p[ok]
            comp[j] = c[ok]
            depth[j] = D
            j2 = idx[dn & ~ok]
            comp[j2] = True
            depth[j2] = D

        # mandatory deepening: syndromes whose minimum-weight level is not covered
        for D, frac in ((2, 0.50), (3, 0.62), (4, 0.72)):
            idx = np.flatnonzero(~comp)
            if len(idx) == 0:
                break
            p, c, dn = self._run(us[idx], D, t0 + frac * B)
            upd(idx, p, c, dn, D)

        # refinement of ambiguous syndromes, most ambiguous first
        for D, frac in ((2, 0.85), (3, 1.0)):
            if time.time() > t0 + frac * B:
                continue
            mx = P.max(1)
            mn = P.min(1)
            ratio = np.where(mx > 0, mn / np.maximum(mx, 1e-300), 0.0)
            cand = np.flatnonzero((depth == D - 1) & (ratio > 0.01) & (us != 0))
            if len(cand) == 0:
                continue
            cand = cand[np.argsort(-ratio[cand])]
            p, c, dn = self._run(us[cand], D, t0 + frac * B)
            upd(cand, p, c, dn, D)

        pred_u = P[:, 1] > P[:, 0]
        return pred_u[inv].astype(bool)


def solve():
    circuit = _make_circuit()
    dec = _Decoder(circuit)

    def decoder(dets):
        return dec.decode(dets)

    return decoder
