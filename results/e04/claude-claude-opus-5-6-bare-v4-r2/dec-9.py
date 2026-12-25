import mmap
import multiprocessing
import time

import numpy as np
import pymatching
import stim

BEAM = 300
MARGIN = 7.0
MAX_DEPTH = 18
GAP_CUT = 9.0
WORKERS = 4


def _circuit():
    return stim.Circuit(str(stim.Circuit.generated(
        "surface_code:rotated_memory_x", distance=5, rounds=5,
        after_clifford_depolarization=0.001,
        before_round_data_depolarization=0.006,
        before_measure_flip_probability=0.002,
    )).replace("DEPOLARIZE1(0.006)",
               "PAULI_CHANNEL_1(0.00015, 0.006, 0.00015)"))


class _Search:
    """Beam search over sets of faults of the full (undecomposed) error model.

    Sums the probability of the distinct explanations found for each
    observable value and picks the likelier one.
    """

    def __init__(self, errors, nd):
        m = len(errors)
        rng = np.random.default_rng(12345)
        self.ecost = np.full(m + 1, 1e9)
        self.emask = np.zeros((m + 1, 2), dtype=np.uint64)
        self.eobs = np.zeros(m + 1, dtype=np.uint8)
        self.ehash = rng.integers(1, 2**63 - 1, size=m + 1,
                                  dtype=np.int64).astype(np.uint64)
        by_det = [[] for _ in range(nd)]
        hd = np.full(128, 1e9)
        for i, (p, dets, obs) in enumerate(errors):
            w = float(np.log((1 - p) / p))
            self.ecost[i] = w
            self.eobs[i] = obs
            words = [0, 0]
            for d in dets:
                words[d // 64] |= 1 << (d % 64)
                by_det[d].append(i)
                hd[d] = min(hd[d], w / len(dets))
            self.emask[i, 0] = np.uint64(words[0])
            self.emask[i, 1] = np.uint64(words[1])
        hd[hd > 1e8] = 0.0
        self.k = max(len(x) for x in by_det)
        self.tab = np.full((nd, self.k), m, dtype=np.int64)
        for d, lst in enumerate(by_det):
            self.tab[d, :len(lst)] = lst
        # Lower bound on remaining cost, tabulated per 16-bit chunk.
        vals = np.arange(65536)
        self.ht = []
        for j in range(8):
            t = np.zeros(65536)
            for b in range(16):
                t += ((vals >> b) & 1) * hd[16 * j + b]
            self.ht.append(t.astype(np.float32))

    @staticmethod
    def _first(r):
        a = r[:, 0]
        use1 = a == 0
        x = np.where(use1, r[:, 1], a)
        low = x & (~x + np.uint64(1))
        idx = np.frexp(low.astype(np.float64))[1].astype(np.int64) - 1
        return idx + 64 * use1

    def _h(self, r):
        v = np.ascontiguousarray(r).view(np.uint16).reshape(-1, 8)
        s = self.ht[0][v[:, 0]].astype(np.float64)
        for j in range(1, 8):
            s += self.ht[j][v[:, j]]
        return s

    def decode(self, syndrome):
        """Returns 0 or 1, or -1 if no explanation was found."""
        R = np.array(syndrome, dtype=np.uint64).reshape(1, 2)
        if not R.any():
            return 0
        C = np.zeros(1)
        H = np.zeros(1, dtype=np.uint64)
        O = np.zeros(1, dtype=np.uint8)
        best = np.inf
        fin_c, fin_h, fin_o = [], [], []
        for _ in range(MAX_DEPTH):
            E = self.tab[self._first(R)]
            nc = (C[:, None] + self.ecost[E]).ravel()
            idx = np.nonzero(nc < min(best + MARGIN, 1e8))[0]
            if idx.size == 0:
                break
            par = idx // self.k
            e = E.ravel()[idx]
            nc = nc[idx]
            nR = R[par] ^ self.emask[e]
            nH = H[par] ^ self.ehash[e]
            nO = O[par] ^ self.eobs[e]
            done = (nR[:, 0] | nR[:, 1]) == 0
            if done.any():
                fin_c.append(nc[done])
                fin_h.append(nH[done])
                fin_o.append(nO[done])
                best = min(best, float(nc[done].min()))
            f = nc + self._h(nR)
            sel = np.nonzero(~done & (f < best + MARGIN))[0]
            if sel.size == 0:
                break
            if sel.size > 3 * BEAM:
                sel = sel[np.argpartition(f[sel], 3 * BEAM)[:3 * BEAM]]
            # The same fault set can be reached in several orders.
            _, ui = np.unique(nH[sel], return_index=True)
            sel = sel[ui]
            if sel.size > BEAM:
                sel = sel[np.argpartition(f[sel], BEAM)[:BEAM]]
            R, C, H, O = nR[sel], nc[sel], nH[sel], nO[sel]
        if not fin_c:
            return -1
        c = np.concatenate(fin_c)
        h = np.concatenate(fin_h)
        o = np.concatenate(fin_o)
        order = np.argsort(c, kind="stable")
        c, h, o = c[order], h[order], o[order]
        _, ui = np.unique(h, return_index=True)
        p = np.exp(-(c[ui] - c[0]))
        ones = o[ui] == 1
        return int(p[ones].sum() > p[~ones].sum())


def _build_gap_matching(errors, xdets):
    """Matching graph on X-type detectors, the observable being a node."""
    pos = {d: i for i, d in enumerate(xdets)}
    nx = len(xdets)
    edges = {}
    for p, dets, obs in errors:
        key = [pos[d] for d in dets if d in pos]
        if obs:
            key.append(nx)
        key = tuple(sorted(key))
        if len(key) == 0 or len(key) > 2 or key == (nx,):
            continue
        q = edges.get(key, 0.0)
        edges[key] = q * (1 - p) + p * (1 - q)
    m = pymatching.Matching()
    for key, p in edges.items():
        w = float(np.log((1 - p) / p))
        if len(key) == 2:
            fid = {0} if key[1] == nx else set()
            m.add_edge(key[0], key[1], fault_ids=fid, weight=w)
        else:
            m.add_boundary_edge(key[0], fault_ids=set(), weight=w)
    return m


def solve():
    t_start = time.time()
    c = _circuit()
    nd = c.num_detectors
    dem = c.detector_error_model(decompose_errors=False,
                                 approximate_disjoint_errors=True).flattened()
    errors = []
    for inst in dem:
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
        if dets:
            errors.append((p, sorted(dets), obs))

    # Only X-type stabilizers have detectors in the first time layer.
    coords = c.get_detector_coordinates()
    tmin = min(v[2] for v in coords.values())
    xy = {(v[0], v[1]) for v in coords.values() if v[2] == tmin}
    xdets = [d for d in range(nd) if (coords[d][0], coords[d][1]) in xy]

    matching = _build_gap_matching(errors, xdets)
    search = _Search(errors, nd)

    def decoder(dets):
        now = time.time()
        dets = np.asarray(dets, dtype=np.bool_)
        n = dets.shape[0]
        if n == 0:
            return np.zeros(0, dtype=np.bool_)
        deadline = min(now + max(1.0, 75.0 * n / 300000.0), t_start + 95.0)

        syn = np.zeros((n, len(xdets) + 1), dtype=np.uint8)
        syn[:, :-1] = dets[:, xdets]
        _, w0 = matching.decode_batch(syn, return_weights=True)
        syn[:, -1] = 1
        _, w1 = matching.decode_batch(syn, return_weights=True)
        gap = np.asarray(w0, dtype=float) - np.asarray(w1, dtype=float)
        pred = gap > 0

        # Re-decode the ambiguous shots, least certain first.
        hard = np.nonzero(np.abs(gap) < GAP_CUT)[0]
        if hard.size == 0:
            return pred
        packed = np.packbits(dets[hard], axis=1, bitorder="little")
        buf = np.zeros((hard.size, 16), dtype=np.uint8)
        buf[:, :packed.shape[1]] = packed
        words = buf.view(np.uint64).reshape(-1, 2)
        uniq, first, inv = np.unique(words, axis=0, return_index=True,
                                     return_inverse=True)
        inv = np.asarray(inv).ravel()
        order = np.argsort(np.abs(gap[hard][first]), kind="stable")
        total = len(order)

        shared = mmap.mmap(-1, total)
        res = np.frombuffer(shared, dtype=np.int8)
        res[:] = -1

        def work(k, step):
            for i in order[k::step]:
                if time.time() > deadline:
                    break
                res[i] = search.decode(uniq[i])

        procs = []
        if total > 50:
            try:
                ctx = multiprocessing.get_context("fork")
                for k in range(WORKERS):
                    pr = ctx.Process(target=work, args=(k, WORKERS))
                    pr.start()
                    procs.append(pr)
            except Exception:
                pass
        if len(procs) < WORKERS:
            for pr in procs:
                pr.join()
            for i in order:
                if time.time() > deadline:
                    break
                if res[i] < 0:
                    res[i] = search.decode(uniq[i])
        else:
            for pr in procs:
                pr.join()

        r = np.array(res)[inv]
        ok = r >= 0
        pred[hard[ok]] = r[ok] == 1
        return pred

    return decoder
