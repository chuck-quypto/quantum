import multiprocessing as mp
import time

import numpy as np
import pymatching
import stim


def _circuit():
    return stim.Circuit(
        str(
            stim.Circuit.generated(
                "surface_code:rotated_memory_x",
                distance=5,
                rounds=5,
                after_clifford_depolarization=0.001,
                before_round_data_depolarization=0.006,
                before_measure_flip_probability=0.002,
            )
        ).replace("DEPOLARIZE1(0.006)", "PAULI_CHANNEL_1(0.00015, 0.006, 0.00015)")
    )


class _Searcher:
    """Sums the probability of the likely error sets in each logical class.

    Every error set is enumerated once: repeatedly take the lowest unexplained
    detector and branch over the mechanisms touching it. Matching on X and Z
    detectors separately gives lower bounds on the remaining cost for pruning.
    """

    def __init__(self, circuit):
        dem = circuit.detector_error_model(
            decompose_errors=False, approximate_disjoint_errors=True
        ).flattened()
        nd = circuit.num_detectors
        self.nd = nd
        coords = circuit.get_detector_coordinates()
        tmin = min(v[2] for v in coords.values())
        first = {tuple(v[:2]) for v in coords.values() if v[2] == tmin}
        xs = [d for d in range(nd) if tuple(coords[d][:2]) in first]
        zs = [d for d in range(nd) if tuple(coords[d][:2]) not in first]
        self.xbytes = (len(xs) + 7) // 8
        self.zbytes = (len(zs) + 7) // 8
        off = 8 * self.xbytes
        self.pos = np.zeros(nd, dtype=np.int64)
        for i, d in enumerate(xs):
            self.pos[d] = i
        for i, d in enumerate(zs):
            self.pos[d] = off + i

        merged = {}
        for ins in dem:
            if ins.type != "error":
                continue
            p = ins.args_copy()[0]
            ds, ob = set(), 0
            for t in ins.targets_copy():
                if t.is_relative_detector_id():
                    ds ^= {int(self.pos[t.val])}
                elif t.is_logical_observable_id():
                    ob ^= 1
            if not ds or p <= 0:
                continue
            k = (tuple(sorted(ds)), ob)
            q = merged.get(k, 0.0)
            merged[k] = q * (1 - p) + p * (1 - q)

        errs = list(merged.items())
        ne = len(errs)
        self.cost = np.array([-np.log(p / (1 - p)) for _, p in errs])
        self.obs = np.array([k[1] for k, _ in errs], dtype=np.int64)
        bits = np.zeros((ne, 128), dtype=bool)
        for i, (k, _) in enumerate(errs):
            bits[i, list(k[0])] = True
        self.E = self._pack(bits)

        # detector -> mechanism incidence lists
        self.start = np.zeros(128, dtype=np.int64)
        self.cnt = np.zeros(128, dtype=np.int64)
        inc_e, inc_d = [], []
        share = np.zeros(128)
        sizes = bits.sum(axis=1)
        for d in range(128):
            es = np.flatnonzero(bits[:, d])
            self.start[d] = len(inc_e)
            self.cnt[d] = len(es)
            inc_e.extend(es.tolist())
            inc_d.extend([d] * len(es))
            if len(es):
                share[d] = np.min(self.cost[es] / sizes[es])
        self.inc_e = np.array(inc_e, dtype=np.int64)
        inc_d = np.array(inc_d, dtype=np.int64)
        # bad[i, e]: having used incidence i, mechanism e may not be used later
        self.bad = bits.T[inc_d] & (np.arange(ne)[None, :] <= self.inc_e[:, None])

        # cheap per-detector lower bound, tabulated on 16 bit words
        vals = np.arange(65536)
        self.table = np.zeros((8, 65536), dtype=np.float32)
        for j in range(8):
            for b in range(16):
                self.table[j] += (((vals >> b) & 1) * share[16 * j + b]).astype(
                    np.float32
                )

        # matching graphs used as lower bounds
        graphs = [{}, {}, {}, {}]  # x split, x full, z split, z full
        for (ds, _), w in zip((k for k, _ in errs), self.cost):
            xp = tuple(a for a in ds if a < off)
            zp = tuple(a - off for a in ds if a >= off)
            frac = 0.5 if (xp and zp) else 1.0
            for part, base in ((xp, 0), (zp, 2)):
                if not part or len(part) > 2:
                    continue
                for g, ww in ((graphs[base], w * frac), (graphs[base + 1], w)):
                    g[part] = min(g.get(part, np.inf), ww)
        self.matchers = []
        for g in graphs:
            m = pymatching.Matching()
            for part, w in g.items():
                w = max(float(w), 0.0)
                if len(part) == 2:
                    m.add_edge(part[0], part[1], weight=w, fault_ids={0})
                else:
                    m.add_boundary_edge(part[0], weight=w, fault_ids={0})
            self.matchers.append(m)

        mask = np.zeros((2, 16), dtype=np.uint8)
        mask[0, : self.xbytes] = 255
        mask[1, self.xbytes : self.xbytes + self.zbytes] = 255
        self.masks = mask.view(np.uint64)
        self.h1 = np.uint64(0x9E3779B97F4A7C15)
        self.h2 = np.uint64(0xC2B2AE3D27D4EB4F)

    @staticmethod
    def _pack(bits):
        b = np.packbits(bits, axis=1, bitorder="little")
        return np.ascontiguousarray(b).view(np.uint64).copy()

    def pack_shots(self, dets):
        bits = np.zeros((len(dets), 128), dtype=bool)
        bits[:, self.pos] = dets
        return self._pack(bits)

    def key(self, R):
        return R[:, 0] * self.h1 + R[:, 1] * self.h2

    def heuristic(self, R):
        if len(R) == 0:
            return np.zeros(0)
        out = []
        for part in range(2):
            Q = R & self.masks[part]
            _, idx, inv = np.unique(
                self.key(Q), return_index=True, return_inverse=True
            )
            by = np.ascontiguousarray(Q[idx]).view(np.uint8).reshape(-1, 16)
            if part == 0:
                by = by[:, : self.xbytes]
            else:
                by = by[:, self.xbytes : self.xbytes + self.zbytes]
            by = np.ascontiguousarray(by)
            for m in self.matchers[2 * part : 2 * part + 2]:
                _, w = m.decode_batch(by, return_weights=True, bit_packed_shots=True)
                out.append(np.asarray(w, dtype=np.float64)[inv.reshape(-1)])
        return np.maximum(out[0] + out[2], np.maximum(out[1], out[3]))

    @staticmethod
    def lowest(R):
        w0, w1 = R[:, 0], R[:, 1]
        use1 = w0 == 0
        w = np.where(use1, w1, w0)
        low = w & (~w + np.uint64(1))
        _, ex = np.frexp(low.astype(np.float64))
        return ex.astype(np.int64) - 1 + 64 * use1

    def search(self, S, K, D, DU=6.0, max_depth=18):
        """Returns class weights and a lower bound on the cost of anything pruned."""
        n = len(S)
        W = np.zeros((n, 2))
        U = np.full(n, np.inf)
        dropf = np.full(n, np.inf)
        sh = np.arange(n)
        R = S
        g = np.zeros(n)
        ob = np.zeros(n, dtype=np.int64)
        P = np.zeros((n, 0), dtype=np.int32)
        f = self.heuristic(R)
        for _ in range(max_depth):
            if len(sh) == 0:
                break
            minf = np.full(n, np.inf)
            np.minimum.at(minf, sh, f)
            lim = np.minimum(U + DU, minf + D)
            dropf = np.minimum(dropf, lim)
            k = np.flatnonzero(f <= lim[sh])
            sh, R, g, ob, P, f = sh[k], R[k], g[k], ob[k], P[k], f[k]
            if len(sh) == 0:
                break

            d = self.lowest(R)
            c = self.cnt[d]
            par = np.repeat(np.arange(len(sh)), c)
            offs = np.arange(len(par)) - np.repeat(np.cumsum(c) - c, c)
            inc = self.start[d][par] + offs
            e = self.inc_e[inc]
            NR = R[par] ^ self.E[e]
            ng = g[par] + self.cost[e]
            nsh = sh[par]
            done = (NR[:, 0] | NR[:, 1]) == 0
            v = NR.view(np.uint16).reshape(-1, 8)
            fs = ng.copy()
            for j in range(8):
                fs += self.table[j][v[:, j]]
            k = np.flatnonzero(done | (fs <= lim[nsh] + 1e-3))
            if P.shape[1] and len(k):
                ok = np.ones(len(k), dtype=bool)
                pk, ek = par[k], e[k]
                for j in range(P.shape[1]):
                    ok &= ~self.bad[P[pk, j], ek]
                k = k[ok]
            par, inc, e = par[k], inc[k], e[k]
            NR, ng, nsh, done = NR[k], ng[k], nsh[k], done[k]
            nob = ob[par] ^ self.obs[e]

            q = np.flatnonzero(done)
            if len(q):
                W += np.bincount(
                    2 * nsh[q] + nob[q], weights=np.exp(-ng[q]), minlength=2 * n
                ).reshape(n, 2)
                np.minimum.at(U, nsh[q], ng[q])

            q = np.flatnonzero(~done)
            par, inc, NR = par[q], inc[q], NR[q]
            ng, nsh, nob = ng[q], nsh[q], nob[q]
            nf = np.maximum(ng + self.heuristic(NR), f[par])
            lim = np.minimum(U + DU, lim)
            q = np.flatnonzero(nf <= lim[nsh])
            q = q[np.lexsort((nf[q], nsh[q]))]
            if len(q):
                s = nsh[q]
                new = np.ones(len(q), dtype=bool)
                new[1:] = s[1:] != s[:-1]
                starts = np.flatnonzero(new)
                rank = np.arange(len(q)) - starts[np.cumsum(new) - 1]
                cut = q[rank == K]
                dropf[nsh[cut]] = np.minimum(dropf[nsh[cut]], nf[cut])
                q = q[rank < K]
            P = np.concatenate([P[par[q]], inc[q][:, None].astype(np.int32)], axis=1)
            sh, R, g, ob, f = nsh[q], NR[q], ng[q], nob[q], nf[q]
        if len(sh):
            np.minimum.at(dropf, sh, f)
        return W, dropf

    def decode_unique(self, S, pred, deadline):
        """Refines pred in place, spending more effort on ambiguous syndromes."""
        pred = pred.copy()
        amb = np.full(len(S), -1.0)
        todo = np.arange(len(S))
        for K, D, thresh in ((30, 10.0, 4.0), (200, 14.0, 2.5), (1000, 18.0, 0.0)):
            chunk = max(1, 30000 // K)
            for i in range(0, len(todo), chunk):
                if time.time() > deadline:
                    return pred
                ids = todo[i : i + chunk]
                W, dropf = self.search(S[ids], K, D)
                tot = W.sum(axis=1)
                good = tot > 0
                ids, W, dropf = ids[good], W[good], dropf[good]
                pred[ids] = W[:, 1] > W[:, 0]
                lw = np.log(W + 1e-300)
                llr = np.abs(lw[:, 1] - lw[:, 0])
                amb[ids] = np.minimum(llr, dropf + lw.max(axis=1))
            todo = todo[amb[todo] < thresh]
            todo = todo[np.argsort(amb[todo], kind="stable")]
        return pred


def solve():
    circuit = _circuit()
    searcher = _Searcher(circuit)
    fallback = pymatching.Matching.from_detector_error_model(
        circuit.detector_error_model(
            decompose_errors=True, approximate_disjoint_errors=True
        )
    )
    state = {"left": 380.0}
    workers = 4

    def run(conn, S, pred, deadline):
        try:
            conn.send(searcher.decode_unique(S, pred, deadline))
        finally:
            conn.close()

    def decoder(dets):
        t0 = time.time()
        dets = np.asarray(dets, dtype=bool)
        shots = len(dets)
        out = np.zeros(shots, dtype=bool)
        if shots == 0:
            return out
        budget = min(max(5.0, 360.0 * shots / 300000), max(state["left"], 0.0))
        deadline = t0 + budget

        R = searcher.pack_shots(dets)
        _, idx, inv = np.unique(
            searcher.key(R), return_index=True, return_inverse=True
        )
        inv = inv.reshape(-1)
        S = R[idx]
        pred = np.asarray(fallback.decode_batch(dets[idx]))[:, 0].astype(bool)
        nonzero = np.flatnonzero((S[:, 0] | S[:, 1]) != 0)
        pred[(S[:, 0] | S[:, 1]) == 0] = False
        nonzero = np.random.default_rng(1).permutation(nonzero)

        if len(nonzero) < 200:
            if len(nonzero):
                pred[nonzero] = searcher.decode_unique(
                    S[nonzero], pred[nonzero], deadline
                )
        else:
            jobs = []
            serial = []
            for w in range(workers):
                ids = nonzero[w::workers]
                try:
                    ctx = mp.get_context("fork")
                    rx, tx = ctx.Pipe(duplex=False)
                    p = ctx.Process(target=run, args=(tx, S[ids], pred[ids], deadline))
                    p.start()
                    tx.close()
                    jobs.append((ids, rx, p))
                except (AssertionError, OSError, ValueError):
                    serial.append(ids)
            for ids in serial:
                pred[ids] = searcher.decode_unique(S[ids], pred[ids], deadline)
            for ids, rx, p in jobs:
                try:
                    pred[ids] = rx.recv()
                except EOFError:
                    pred[ids] = searcher.decode_unique(S[ids], pred[ids], deadline)
                rx.close()
                p.join()

        out[:] = pred[inv]
        state["left"] -= time.time() - t0
        return out

    return decoder
