import mmap
import os
import time

import numpy as np
import stim

LOGICAL = np.uint64(1 << 63)
DET_MASK = np.uint64((1 << 63) - 1)
K1 = np.uint64(0x9E3779B97F4A7C15)
K2 = np.uint64(0xC2B2AE3D27D4EB4F)
K3 = np.uint64(0x165667B19E3779F9)
SH = np.uint64(29)
WORKERS = 4
TIME_LIMIT = 400.0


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


def _shared(shape):
    n = int(np.prod(shape))
    buf = mmap.mmap(-1, max(8, n * 8))
    return np.frombuffer(buf, dtype=np.float64, count=n).reshape(shape)


def _parallel(fn, nchunks):
    """Run fn(chunk) for every chunk in forked workers (interleaved split)."""
    pids = []
    for w in range(WORKERS):
        pid = os.fork()
        if pid == 0:
            code = 1
            try:
                for i in range(w, nchunks, WORKERS):
                    fn(i)
                code = 0
            except BaseException:
                import traceback

                traceback.print_exc()
            finally:
                os._exit(code)
        pids.append(pid)
    bad = False
    for pid in pids:
        _, status = os.waitpid(pid, 0)
        bad |= status != 0
    if bad:
        raise RuntimeError("decoder worker failed")


class _SumDecoder:
    """Beam search over error sets that explain the syndrome.

    Always resolves the lowest fired detector, merges equal residual
    syndromes by adding probabilities, and sums each logical class.
    """

    def __init__(self, circuit):
        dem = circuit.detector_error_model(
            decompose_errors=False, approximate_disjoint_errors=True
        ).flattened()
        n = circuit.num_detectors
        assert n <= 127
        self.n = n
        coords = circuit.get_detector_coordinates()
        self.order = np.array(
            sorted(range(n), key=lambda d: (coords[d][2], coords[d][0], coords[d][1]))
        )
        pos = np.empty(n, dtype=int)
        pos[self.order] = np.arange(n)

        probs = {}
        for inst in dem:
            if inst.type != "error":
                continue
            p = inst.args_copy()[0]
            ds, obs = set(), False
            for t in inst.targets_copy():
                if t.is_relative_detector_id():
                    ds ^= {int(pos[t.val])}
                elif t.is_logical_observable_id():
                    obs ^= True
            if not ds or p <= 0:
                continue
            key = (tuple(sorted(ds)), obs)
            q = probs.get(key, 0.0)
            probs[key] = q * (1 - p) + p * (1 - q)

        per_det = [[] for _ in range(n)]
        hd = np.full(128, 50.0)
        for (ds, obs), p in probs.items():
            w = float(np.log((1 - p) / p))
            m = sum(1 << d for d in ds)
            a = m & ((1 << 64) - 1)
            b = (m >> 64) | ((1 << 63) if obs else 0)
            for d in ds:
                per_det[d].append((w, a, b))
                hd[d] = min(hd[d], w / len(ds))
        hd[n:] = 0.0
        self.cnt = np.array([len(x) for x in per_det], dtype=np.int64)
        self.start = np.concatenate([[0], np.cumsum(self.cnt)[:-1]]).astype(np.int64)
        flat = [e for x in per_det for e in x]
        self.ew = np.array([e[0] for e in flat], dtype=np.float64)
        self.e0 = np.array([e[1] for e in flat], dtype=np.uint64)
        self.e1 = np.array([e[2] for e in flat], dtype=np.uint64)

        # Lower bound on remaining cost, tabulated per 16 bit word.
        vals = np.arange(65536)
        self.tab = []
        for k in range(8):
            t = np.zeros(65536, dtype=np.float64)
            for b in range(16):
                t += ((vals >> b) & 1) * hd[16 * k + b]
            self.tab.append(t)

    def h(self, r0, r1):
        a = r0.view(np.uint16).reshape(-1, 4)
        b = r1.view(np.uint16).reshape(-1, 4)
        out = self.tab[0][a[:, 0]]
        for k in range(1, 4):
            out += self.tab[k][a[:, k]]
        for k in range(4):
            out += self.tab[4 + k][b[:, k]]
        return out

    @staticmethod
    def lowest(r0, r1):
        r1 = r1 & DET_MASK
        use1 = r0 == 0
        r = np.where(use1, r1, r0)
        low = r & (~r + np.uint64(1))
        idx = np.frexp(low.astype(np.float64))[1].astype(np.int64) - 1
        return idx + 64 * use1

    def run(self, s0, s1, beam, delta, max_depth=32):
        """Return (shots, 2) array of summed likelihoods."""
        S = len(s0)
        P = np.zeros((S, 2))
        done = np.full(S, np.inf)
        zero = (s0 == 0) & (s1 == 0)
        P[zero, 0] = 1.0
        sid = np.flatnonzero(~zero)
        r0 = s0[sid].copy()
        r1 = s1[sid].copy()
        cost = np.zeros(len(sid))
        for _ in range(max_depth):
            if len(sid) == 0:
                break
            d = self.lowest(r0, r1)
            c = self.cnt[d]
            total = int(c.sum())
            if total == 0:
                break
            ends = np.cumsum(c)
            par = np.repeat(np.arange(len(sid)), c)
            ei = np.arange(total) + np.repeat(self.start[d] - (ends - c), c)
            n0 = r0[par] ^ self.e0[ei]
            n1 = r1[par] ^ self.e1[ei]
            nc = cost[par] + self.ew[ei]
            ns = sid[par]

            fin = (n0 == 0) & ((n1 & DET_MASK) == 0)
            if fin.any():
                fs = ns[fin]
                fl = (n1[fin] != 0).astype(np.int64)
                P += np.bincount(
                    fs * 2 + fl, weights=np.exp(-nc[fin]), minlength=2 * S
                ).reshape(S, 2)
                tot = P.sum(axis=1)
                ok = tot > 0
                done[ok] = -np.log(tot[ok])

            f = nc + self.h(n0, n1)
            f[fin] = np.inf
            first = np.flatnonzero(np.r_[True, ns[1:] != ns[:-1]])
            best = np.full(S, np.inf)
            best[ns[first]] = np.minimum.reduceat(f, first)
            limit = np.minimum(best, done) + delta
            keep = np.flatnonzero((f <= limit[ns]) & ~fin)
            if len(keep) == 0:
                break
            n0, n1, nc, ns, f = n0[keep], n1[keep], nc[keep], ns[keep], f[keep]

            # Merge identical (shot, residual, logical) states.
            key = n0 * K1
            key ^= key >> SH
            key = (key + n1) * K2
            key ^= key >> SH
            key = (key + ns.astype(np.uint64)) * K3
            o = np.argsort(key)
            k = key[o]
            g = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
            rep = o[g]
            mc = -np.log(np.add.reduceat(np.exp(-nc[o]), g))
            mf = f[rep] - nc[rep] + mc
            ms = ns[rep]

            # Keep the best states of each shot.
            o2 = np.argsort(ms * 4096.0 + mf)
            ss = ms[o2]
            g2 = np.flatnonzero(np.r_[True, ss[1:] != ss[:-1]])
            lens = np.diff(np.r_[g2, len(ss)])
            rank = np.arange(len(ss)) - np.repeat(g2, lens)
            o2 = o2[rank < beam]
            sel = rep[o2]
            sid, r0, r1, cost = ms[o2], n0[sel], n1[sel], mc[o2]
        return P


def _matching_predictions(circuit, dets):
    """Cheap independent opinions, used only to flag shots for a wider search."""
    preds = []
    try:
        import pymatching

        dem = circuit.detector_error_model(
            decompose_errors=True, approximate_disjoint_errors=True
        )
    except Exception:
        return preds
    try:
        m = pymatching.Matching.from_detector_error_model(dem)
        preds.append(np.asarray(m.decode_batch(dets))[:, 0].astype(bool))
    except Exception:
        pass
    try:
        m = pymatching.Matching.from_detector_error_model(
            dem, enable_correlations=True
        )
        preds.append(
            np.asarray(m.decode_batch(dets, enable_correlations=True))[:, 0].astype(
                bool
            )
        )
    except Exception:
        pass
    return preds


def solve():
    t0 = time.time()
    circuit = _circuit()
    dec = _SumDecoder(circuit)

    def decode(dets):
        dets = np.asarray(dets, dtype=bool)
        shots = len(dets)
        if shots == 0:
            return np.zeros(0, dtype=bool)
        bits = np.zeros((shots, 128), dtype=np.uint8)
        bits[:, : dec.n] = dets[:, dec.order]
        packed = np.packbits(bits, axis=1, bitorder="little")
        words = np.ascontiguousarray(packed).view(np.uint64).reshape(shots, 2)
        _, idx, inv = np.unique(
            words, axis=0, return_index=True, return_inverse=True
        )
        inv = np.asarray(inv).reshape(-1)
        s0 = words[idx, 0].copy()
        s1 = words[idx, 1].copy()
        U = len(idx)

        # Pass 1: narrow beam on every distinct syndrome.
        res = _shared((U, 2))
        size = 500

        def pass1(i):
            a, b = i * size, min(U, (i + 1) * size)
            res[a:b] = dec.run(s0[a:b], s1[a:b], beam=20, delta=10.0)

        _parallel(pass1, (U + size - 1) // size)

        P = np.array(res)
        pred = P[:, 1] > P[:, 0]
        hi = P.max(axis=1)
        lo = P.min(axis=1)
        margin = np.full(U, 100.0)
        both = lo > 0
        margin[both] = np.log(hi[both] / lo[both])
        margin[hi <= 0] = 0.0
        costly = (~both) & (hi > 0) & (hi < np.exp(-45.0))
        margin[costly] = 5.9
        for q in _matching_predictions(circuit, dets[idx]):
            dis = q != pred
            margin[dis] = np.minimum(margin[dis], 3.0)

        # Pass 2: wide beam on doubtful syndromes, most doubtful first.
        hard = np.flatnonzero(margin < 6.0)
        hard = hard[np.argsort(margin[hard], kind="stable")]
        H = len(hard)
        if H:
            res2 = _shared((H, 2))
            size2 = 20

            def pass2(i):
                if time.time() - t0 > TIME_LIMIT:
                    return
                j = hard[i * size2 : (i + 1) * size2]
                res2[i * size2 : i * size2 + len(j)] = dec.run(
                    s0[j], s1[j], beam=400, delta=16.0
                )

            _parallel(pass2, (H + size2 - 1) // size2)
            R = np.array(res2)
            ok = R.max(axis=1) > 0
            pred[hard[ok]] = R[ok, 1] > R[ok, 0]
        return pred[inv].astype(bool)

    return decode
