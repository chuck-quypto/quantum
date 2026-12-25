# NOTE: written without the ability to run anything -- this file is untested, and
# I cannot confirm it reaches the 0.0015 logical error rate target or how fast
# ldpc runs on this model (the time budget is wall-clock gated to adapt to that).
#
# Approach: class-forced BP+OSD ensemble.
#   * Build the (non-decomposed) detector error model, merge identical mechanisms.
#   * Append the observable as an extra parity check, and for each syndrome decode
#     twice (observable forced to 0 and forced to 1) to get a low-weight error in
#     each logical class.
#   * Every distinct valid error found contributes its probability to its class;
#     the class with the larger accumulated probability wins.
#   * Remaining time is spent on the most ambiguous syndromes (smallest log-
#     likelihood gap) using stronger OSD and randomly perturbed priors.
import math
import time
import queue
import multiprocessing as mp

import numpy as np
import scipy.sparse as sp
import stim

_T0 = time.time()
_G = {}

_NPROC = 4
_ALPHA = 2.0
_MAXR = 40
_GAPCAP = 30.0


def _build_circuit():
    return stim.Circuit.generated(
        "color_code:memory_xyz",
        distance=7,
        rounds=7,
        after_clifford_depolarization=0.0015,
        before_round_data_depolarization=0.0015,
        before_measure_flip_probability=0.0015,
        after_reset_flip_probability=0.0015,
    )


def _build_model():
    c = _build_circuit()
    dem = c.detector_error_model()
    nd = dem.num_detectors
    merged = {}
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = float(inst.args_copy()[0])
        dets = set()
        ob = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets ^= {int(t.val)}
            elif t.is_logical_observable_id():
                if int(t.val) == 0:
                    ob ^= 1
        if not dets:
            continue
        key = (tuple(sorted(dets)), ob)
        q = merged.get(key, 0.0)
        merged[key] = q * (1.0 - p) + p * (1.0 - q)
    keys = sorted(merged.keys())
    n = len(keys)
    rows = []
    cols = []
    L = np.zeros(n, dtype=np.uint8)
    probs = np.zeros(n, dtype=np.float64)
    for j, k in enumerate(keys):
        for d in k[0]:
            rows.append(d)
            cols.append(j)
        L[j] = k[1]
        probs[j] = merged[k]
    probs = np.clip(probs, 1e-9, 0.45)
    rows = np.array(rows, dtype=np.int64)
    cols = np.array(cols, dtype=np.int64)
    H = sp.csr_matrix(
        (np.ones(len(rows), dtype=np.int32), (rows, cols)), shape=(nd, n)
    )
    lcols = np.flatnonzero(L)
    Lrow = sp.csr_matrix(
        (np.ones(len(lcols), dtype=np.uint8), (np.zeros(len(lcols), dtype=np.int64), lcols)),
        shape=(1, n),
    )
    Haug = sp.vstack([H.astype(np.uint8), Lrow]).tocsr().astype(np.uint8)
    weights = np.log((1.0 - probs) / probs)
    return {
        "H": H,
        "Haug": Haug,
        "L": L.astype(np.int64),
        "probs": probs,
        "weights": weights,
        "nd": nd,
        "n": n,
    }


def _cfg(k):
    if k == 0:
        return dict(bp="ms", sf=0.8, it=30, osd="osd_e", order=6, sigma=0.0, seed=0)
    if k == 1:
        return dict(bp="ms", sf=0.625, it=60, osd="osd_cs", order=10, sigma=0.0, seed=0)
    if k == 2:
        return dict(bp="ps", sf=1.0, it=30, osd="osd_cs", order=10, sigma=0.6, seed=2)
    rng = np.random.RandomState(1000 + k)
    sf = float(rng.uniform(0.6, 1.0))
    it = int(rng.choice([8, 16, 32, 64]))
    sigma = float(rng.uniform(0.6, 1.2))
    return dict(bp="ms", sf=sf, it=it, osd="osd_cs", order=10, sigma=sigma, seed=1000 + k)


def _make_decoder(Haug, p, cfg):
    plist = [float(v) for v in p]
    try:
        from ldpc import BpOsdDecoder

        return BpOsdDecoder(
            Haug,
            error_channel=plist,
            max_iter=int(cfg["it"]),
            bp_method=cfg["bp"],
            ms_scaling_factor=float(cfg["sf"]),
            osd_method=cfg["osd"],
            osd_order=int(cfg["order"]),
        )
    except Exception:
        from ldpc import bposd_decoder

        return bposd_decoder(
            Haug,
            channel_probs=plist,
            max_iter=int(cfg["it"]),
            bp_method=cfg["bp"],
            ms_scaling_factor=float(cfg["sf"]),
            osd_method=cfg["osd"],
            osd_order=int(cfg["order"]),
        )


def _init(model):
    _G["model"] = model
    _G["decs"] = {}


def _get_dec(k):
    decs = _G["decs"]
    if k in decs:
        return decs[k]
    m = _G["model"]
    cfg = _cfg(k)
    p = m["probs"]
    if cfg["sigma"] > 0:
        rng = np.random.RandomState(cfg["seed"])
        lo = np.log(p / (1.0 - p)) + cfg["sigma"] * rng.randn(len(p))
        p = 1.0 / (1.0 + np.exp(-lo))
        p = np.clip(p, 1e-7, 0.4)
    try:
        dec = _make_decoder(m["Haug"], p, cfg)
    except Exception:
        dec = None
    decs[k] = dec
    return dec


def _decode_shot(k, synd):
    m = _G["model"]
    out = []
    dec = _get_dec(k)
    if dec is None:
        return out
    nd = m["nd"]
    H = m["H"]
    L = m["L"]
    weights = m["weights"]
    for b in (0, 1):
        try:
            s = np.zeros(nd + 1, dtype=np.uint8)
            s[:nd] = synd
            s[nd] = b
            x = np.asarray(dec.decode(s)).astype(np.int32).reshape(-1)
            if x.shape[0] != m["n"]:
                continue
            chk = (H.dot(x) & 1).astype(np.uint8)
            if not np.array_equal(chk, synd):
                continue
            nz = np.flatnonzero(x)
            cls = int(L[nz].sum() & 1)
            w = float(weights[nz].sum())
            out.append((nz.astype(np.int32).tobytes(), cls, w))
        except Exception:
            continue
    return out


def _task(deadline, idxs, cfgs, packed):
    nd = _G["model"]["nd"]
    res = []
    for j in range(len(idxs)):
        if time.time() > deadline:
            break
        synd = np.unpackbits(np.asarray(packed[j], dtype=np.uint8))[:nd].astype(np.uint8)
        k = int(cfgs[j])
        res.append((int(idxs[j]), k, _decode_shot(k, synd)))
    return res


def _worker(model, tq, rq):
    _init(model)
    while True:
        try:
            t = tq.get()
        except Exception:
            break
        if t is None:
            break
        try:
            r = _task(t[1], t[2], t[3], t[4])
        except Exception:
            r = []
        try:
            rq.put((t[0], r))
        except Exception:
            pass


class _Pool:
    def __init__(self, model, nproc):
        self.serial = False
        self.tag = 0
        self.procs = []
        try:
            ctx = mp.get_context("fork")
            self.tq = ctx.Queue()
            self.rq = ctx.Queue()
            self.procs = [
                ctx.Process(target=_worker, args=(model, self.tq, self.rq), daemon=True)
                for _ in range(nproc)
            ]
            for p in self.procs:
                p.start()
        except Exception:
            for p in self.procs:
                try:
                    p.terminate()
                except Exception:
                    pass
            self.procs = []
            self.serial = True
            _init(model)

    def run(self, tasks, deadline):
        out = []
        if self.serial:
            for t in tasks:
                if time.time() > deadline:
                    break
                try:
                    out.extend(_task(deadline, t[0], t[1], t[2]))
                except Exception:
                    pass
            return out
        self.tag += 1
        for t in tasks:
            self.tq.put((self.tag, deadline, t[0], t[1], t[2]))
        pending = len(tasks)
        last = time.time()
        while pending > 0:
            try:
                tag, r = self.rq.get(timeout=2.0)
            except queue.Empty:
                now = time.time()
                alive = sum(1 for p in self.procs if p.is_alive())
                if alive == 0 or now > deadline + 30:
                    break
                if alive < len(self.procs) and now - last > 90:
                    break
                continue
            except Exception:
                break
            last = time.time()
            out.extend(r)
            if tag == self.tag:
                pending -= 1
        return out

    def close(self):
        if self.serial:
            return
        try:
            for _ in self.procs:
                self.tq.put(None)
        except Exception:
            pass
        for p in self.procs:
            try:
                p.join(timeout=1.0)
            except Exception:
                pass
        for p in self.procs:
            try:
                if p.is_alive():
                    p.terminate()
            except Exception:
                pass


def _logadd(a, b):
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    m = a if a > b else b
    return m + math.log1p(math.exp(-abs(a - b)))


def solve():
    global _T0
    _T0 = time.time()
    model = _build_model()
    nd = model["nd"]

    def decoder(dets):
        call_start = time.time()
        dets = np.asarray(dets)
        if dets.ndim == 1:
            dets = dets.reshape(1, -1)
        dets = dets.astype(bool)
        nshots = dets.shape[0]
        if nshots == 0:
            return np.zeros(0, dtype=bool)
        if dets.shape[1] != nd:
            return np.zeros(nshots, dtype=bool)

        packed = np.packbits(dets, axis=1)
        uniq, inv = np.unique(packed, axis=0, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        U = uniq.shape[0]
        nontrivial = np.flatnonzero(uniq.any(axis=1))
        is_trivial = np.ones(U, dtype=bool)
        is_trivial[nontrivial] = False

        cands = [dict() for _ in range(U)]
        l0 = np.full(U, -np.inf)
        l1 = np.full(U, -np.inf)
        gap = np.zeros(U)
        effort = np.zeros(U, dtype=np.int64)
        for u in np.flatnonzero(is_trivial):
            l0[u] = 0.0
            gap[u] = _GAPCAP

        def recompute(u):
            a = -math.inf
            b = -math.inf
            for cls, w in cands[u].values():
                if cls:
                    b = _logadd(b, -w)
                else:
                    a = _logadd(a, -w)
            l0[u] = a
            l1[u] = b
            if a == -math.inf and b == -math.inf:
                gap[u] = 0.0
            elif a == -math.inf or b == -math.inf:
                gap[u] = _GAPCAP
            else:
                gap[u] = min(abs(a - b), _GAPCAP)

        def merge(results):
            touched = set()
            for idx, k, cl in results:
                d = cands[idx]
                for key, cls, w in cl:
                    if key not in d:
                        d[key] = (cls, w)
                if k > effort[idx]:
                    effort[idx] = k
                touched.add(idx)
            for idx in touched:
                recompute(idx)
            return len(touched)

        if len(nontrivial) == 0:
            return np.zeros(nshots, dtype=bool)

        # Time budgets (wall clock).
        refine_deadline = min(_T0 + 900.0, call_start + 0.022 * nshots + 2.0)
        hard_a = max(call_start + 60.0, min(_T0 + 1050.0, call_start + 1000.0))

        pool = _Pool(model, _NPROC)
        try:
            # Stage A: cheap class-forced decode of every distinct nontrivial syndrome.
            tasks = []
            CH = 40
            for i in range(0, len(nontrivial), CH):
                ids = nontrivial[i:i + CH]
                tasks.append(
                    (
                        [int(v) for v in ids],
                        [0] * len(ids),
                        uniq[ids],
                    )
                )
            merge(pool.run(tasks, hard_a))

            # Stage B: spend remaining time on the most ambiguous syndromes.
            B = 128
            while True:
                now = time.time()
                if now >= refine_deadline:
                    break
                pri = gap + _ALPHA * effort
                pri = np.where(is_trivial | (effort >= _MAXR), np.inf, pri)
                order = np.argsort(pri, kind="stable")[:B]
                order = order[np.isfinite(pri[order])]
                if len(order) == 0:
                    break
                tasks = []
                CH = 4
                for i in range(0, len(order), CH):
                    ids = order[i:i + CH]
                    tasks.append(
                        (
                            [int(v) for v in ids],
                            [int(effort[v]) + 1 for v in ids],
                            uniq[ids],
                        )
                    )
                t_b = time.time()
                done = merge(pool.run(tasks, refine_deadline))
                dt = time.time() - t_b
                if done == 0:
                    if time.time() >= refine_deadline:
                        break
                    # nothing came back although time remains: avoid spinning
                    effort[order] += 1
                    continue
                per = dt / max(done, 1)
                B = int(min(4000, max(32, 8.0 / max(per, 1e-4))))
        finally:
            pool.close()

        pred_u = l1 > l0
        return pred_u[inv].astype(bool)

    return decoder
