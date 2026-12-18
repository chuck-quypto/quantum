import math
import multiprocessing as mp

import numpy as np
import pymatching
import stim

_M = None
_SHOTS = None


def _worker(rng):
    a, b = rng
    pred = _M.decode_batch(_SHOTS[a:b], bit_packed_shots=True)
    return np.ascontiguousarray(pred[:, 0]).astype(np.uint8)


def _wht_inplace(arr, nbits):
    """Unnormalized Walsh-Hadamard transform of a flat float64 array, in place."""
    low = min(6, nbits)
    H = np.array([[1.0]])
    H2 = np.array([[1.0, 1.0], [1.0, -1.0]])
    for _ in range(low):
        H = np.kron(H, H2)
    v = arr.reshape(-1, 1 << low)
    step = 1 << 16
    for i in range(0, v.shape[0], step):
        v[i:i + step] = v[i:i + step] @ H
    for h in range(low, nbits):
        a = arr.reshape(-1, 2, 1 << h)
        x = a[:, 0, :]
        y = a[:, 1, :]
        t = x - y
        x += y
        y[:] = t
        del t
    return arr


def solve():
    global _M, _SHOTS
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.004,
        before_round_data_depolarization=0.004,
        before_measure_flip_probability=0.004,
        after_reset_flip_probability=0.004,
    )
    m = pymatching.Matching.from_detector_error_model(
        c.detector_error_model(decompose_errors=True)
    )
    dem = c.detector_error_model().flattened()
    nd = c.num_detectors
    nbits = nd + 1  # observable 0 stored in bit nd
    N = 1 << nbits

    # g[mask] = sum of log(1-2p) over mechanisms with that mask
    g = np.zeros(N, dtype=np.float64)
    S = 0.0
    for inst in dem:
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        mask = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                mask ^= 1 << t.val
            elif t.is_logical_observable_id():
                if t.val == 0:
                    mask ^= 1 << nd
        if mask == 0:
            continue
        L = math.log(1.0 - 2.0 * p)
        g[mask] += L
        S += L

    # Fourier transform of the distribution: F[k] = exp((S - WHT(g)[k]) / 2)
    _wht_inplace(g, nbits)
    g *= -0.5
    g += 0.5 * S
    np.exp(g, out=g)
    _wht_inplace(g, nbits)
    g /= N
    P = g.reshape(2, 1 << nd)  # P[obs, syndrome]
    P0 = P[0]
    P1 = P[1]

    lo = np.minimum(P0, P1)
    diff = np.abs(P0 - P1)
    base = float(lo.sum())
    order = np.argsort(diff)
    cs = np.cumsum(diff[order])
    del diff
    tol = 1e-9 * max(base, 1e-300)
    nskip = int(np.searchsorted(cs, tol, side="right"))
    del cs
    skipped = order[:nskip]
    sel = order[nskip:]
    del order

    total = float(lo[skipped].sum())
    del lo

    n = sel.shape[0]
    if n > 0:
        nbytes = (nd + 7) // 8
        idx = sel.astype("<u4")
        shots = np.ascontiguousarray(idx.view(np.uint8).reshape(-1, 4)[:, :nbytes])
        del idx
        _M = m
        _SHOTS = shots
        nchunks = max(1, min(64, n // 50000))
        bounds = np.linspace(0, n, nchunks + 1).astype(np.int64)
        ranges = [(int(bounds[i]), int(bounds[i + 1])) for i in range(nchunks)]
        preds = None
        if nchunks > 1:
            try:
                ctx = mp.get_context("fork")
                with ctx.Pool(4) as pool:
                    preds = pool.map(_worker, ranges, chunksize=1)
            except Exception:
                preds = None
        if preds is None:
            preds = [_worker(r) for r in ranges]
        pred = np.concatenate(preds)
        wrong = np.where(pred == 0, P1[sel], P0[sel])
        total += float(wrong.sum())
        _SHOTS = None
        _M = None

    return float(total)


if __name__ == "__main__":
    print(solve())
