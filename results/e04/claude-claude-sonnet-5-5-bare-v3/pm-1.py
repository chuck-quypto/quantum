import numpy as np
import stim
import pymatching
import multiprocessing as mp

_STATE = {}


def _wht(x):
    n = x.shape[0]
    h = 1
    while h < n:
        v = x.reshape(-1, 2, h)
        a = v[:, 0, :]
        b = v[:, 1, :]
        t = a - b
        a += b
        b[...] = t
        h *= 2
    return x


def _build_circuit():
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.004,
        before_round_data_depolarization=0.004,
        before_measure_flip_probability=0.004,
        after_reset_flip_probability=0.004,
    )


def _worker(rng):
    start, end = rng
    P0 = _STATE["P0"]
    P1 = _STATE["P1"]
    nd = _STATE["nd"]
    c = _build_circuit()
    m = pymatching.Matching.from_detector_error_model(
        c.detector_error_model(decompose_errors=True)
    )
    p0 = P0[start:end]
    p1 = P1[start:end]
    sel = np.nonzero((p0 + p1) > 1e-15)[0]
    if sel.size == 0:
        return 0.0
    synd = (sel + start).astype(np.uint64)
    nbytes = (nd + 7) // 8
    as_bytes = synd.astype("<u8").view(np.uint8).reshape(-1, 8)[:, :nbytes]
    shots = np.ascontiguousarray(as_bytes)
    pred = m.decode_batch(shots, bit_packed_shots=True, bit_packed_predictions=True)
    pred = (np.asarray(pred).reshape(sel.size, -1)[:, 0] & 1).astype(bool)
    fail = np.where(pred, p0[sel], p1[sel])
    return float(fail.sum())


def solve():
    c = _build_circuit()
    dem = c.detector_error_model()
    nd = dem.num_detectors
    nbits = nd + 1  # observable 0 stored at bit nd
    N = 1 << nbits

    masks = {}
    for ins in dem.flattened():
        if ins.type != "error":
            continue
        p = ins.args_copy()[0]
        e = 0
        for t in ins.targets_copy():
            if t.is_relative_detector_id():
                e ^= 1 << t.val
            elif t.is_logical_observable_id():
                if t.val == 0:
                    e ^= 1 << nd
        w = float(np.log1p(-2.0 * p))
        masks[e] = masks.get(e, 0.0) + w

    h = np.zeros(N, dtype=np.float64)
    W = 0.0
    for e, w in masks.items():
        h[e] += w
        W += w

    _wht(h)
    # log F(s) = (W - H^(s)) / 2
    np.subtract(W, h, out=h)
    h *= 0.5
    np.exp(h, out=h)
    _wht(h)
    h /= N

    half = 1 << nd
    _STATE["P0"] = h[:half]
    _STATE["P1"] = h[half:]
    _STATE["nd"] = nd

    chunk = 1 << 20
    ranges = [(s, min(s + chunk, half)) for s in range(0, half, chunk)]
    ctx = mp.get_context("fork")
    with ctx.Pool(4) as pool:
        results = pool.map(_worker, ranges)
    return float(sum(results))


if __name__ == "__main__":
    print(solve())
