import numpy as np
import stim
import scipy.sparse as sp
import multiprocessing as mp

_STATE = {}


def _build(c):
    dem = c.detector_error_model(decompose_errors=False)
    cols = []
    probs = []
    obs = []
    for ins in dem.flattened():
        if ins.type != "error":
            continue
        p = ins.args_copy()[0]
        dets = []
        o = 0
        for t in ins.targets_copy():
            if t.is_relative_detector_id():
                dets.append(t.val)
            elif t.is_logical_observable_id() and t.val == 0:
                o ^= 1
        if not dets and not o:
            continue
        cols.append(dets)
        probs.append(p)
        obs.append(o)
    nd = dem.num_detectors
    rows, cidx = [], []
    for j, d in enumerate(cols):
        for r in d:
            rows.append(r)
            cidx.append(j)
    H = sp.csr_matrix((np.ones(len(rows), dtype=np.uint8), (rows, cidx)),
                      shape=(nd, len(cols)))
    return H, np.array(probs), np.array(obs, dtype=np.uint8)


def _make_decoder():
    H = _STATE["H"]
    probs = _STATE["p"]
    try:
        from ldpc import BpOsdDecoder
        return BpOsdDecoder(H, error_channel=list(probs), max_iter=40,
                            bp_method="product_sum", osd_method="osd_cs",
                            osd_order=5)
    except Exception:
        from ldpc import bposd_decoder
        return bposd_decoder(H, channel_probs=list(probs), max_iter=40,
                             bp_method="product_sum", osd_method="osd_cs",
                             osd_order=5)


def _work(chunk):
    dec = _STATE.get("dec")
    if dec is None:
        dec = _make_decoder()
        _STATE["dec"] = dec
    obs = _STATE["obs"]
    out = np.zeros(len(chunk), dtype=np.uint8)
    for i, s in enumerate(chunk):
        e = np.asarray(dec.decode(s.astype(np.uint8))).astype(np.uint8)
        out[i] = int(np.dot(e, obs) & 1)
    return out


def solve():
    c = stim.Circuit.generated(
        "color_code:memory_xyz", distance=5, rounds=5,
        after_clifford_depolarization=0.002,
        before_round_data_depolarization=0.002,
        before_measure_flip_probability=0.002,
        after_reset_flip_probability=0.002)
    H, p, obs = _build(c)
    _STATE["H"] = H
    _STATE["p"] = p
    _STATE["obs"] = obs
    _STATE["dec"] = None

    def decoder(dets):
        dets = np.asarray(dets).astype(np.uint8)
        n = dets.shape[0]
        result = np.zeros(n, dtype=bool)
        nz = dets.any(axis=1)
        if not nz.any():
            return result
        uniq, inv = np.unique(dets[nz], axis=0, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        k = len(uniq)
        nchunks = min(k, 64)
        chunks = np.array_split(np.arange(k), nchunks)
        arrs = [uniq[ix] for ix in chunks]
        try:
            ctx = mp.get_context("fork")
            with ctx.Pool(4) as pool:
                res = pool.map(_work, arrs)
        except Exception:
            _STATE["dec"] = None
            res = [_work(a) for a in arrs]
        pred = np.concatenate(res).astype(bool)
        result[nz] = pred[inv]
        return result

    return decoder
