import numpy as np
import stim
import scipy.sparse as sp


def _build_circuit():
    return stim.Circuit.generated(
        "color_code:memory_xyz",
        distance=5,
        rounds=5,
        after_clifford_depolarization=0.002,
        before_round_data_depolarization=0.002,
        before_measure_flip_probability=0.002,
        after_reset_flip_probability=0.002,
    )


def _dem_to_matrices(dem):
    num_dets = dem.num_detectors
    merged = {}
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        dets = set()
        obs = set()
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets ^= {t.val}
            elif t.is_logical_observable_id():
                obs ^= {t.val}
        if not dets and not obs:
            continue
        key = (tuple(sorted(dets)), 0 in obs)
        q = merged.get(key, 0.0)
        merged[key] = q * (1 - p) + p * (1 - q)

    keys = [k for k in merged if len(k[0]) > 0]
    n = len(keys)
    rows, cols = [], []
    obs_vec = np.zeros(n, dtype=np.uint8)
    priors = np.zeros(n, dtype=float)
    for j, k in enumerate(keys):
        for d in k[0]:
            rows.append(d)
            cols.append(j)
        obs_vec[j] = 1 if k[1] else 0
        priors[j] = min(max(merged[k], 1e-12), 0.49)
    H = sp.csr_matrix(
        (np.ones(len(rows), dtype=np.uint8), (rows, cols)),
        shape=(num_dets, n),
        dtype=np.uint8,
    )
    return H, obs_vec, priors


def _make_bposd(H, priors):
    try:
        from ldpc import BpOsdDecoder  # ldpc v2

        return BpOsdDecoder(
            H,
            error_channel=list(priors),
            max_iter=40,
            bp_method="product_sum",
            osd_method="osd_cs",
            osd_order=20,
        )
    except ImportError:
        from ldpc import bposd_decoder  # ldpc v1

        return bposd_decoder(
            H,
            channel_probs=list(priors),
            max_iter=40,
            bp_method="product_sum",
            osd_method="osd_cs",
            osd_order=20,
        )


def solve():
    circuit = _build_circuit()
    dem = circuit.detector_error_model(decompose_errors=False)
    H, obs_vec, priors = _dem_to_matrices(dem)
    bposd = _make_bposd(H, priors)
    obs_idx = np.flatnonzero(obs_vec)
    cache = {}

    def decoder(dets):
        dets = np.asarray(dets).astype(np.uint8)
        if dets.ndim == 1:
            dets = dets.reshape(1, -1)
        shots = dets.shape[0]
        out = np.zeros(shots, dtype=bool)
        if shots == 0:
            return out
        uniq, inverse = np.unique(dets, axis=0, return_inverse=True)
        inverse = np.asarray(inverse).reshape(-1)
        preds = np.zeros(uniq.shape[0], dtype=bool)
        for i in range(uniq.shape[0]):
            s = np.ascontiguousarray(uniq[i])
            if not s.any():
                continue
            key = s.tobytes()
            r = cache.get(key)
            if r is None:
                corr = np.asarray(bposd.decode(s))
                r = bool(int(corr[obs_idx].sum()) & 1)
                cache[key] = r
            preds[i] = r
        out[:] = preds[inverse]
        return out

    return decoder
