import time
import numpy as np
import stim


def _circuit():
    return stim.Circuit.generated(
        "color_code:memory_xyz",
        distance=5,
        rounds=2,
        after_clifford_depolarization=0.003,
        before_round_data_depolarization=0.003,
        before_measure_flip_probability=0.003,
        after_reset_flip_probability=0.003,
    )


def _mechanisms(c):
    """Return (keys, probs): key = detector bitmask | obs0 << num_detectors."""
    nd = c.num_detectors
    dem = c.detector_error_model().flattened()
    merged = {}
    for inst in dem:
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        key = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                key ^= 1 << t.val
            elif t.is_logical_observable_id():
                if t.val == 0:
                    key ^= 1 << nd
        if key == 0:
            continue
        if key in merged:
            q = merged[key]
            merged[key] = q * (1 - p) + p * (1 - q)
        else:
            merged[key] = p
    keys = np.array(list(merged.keys()), dtype=np.int64)
    probs = np.array([merged[k] for k in merged], dtype=np.float64)
    return keys, probs


def _pack(dets, nd):
    dets = np.asarray(dets).astype(bool)
    out = np.zeros(dets.shape[0], dtype=np.int64)
    for i in range(nd):
        out |= dets[:, i].astype(np.int64) << i
    return out


def solve():
    c = _circuit()
    nd = c.num_detectors
    keys, probs = _mechanisms(c)
    obs_bit = np.int64(1) << nd
    syn_mask = obs_bit - 1

    if nd <= 20:
        # Exact maximum-likelihood decoding: full joint distribution of
        # (syndrome, observable) under the detector error model.
        size = 1 << (nd + 1)
        P = np.zeros(size, dtype=np.float64)
        P[0] = 1.0
        idx = np.arange(size, dtype=np.int64)
        for k, p in zip(keys, probs):
            P = (1.0 - p) * P + p * P[idx ^ k]
        table = P[size // 2:] > P[: size // 2]

        def decoder(dets):
            s = _pack(dets, nd)
            return table[s]

        return decoder

    # Fallback for larger detector counts: approximate ML using tables of
    # low-weight error combinations.
    w = probs / (1.0 - probs)
    n = len(keys)
    iu, ju = np.triu_indices(n, 1)
    all_keys = np.concatenate([np.zeros(1, dtype=np.int64), keys, keys[iu] ^ keys[ju]])
    all_w = np.concatenate([np.ones(1), w, w[iu] * w[ju]])
    syn = all_keys & syn_mask
    ob = (all_keys >> nd) & 1
    us, inv = np.unique(syn, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    W = np.bincount(inv * 2 + ob, weights=all_w, minlength=2 * len(us)).reshape(-1, 2)

    k_syn = keys & syn_mask
    k_obs = ((keys >> nd) & 1).astype(bool)

    def lookup(q):
        pos = np.searchsorted(us, q)
        pos = np.minimum(pos, len(us) - 1)
        found = us[pos] == q
        return W[pos] * found[..., None]

    def decoder(dets):
        t0 = time.time()
        s = _pack(dets, nd)
        uniq, inv_s = np.unique(s, return_inverse=True)
        inv_s = np.asarray(inv_s).reshape(-1)
        score = lookup(uniq)

        # Tier 2: one extra mechanism combined with the weight<=2 table.
        un = np.nonzero(score.sum(axis=1) == 0)[0]
        chunk = max(1, 2_000_000 // max(n, 1))
        for a in range(0, len(un), chunk):
            ids = un[a:a + chunk]
            q = uniq[ids][:, None] ^ k_syn[None, :]
            L = lookup(q)  # (R, n, 2)
            L0 = np.where(k_obs[None, :], L[..., 1], L[..., 0])
            L1 = np.where(k_obs[None, :], L[..., 0], L[..., 1])
            score[ids, 0] = L0 @ w
            score[ids, 1] = L1 @ w

        # Tier 3: weight<=2 table convolved with itself (time-budgeted).
        un = np.nonzero(score.sum(axis=1) == 0)[0]
        m = len(us)
        chunk = max(1, 2_000_000 // max(m, 1))
        for a in range(0, len(un), chunk):
            if time.time() - t0 > 35:
                break
            ids = un[a:a + chunk]
            q = uniq[ids][:, None] ^ us[None, :]
            L = lookup(q)  # (R, m, 2)
            score[ids, 0] = L[..., 0] @ W[:, 0] + L[..., 1] @ W[:, 1]
            score[ids, 1] = L[..., 1] @ W[:, 0] + L[..., 0] @ W[:, 1]

        pred = score[:, 1] > score[:, 0]
        return pred[inv_s]

    return decoder
