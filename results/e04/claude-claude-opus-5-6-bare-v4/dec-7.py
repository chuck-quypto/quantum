import time

import numpy as np
import stim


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


def solve():
    """Approximate maximum-likelihood decoder.

    Sums the probability of all low-weight error sets explaining a syndrome,
    per logical class: a table of all sets of weight <= 2 is combined with a
    search over the errors that can explain the first fired detector.
    """
    dem = _make_circuit().detector_error_model().flattened()
    n = dem.num_detectors
    assert n <= 63

    merged = {}
    for inst in dem:
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        dets, obs = set(), 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets ^= {t.val}
            elif t.is_logical_observable_id() and t.val == 0:
                obs ^= 1
        if not dets or p <= 0:
            continue
        key = (tuple(sorted(dets)), obs)
        old = merged.get(key, 0.0)
        merged[key] = old * (1 - p) + p * (1 - old)

    errors = list(merged.items())
    m = len(errors)
    H = np.zeros((n, m), dtype=np.uint8)
    for j, ((dets, _), _) in enumerate(errors):
        H[list(dets), j] = 1
    probs = np.array([p for _, p in errors], dtype=np.float64)
    e_obs = np.array([k[1] for k, _ in errors], dtype=np.int64)
    odds = probs / (1 - probs)

    # Low bits go to detectors with few incident errors (smaller branching).
    order = np.argsort(H.sum(axis=1), kind="stable")

    def pack(bits):
        out = np.zeros(bits.shape[0], dtype=np.uint64)
        for pos, d in enumerate(order):
            out |= bits[:, d].astype(np.uint64) << np.uint64(pos)
        return out

    e_syn = pack(H.T.astype(bool))

    # Padded lists of errors incident to each detector position.
    maxdeg = int(H.sum(axis=1).max())
    adj_s = np.zeros((n, maxdeg), dtype=np.uint64)
    adj_p = np.zeros((n, maxdeg), dtype=np.float64)
    adj_o = np.zeros((n, maxdeg), dtype=np.int64)
    for pos, d in enumerate(order):
        js = np.flatnonzero(H[d])
        adj_s[pos, : len(js)] = e_syn[js]
        adj_p[pos, : len(js)] = odds[js]
        adj_o[pos, : len(js)] = e_obs[js]

    # Table of all error sets of weight 0, 1 and 2.
    a, b = np.triu_indices(m, 1)
    all_s = np.concatenate([np.zeros(1, np.uint64), e_syn, e_syn[a] ^ e_syn[b]])
    all_p = np.concatenate([np.ones(1), odds, odds[a] * odds[b]])
    all_o = np.concatenate([np.zeros(1, np.int64), e_obs, e_obs[a] ^ e_obs[b]])
    keys, inv = np.unique(all_s, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    K = len(keys)
    V = np.bincount(inv * 2 + all_o, weights=all_p, minlength=2 * K).reshape(K, 2)

    mult = np.uint64(0x9E3779B97F4A7C15)
    shift = np.uint64(40)
    filt = np.zeros(1 << 24, dtype=bool)
    filt[((keys * mult) >> shift).astype(np.int64)] = True
    one = np.uint64(1)

    def lookup(s, p, o):
        hit = np.flatnonzero(filt[((s * mult) >> shift).astype(np.int64)])
        if len(hit) == 0:
            return np.zeros(2)
        s, p, o = s[hit], p[hit], o[hit]
        idx = np.minimum(np.searchsorted(keys, s), K - 1)
        ok = keys[idx] == s
        idx, p, o = idx[ok], p[ok], o[ok]
        return np.array([(p * V[idx, o]).sum(), (p * V[idx, 1 - o]).sum()])

    def score(syndrome, depth):
        s = np.array([syndrome], dtype=np.uint64)
        p = np.ones(1)
        o = np.zeros(1, dtype=np.int64)
        total = np.zeros(2)
        for _ in range(depth):
            done = s == 0
            if done.any():
                total += lookup(s[done], p[done], o[done])
                live = ~done
                s, p, o = s[live], p[live], o[live]
            if len(s) == 0:
                return total
            low = s & (~s + one)
            pos = np.frexp(low.astype(np.float64))[1] - 1
            ns = (s[:, None] ^ adj_s[pos]).ravel()
            np_ = (p[:, None] * adj_p[pos]).ravel()
            no = (o[:, None] ^ adj_o[pos]).ravel()
            keep = np_ > 0
            s, p, o = ns[keep], np_[keep], no[keep]
        return total + lookup(s, p, o)

    fallback_cache = []

    def fallback(bits):
        if not fallback_cache:
            from ldpc import BpOsdDecoder
            from scipy.sparse import csr_matrix

            fallback_cache.append(
                BpOsdDecoder(
                    csr_matrix(H),
                    error_channel=[float(x) for x in probs],
                    max_iter=30,
                    bp_method="product_sum",
                    osd_method="osd_cs",
                    osd_order=10,
                )
            )
        corr = np.asarray(fallback_cache[0].decode(bits.astype(np.uint8)))
        return bool(int(corr.astype(np.int64) @ e_obs) & 1)

    def decode(dets):
        start = time.time()
        dets = np.asarray(dets, dtype=bool)
        if dets.shape[0] == 0:
            return np.zeros(0, dtype=bool)
        uniq, first, inverse = np.unique(
            pack(dets), return_index=True, return_inverse=True
        )
        inverse = np.asarray(inverse).reshape(-1)
        pred = np.zeros(len(uniq), dtype=bool)
        unresolved = []
        for i, s in enumerate(uniq):
            elapsed = time.time() - start
            depth = 2 if elapsed < 110 else (1 if elapsed < 140 else 0)
            t = score(s, depth)
            if t[0] + t[1] > 0:
                pred[i] = t[1] > t[0]
            else:
                unresolved.append(i)
        for i in unresolved:
            if time.time() - start < 170:
                t = score(uniq[i], 3)
                if t[0] + t[1] > 0:
                    pred[i] = t[1] > t[0]
                    continue
            if time.time() - start < 220:
                try:
                    pred[i] = fallback(dets[first[i]])
                except Exception:
                    pred[i] = False
        return pred[inverse]

    return decode
