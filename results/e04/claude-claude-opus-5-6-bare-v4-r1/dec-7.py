import time

import numpy as np
import stim


def solve():
    circuit = stim.Circuit.generated(
        "color_code:memory_xyz",
        distance=5,
        rounds=5,
        after_clifford_depolarization=0.002,
        before_round_data_depolarization=0.002,
        before_measure_flip_probability=0.002,
        after_reset_flip_probability=0.002,
    )
    dem = circuit.detector_error_model(decompose_errors=False).flattened()
    nd = circuit.num_detectors
    assert nd <= 63

    # Collect error mechanisms (merged by symptom).
    mech = {}
    for inst in dem:
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        dets, ob = set(), 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets ^= {t.val}
            elif t.is_logical_observable_id() and t.val == 0:
                ob ^= 1
        if not dets:
            continue
        key = (tuple(sorted(dets)), ob)
        q = mech.get(key, 0.0)
        mech[key] = q * (1 - p) + p * (1 - q)

    # Relabel detectors so that low bits have few incident mechanisms.
    degree = np.zeros(nd, dtype=np.int64)
    for dets, _ in mech:
        for d in dets:
            degree[d] += 1
    pos = np.empty(nd, dtype=np.int64)
    pos[np.argsort(degree, kind="stable")] = np.arange(nd)
    bitval = np.array([1 << int(b) for b in pos], dtype=np.uint64)

    K = np.array(
        [sum(1 << int(pos[d]) for d in dets) for dets, _ in mech], dtype=np.uint64
    )
    O = np.array([ob for _, ob in mech], dtype=np.int64)
    P = np.array(list(mech.values()), dtype=np.float64)
    W = P / (1 - P)
    M = len(K)

    # Table of total weight of all error sets of size <= 2, by (syndrome, obs).
    i, j = np.triu_indices(M, 1)
    keys = np.concatenate([np.zeros(1, dtype=np.uint64), K, K[i] ^ K[j]])
    obs = np.concatenate([np.zeros(1, dtype=np.int64), O, O[i] ^ O[j]])
    wts = np.concatenate([np.ones(1), W, W[i] * W[j]])
    TK, inv = np.unique(keys, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    TV = np.bincount(
        inv * 2 + obs, weights=wts, minlength=2 * len(TK)
    ).reshape(-1, 2)
    del i, j, keys, obs, wts, inv

    # Bitmap prefilter to avoid most binary searches.
    MULT = np.uint64(0x9E3779B97F4A7C15)
    SHIFT = np.uint64(40)
    bitmap = np.zeros(1 << 24, dtype=bool)
    bitmap[((TK * MULT) >> SHIFT).astype(np.int64)] = True

    # Mechanisms incident to each (relabelled) detector.
    incident = []
    for b in range(nd):
        e = np.nonzero((K >> np.uint64(b)) & np.uint64(1))[0]
        incident.append((K[e], W[e] * (O[e] == 0), W[e] * (O[e] == 1)))

    one = np.uint64(1)

    def lookup(s):
        out = np.zeros((len(s), 2))
        cand = np.nonzero(bitmap[((s * MULT) >> SHIFT).astype(np.int64)])[0]
        if len(cand):
            q = s[cand]
            ix = np.minimum(np.searchsorted(TK, q), len(TK) - 1)
            ok = TK[ix] == q
            out[cand[ok]] = TV[ix[ok]]
        return out

    def coset_weights(s, k):
        """Approximate total weight of error sets of size <= k, per obs value."""
        if k <= 2:
            return lookup(s)
        out = np.zeros((len(s), 2))
        zero = s == 0
        if zero.any():
            out[zero] = lookup(s[zero])
        nz = np.nonzero(~zero)[0]
        if len(nz) == 0:
            return out
        sn = s[nz]
        low = sn & (~sn + one)
        anchor = np.frexp(low.astype(np.float64))[1] - 1
        order = np.argsort(anchor, kind="stable")
        sorted_anchor = anchor[order]
        cuts = np.nonzero(np.diff(sorted_anchor))[0] + 1
        for grp in np.split(order, cuts):
            ek, w0, w1 = incident[int(anchor[grp[0]])]
            if len(ek) == 0:
                continue
            for a in range(0, len(grp), 4000):
                rows = nz[grp[a:a + 4000]]
                r = (s[rows][:, None] ^ ek[None, :]).ravel()
                sub = coset_weights(r, k - 1).reshape(len(rows), len(ek), 2)
                s0, s1 = sub[:, :, 0], sub[:, :, 1]
                out[rows, 0] = s0 @ w0 + s1 @ w1
                out[rows, 1] = s1 @ w0 + s0 @ w1
        return out

    def ambiguity(v):
        hi, lo = v.max(axis=1), v.min(axis=1)
        return np.where(hi > 0, lo / np.where(hi > 0, hi, 1.0), 2.0)

    def decode(dets):
        start = time.time()
        dets = np.asarray(dets, dtype=bool)
        if len(dets) == 0:
            return np.zeros(0, dtype=bool)
        s = dets.astype(np.uint64) @ bitval
        uniq, inverse = np.unique(s, return_inverse=True)
        inverse = np.asarray(inverse).reshape(-1)

        val = coset_weights(uniq, 3)

        # Refine with larger error sets, most ambiguous syndromes first.
        for k, batch, threshold, deadline in (
            (4, 200, 0.0, 90.0),
            (5, 10, 0.05, 150.0),
        ):
            amb = ambiguity(val)
            todo = np.argsort(-amb, kind="stable")
            todo = todo[amb[todo] >= threshold]
            for a in range(0, len(todo), batch):
                if time.time() - start > deadline:
                    break
                rows = todo[a:a + batch]
                val[rows] = coset_weights(uniq[rows], k)

        pred = val[:, 1] > val[:, 0]
        return pred[inverse]

    return decode
