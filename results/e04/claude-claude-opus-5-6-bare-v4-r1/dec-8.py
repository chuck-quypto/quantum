import time

import numpy as np
import stim
from scipy.special import gammaln


def solve():
    t0 = time.time()
    circuit = stim.Circuit(CIRCUIT)
    nd = circuit.num_detectors
    nb = nd + 1  # detectors plus observable 0 as the top bit
    M = 1 << nb

    data = stim.read_shot_data_file(
        path=TRAIN_PATH, format="b8", num_detectors=nd, num_observables=1
    )
    data = np.asarray(data, dtype=bool)
    N = data.shape[0]
    weights = (1 << np.arange(nb)).astype(np.int64)
    counts = np.bincount(data.astype(np.int64) @ weights, minlength=M).astype(float)
    nhat = counts / N

    # Fast Walsh-Hadamard transform using two dense Hadamard factors.
    def hadamard(k):
        h = np.ones((1, 1))
        for _ in range(k):
            h = np.block([[h, h], [h, -h]])
        return h

    hi = nb // 2
    lo = nb - hi
    H_hi = hadamard(hi)
    H_lo = hadamard(lo)

    def wht(v):
        return (H_hi @ v.reshape(1 << hi, 1 << lo) @ H_lo).ravel()

    floor = 1e-9

    # Exact distribution over (detectors, observable) for independent
    # mechanisms, where p[e] is the probability of the flip mask e.
    def distribution(p):
        l = np.log1p(-2 * p)
        F = np.exp((l.sum() - wht(l)) / 2)
        P = wht(F) / M
        return np.maximum(P, 0) * (1 - floor * M) + floor

    def xor_conv(a, b):
        return wht(wht(a) * wht(b)) / M

    # Start from the mechanisms in the annotated circuit.
    p = np.zeros(M)
    base = np.zeros(M, dtype=bool)
    for inst in circuit.detector_error_model().flattened():
        if inst.type != "error":
            continue
        mask = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                mask ^= 1 << t.val
            elif t.is_logical_observable_id():
                mask ^= 1 << nd
        if mask:
            q = inst.args_copy()[0]
            p[mask] = p[mask] * (1 - q) + q * (1 - p[mask])
            base[mask] = True
    penalty = np.where(base, 0.0, 1.0 / N)

    def em(p, iterations, deadline):
        for _ in range(iterations):
            if time.time() - t0 > deadline:
                break
            P = distribution(p)
            C = xor_conv(nhat / P, P)
            new = p / (1 - 2 * p) * ((1 - p) * C - p)
            new = np.where(p > 0, new - penalty, 0.0)
            new = np.clip(new, 0.0, 0.45)
            new[base] = np.maximum(new[base], 1e-7)
            new[0] = 0.0
            p = new
        return p

    p = em(p, 100, 20)

    # Score every possible flip mask and add those the data demands.
    for _ in range(80):
        if time.time() - t0 > 50:
            break
        P = distribution(p)
        r = nhat / P
        C = xor_conv(r, P)
        info = xor_conv(r / P, P * P) - 2 * C + 1
        z = (C - 1) * np.sqrt(N) / np.sqrt(np.maximum(info, 1e-3))
        z[p > 0] = -np.inf
        z[0] = -np.inf
        top = np.argsort(z)[-4:]
        zmax = z[top[-1]]
        if zmax < 4.5:
            break
        chosen = [e for e in top if z[e] > max(4.5, 0.7 * zmax)]
        p[chosen] = 5e-5
        p = em(p, 15, 55)

    p = em(p, 300, 75)
    P = distribution(p)

    # Blend the model posterior with observed counts for each syndrome. The
    # prior strength is set by the beta-binomial marginal likelihood.
    half = 1 << nd
    q1 = np.clip(P[half:] / (P[:half] + P[half:]), 1e-6, 1 - 1e-6)
    n0 = counts[:half]
    n1 = counts[half:]
    seen = (n0 + n1) > 0
    a0, a1, qs = n0[seen], n1[seen], q1[seen]
    best_ll, best_a = -np.inf, 1e6
    for a in np.logspace(0, 6, 40):
        ll = np.sum(
            gammaln(a) - gammaln(a + a0 + a1)
            + gammaln(a * qs + a1) - gammaln(a * qs)
            + gammaln(a * (1 - qs) + a0) - gammaln(a * (1 - qs))
        )
        if ll > best_ll:
            best_ll, best_a = ll, a
    posterior = (n1 + best_a * q1) / (n0 + n1 + best_a)
    table = posterior > 0.5
    det_weights = (1 << np.arange(nd)).astype(np.int64)

    def decode(dets):
        dets = np.asarray(dets, dtype=bool)
        return table[dets.astype(np.int64) @ det_weights]

    return decode
