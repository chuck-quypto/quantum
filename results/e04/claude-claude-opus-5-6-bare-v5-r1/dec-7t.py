"""Exact maximum-likelihood decoder for the distance-5, 5-round XYZ color code.

The 45 detectors form 5 time layers of 9 bits, and each error mechanism spans at
most 3 consecutive layers. Mechanisms are split by first layer into
    A (layers 0,1,2), B (layers 1,2,3), C (layers 2,3,4).
Layer 2, shared by all three, is handled in the Fourier domain (512 values of k).
For fixed k, the signed coset sum is the matrix-product contraction
    A[s0, s1^b1] B[b1, b3] C[s3^b3, s4].
The observable is also Fourier transformed, and only its odd component is needed:
    D(s) = P(s, obs=0) - P(s, obs=1).
The most likely observable value is 1 exactly when D(s) < 0.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import stim

W = 9
Q = 1 << W
MASK = Q - 1

_idx = np.arange(Q)
_par = np.array([bin(i).count("1") & 1 for i in range(Q)], dtype=np.int64)
_H = 1.0 - 2.0 * _par[_idx[:, None] & _idx[None, :]]


def _circuit():
    return stim.Circuit.generated(
        "color_code:memory_xyz",
        distance=5,
        rounds=5,
        after_clifford_depolarization=0.002,
        before_round_data_depolarization=0.002,
        before_measure_flip_probability=0.002,
        after_reset_flip_probability=0.002,
    )


def _load_groups(circuit):
    """Return, per group, (key, layer-2 bits, observable bit, log(1-2p))."""
    dem = circuit.detector_error_model(decompose_errors=False).flattened()
    # Row and column layers of each group's table.
    table_layers = [(0, 1), (1, 3), (4, 3)]
    groups = [[], [], []]
    for inst in dem:
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        if p <= 0:
            continue
        det = 0
        obs = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                det ^= 1 << t.val
            elif t.is_logical_observable_id():
                obs ^= 1
        if det == 0 and obs == 0:
            continue
        layers = [(det >> (W * i)) & MASK for i in range(5)]
        used = [i for i in range(5) if layers[i]]
        first = used[0] if used else 2
        g = min(first, 2)
        if used and used[-1] > g + 2:
            continue  # not expected for this circuit
        r, c = table_layers[g]
        groups[g].append(
            ((layers[r] << W) | layers[c], layers[2], obs, np.log1p(-2.0 * p))
        )
    out = []
    for g in groups:
        out.append(
            (
                np.array([e[0] for e in g], dtype=np.int64),
                np.array([e[1] for e in g], dtype=np.int64),
                np.array([e[2] for e in g], dtype=np.int64),
                np.array([e[3] for e in g], dtype=np.float64),
            )
        )
    return out


def _table(group, k):
    """512x512 table of signed probabilities for layer-2 frequency k, odd obs."""
    key, mid, obs, w = group
    sign = 1.0 - 2.0 * (_par[mid & k] ^ obs)
    v = np.bincount(key, weights=w * sign, minlength=Q * Q).reshape(Q, Q)
    lam = 0.5 * (w.sum() - _H @ v @ _H)
    return (_H @ np.exp(lam) @ _H) / float(Q * Q)


def solve():
    circuit = _circuit()
    num_det = circuit.num_detectors
    assert num_det == 5 * W, "unexpected detector layout"
    groups = _load_groups(circuit)
    powers = np.int64(1) << np.arange(num_det, dtype=np.int64)

    def decode(dets):
        dets = np.asarray(dets, dtype=bool)
        if dets.shape[0] == 0:
            return np.zeros(0, dtype=bool)
        packed = dets.astype(np.int64) @ powers
        uniq, inverse = np.unique(packed, return_inverse=True)
        inverse = np.asarray(inverse).reshape(-1)

        s = [(uniq >> (W * i)) & MASK for i in range(5)]
        left, li = np.unique((s[0] << W) | s[1], return_inverse=True)
        right, ri = np.unique((s[4] << W) | s[3], return_inverse=True)
        li = np.asarray(li).reshape(-1)
        ri = np.asarray(ri).reshape(-1)
        s2 = s[2]

        left_idx = left[:, None] ^ _idx[None, :]
        right_idx = right[:, None] ^ _idx[None, :]
        n = len(uniq)
        chunk = 2048

        def work(ks):
            acc = np.zeros(n)
            for k in ks:
                a = _table(groups[0], k).ravel()
                b = _table(groups[1], k)
                c = _table(groups[2], k).ravel()
                lmat = a[left_idx] @ b
                rmat = c[right_idx]
                val = np.empty(n)
                for i in range(0, n, chunk):
                    j = min(n, i + chunk)
                    val[i:j] = np.einsum(
                        "ij,ij->i", lmat[li[i:j]], rmat[ri[i:j]]
                    )
                acc += val * (1.0 - 2.0 * _par[s2 & k])
            return acc

        workers = 4
        jobs = [range(i, Q, workers) for i in range(workers)]
        with ThreadPoolExecutor(workers) as pool:
            total = sum(pool.map(work, jobs))
        return (total < 0)[inverse]

    return decode
