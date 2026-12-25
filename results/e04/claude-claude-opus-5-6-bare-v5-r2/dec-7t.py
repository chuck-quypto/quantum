"""Exact maximum-likelihood decoder for the d=5, 5-round XYZ colour code.

For a syndrome s the sign of  P(s, L=0) - P(s, L=1)  decides the prediction.
Its Fourier form is
    D(s) = sum_k (-1)^(k.s) prod_m (1 - 2 p_m)^[k.m + L_m odd]
Detectors come in layers of 9 and every error mechanism spans at most three
consecutive layers, so the sum over k factorises along a chain of layers and
can be contracted exactly with small dense matrix products.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import numpy as np
import stim

LAYER = 9
NUM_LAYERS = 6
THREADS = 4


def _hadamard(n):
    h = np.ones((1, 1))
    for _ in range(n):
        h = np.kron(np.array([[1.0, 1.0], [1.0, -1.0]]), h)
    return h


def _blas_single_thread():
    try:
        from threadpoolctl import threadpool_limits
        return threadpool_limits(limits=1)
    except Exception:
        return nullcontext()


class _MLDecoder:
    def __init__(self, circuit):
        dem = circuit.detector_error_model(decompose_errors=False).flattened()
        self.nd = dem.num_detectors
        if self.nd > LAYER * NUM_LAYERS:
            raise ValueError("too many detectors for the layer layout")
        self.sizes = [
            max(0, min(LAYER, self.nd - LAYER * i)) for i in range(NUM_LAYERS)
        ]
        self.H = [_hadamard(n) for n in self.sizes]

        groups = [[] for _ in range(4)]
        for inst in dem:
            if inst.type != "error":
                continue
            p = inst.args_copy()[0]
            if p <= 0:
                continue
            dets = set()
            obs = 0
            for t in inst.targets_copy():
                if t.is_relative_detector_id():
                    dets ^= {t.val}
                elif t.is_logical_observable_id() and t.val == 0:
                    obs ^= 1
            if not dets:
                continue  # only a positive constant factor
            masks = [0] * NUM_LAYERS
            for d in dets:
                masks[d // LAYER] |= 1 << (d % LAYER)
            lo = min(dets) // LAYER
            hi = max(dets) // LAYER
            g = min(lo, 3)
            if hi > g + 2:
                raise ValueError("error mechanism spans more than 3 layers")
            w = np.log(1.0 - 2.0 * min(p, 0.499999))
            groups[g].append(
                (masks[g], masks[g + 1], masks[g + 2], w, -w if obs else w)
            )

        self.factors = []
        for g, rows in enumerate(groups):
            idx = np.array([r[:3] for r in rows], dtype=np.int64).reshape(-1, 3)
            const = 0.5 * sum(r[3] for r in rows)
            coef = -0.5 * np.array([r[4] for r in rows], dtype=np.float64)
            # columns of the sign matrices for each mechanism
            mats = [self.H[g + j][:, idx[:, j]] for j in range(3)]
            self.factors.append((const, coef, mats))

    def _slice(self, g, fixed, value):
        """Factor g with one of its three layer indices fixed."""
        const, coef, mats = self.factors[g]
        r, c = [j for j in range(3) if j != fixed]
        left = mats[r] * (coef * mats[fixed][value])
        return np.exp(const + left @ mats[c].T)

    def __call__(self, dets):
        dets = np.asarray(dets, dtype=bool)
        if dets.shape[0] == 0:
            return np.zeros(0, dtype=bool)
        code = np.zeros(dets.shape[0], dtype=np.int64)
        for i in range(self.nd):
            code |= dets[:, i].astype(np.int64) << i
        uniq, inv = np.unique(code, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        with _blas_single_thread():
            diff = self._decode_unique(uniq)
        return (diff < 0)[inv]

    def _decode_unique(self, uniq):
        H = self.H
        mask = (1 << LAYER) - 1
        s = [(uniq >> (LAYER * i)) & mask for i in range(NUM_LAYERS)]

        # distinct left (layers 0,1) and right (layers 4,5) syndromes
        left, i_left = np.unique(s[0] | (s[1] << LAYER), return_inverse=True)
        right, i_right = np.unique(s[4] | (s[5] << LAYER), return_inverse=True)
        i_left = np.asarray(i_left).reshape(-1)
        i_right = np.asarray(i_right).reshape(-1)

        l0, i_l0 = np.unique(left & mask, return_inverse=True)
        i_l0 = np.asarray(i_l0).reshape(-1)
        sign_l0 = H[0][l0]
        sign_l1 = H[1][left >> LAYER]

        r5, i_r5 = np.unique(right >> LAYER, return_inverse=True)
        i_r5 = np.asarray(i_r5).reshape(-1)
        r4 = right & mask
        members = [np.nonzero(i_r5 == j)[0] for j in range(len(r5))]
        sign_r4 = [H[4][:, r4[m]] for m in members]
        sign_r5 = H[5][:, r5]

        n3 = H[3].shape[0]
        n4 = H[4].shape[0]
        beta = np.empty((len(r5), n3, n4))

        def fill_beta(k3):
            beta[:, k3, :] = (self._slice(3, 0, k3) @ sign_r5).T

        chunk = 2048
        nshots = len(uniq)

        def work(k2):
            # contract layers 0 and 1
            a = sign_l0 @ self._slice(0, 2, k2)
            a = (a[i_l0] * sign_l1) @ self._slice(1, 1, k2)
            # contract layers 5 and 4
            g2 = self._slice(2, 0, k2)
            b = np.empty((len(right), n3))
            for j, m in enumerate(members):
                b[m] = ((beta[j] * g2) @ sign_r4[j]).T
            # join over layer 3
            out = np.empty(nshots)
            for lo in range(0, nshots, chunk):
                sl = slice(lo, min(lo + chunk, nshots))
                t = a[i_left[sl]]
                t *= H[3][s[3][sl]]
                out[sl] = np.einsum("ij,ij->i", t, b[i_right[sl]])
            out *= H[2][k2][s[2]]
            return out

        total = np.zeros(nshots)
        n2 = H[2].shape[0]
        with ThreadPoolExecutor(THREADS) as ex:
            list(ex.map(fill_beta, range(n3)))
            for lo in range(0, n2, 16):
                for part in ex.map(work, range(lo, min(lo + 16, n2))):
                    total += part
        return total


def solve():
    c = stim.Circuit.generated(
        "color_code:memory_xyz",
        distance=5,
        rounds=5,
        after_clifford_depolarization=0.002,
        before_round_data_depolarization=0.002,
        before_measure_flip_probability=0.002,
        after_reset_flip_probability=0.002,
    )
    return _MLDecoder(c)
