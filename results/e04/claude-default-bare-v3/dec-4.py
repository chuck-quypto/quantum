import numpy as np

CIRCUIT = """R 0 2 4 6 8 1 3 5 7
HERALDED_ERASE(0.08) 0 2 4 6 8
DETECTOR rec[-5]
DETECTOR rec[-4]
DETECTOR rec[-3]
DETECTOR rec[-2]
DETECTOR rec[-1]
X_ERROR(0.01) 0 2 4 6 8
TICK
CX 0 1 2 3 4 5 6 7 2 1 4 3 6 5 8 7
X_ERROR(0.01) 1 3 5 7
MR 1 3 5 7
DETECTOR rec[-4]
DETECTOR rec[-3]
DETECTOR rec[-2]
DETECTOR rec[-1]
HERALDED_ERASE(0.08) 0 2 4 6 8
DETECTOR rec[-5]
DETECTOR rec[-4]
DETECTOR rec[-3]
DETECTOR rec[-2]
DETECTOR rec[-1]
X_ERROR(0.01) 0 2 4 6 8
TICK
CX 0 1 2 3 4 5 6 7 2 1 4 3 6 5 8 7
X_ERROR(0.01) 1 3 5 7
MR 1 3 5 7
DETECTOR rec[-4] rec[-13]
DETECTOR rec[-3] rec[-12]
DETECTOR rec[-2] rec[-11]
DETECTOR rec[-1] rec[-10]
M 0 2 4 6 8
DETECTOR rec[-5] rec[-4] rec[-9]
DETECTOR rec[-4] rec[-3] rec[-8]
DETECTOR rec[-3] rec[-2] rec[-7]
DETECTOR rec[-2] rec[-1] rec[-6]
OBSERVABLE_INCLUDE(0) rec[-1]
"""

# Detector layout:
#   0-4   heralds round 1 (h1)
#   5-8   syndrome round 1 (s1 = D e1 + m1)
#   9-13  heralds round 2 (h2)
#   14-17 syndrome difference (d2 = D e2 + m1 + m2)
#   18-21 final detectors (f = m2)
# Observable = e1[4] ^ e2[4].
# Exact maximum-likelihood decoding: the total data flip t = e1 ^ e2 is fixed
# up to a global flip by D t = s1 ^ d2 ^ f; sum over the 32 values of e1 for
# each of the two candidates and pick the likelier one.

P_X = 0.01   # data flip probability when not heralded
P_M = 0.01   # measurement flip probability
P_E = 0.5    # data flip probability when heralded


def solve():
    E = ((np.arange(32)[:, None] >> np.arange(5)[None, :]) & 1).astype(bool)  # 32x5
    DE = E[:, :-1] ^ E[:, 1:]                                                # 32x4

    def decode(dets):
        dets = np.asarray(dets, dtype=bool)
        n = dets.shape[0]
        out = np.zeros(n, dtype=bool)
        chunk = 20000
        for a in range(0, n, chunk):
            d = dets[a:a + chunk]
            h1 = d[:, 0:5]
            s1 = d[:, 5:9]
            h2 = d[:, 9:14]
            d2 = d[:, 14:18]
            f = d[:, 18:22]

            p1 = np.where(h1, P_E, P_X)[:, None, :]   # shots x 1 x 5
            p2 = np.where(h2, P_E, P_X)[:, None, :]

            # weight of e1 pattern
            w1 = np.where(E[None], p1, 1.0 - p1).prod(axis=2)          # shots x 32
            # weight of implied m1 pattern
            m1 = s1[:, None, :] ^ DE[None]
            wm = np.where(m1, P_M, 1.0 - P_M).prod(axis=2)             # shots x 32
            base = w1 * wm

            c = s1 ^ d2 ^ f
            t0 = np.zeros((d.shape[0], 5), dtype=bool)
            t0[:, 1:] = (np.cumsum(c, axis=1) & 1).astype(bool)

            e2 = t0[:, None, :] ^ E[None]                               # shots x 32 x 5
            w2_0 = np.where(e2, p2, 1.0 - p2).prod(axis=2)
            w2_1 = np.where(~e2, p2, 1.0 - p2).prod(axis=2)

            L0 = (base * w2_0).sum(axis=1)
            L1 = (base * w2_1).sum(axis=1)

            out[a:a + chunk] = t0[:, 4] ^ (L1 > L0)
        return out

    return decode
