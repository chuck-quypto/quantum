# Exact maximum-likelihood decoder (forward algorithm over the hidden Pauli frame).
#
# Hidden state (14 bits), i.e. the Pauli frame modulo stabilizers:
#   bits 0-2  Z-check syndrome of block 1     bits 3-5   Z-check syndrome of block 2
#   bit  6    logical flip of block 1         bit  7     logical flip of block 2
#   bits 8-10 X-check syndrome of block 1     bits 11-13 X-check syndrome of block 2
# Pauli noise is a convolution over this group, done with Walsh-Hadamard transforms.
import numpy as np

NB = 14
N = 1 << NB
P = 0.01
PM = 0.005
STABS = [(0, 1, 2, 3), (1, 2, 4, 5), (2, 3, 5, 6)]


def _hadamard(n):
    h = np.ones((1, 1))
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


def solve():
    H = _hadamard(128)
    states = np.arange(N)

    def wht(a):
        shape = a.shape
        m = a.reshape(-1, 128, 128)
        m = np.matmul(m, H)
        m = np.matmul(H, m)
        return m.reshape(shape)

    par = np.zeros(N, dtype=np.int64)
    for b in range(NB):
        par ^= (states >> b) & 1

    def chi(v):
        return 1.0 - 2.0 * par[states & v]

    # State change caused by an X or Z error on each qubit
    xl, zl = [], []
    for q in range(14):
        blk, j = divmod(q, 7)
        s = 0
        for i, st in enumerate(STABS):
            if j in st:
                s |= 1 << (i + 3 * blk)
        xl.append(s | (1 << (6 + blk)))
        zl.append(s << 8)

    # Spectrum of the noise between measurement rounds
    khat = np.ones(N)
    for q in range(14):
        tot = chi(xl[q]) + chi(zl[q]) + chi(xl[q] ^ zl[q])
        khat *= (1 - P) + P / 3 * tot
    for q in range(7):
        t1 = 1 + chi(xl[q]) + chi(zl[q]) + chi(xl[q] ^ zl[q])
        r = q + 7
        t2 = 1 + chi(xl[r]) + chi(zl[r]) + chi(xl[r] ^ zl[r])
        khat *= (1 - P) + P / 15 * (t1 * t2 - 1)

    # Spectrum of independent flips on the six X-check bits
    xflip = np.ones(N)
    for b in range(8, 14):
        xflip *= 1.0 + PM * (chi(1 << b) - 1.0)

    # Prior before round 1. The first X-check outcomes are random, so they are
    # used as the reference: the true X syndrome is then just the readout flips.
    ihat = xflip.copy()
    for q in range(14):
        ihat *= 1.0 + (2 * P / 3) * (chi(xl[q]) - 1.0)
    init = np.maximum(wht(ihat) / N, 0.0)

    # Transversal CNOT acting on state labels (an involution)
    a1 = states & 7
    a2 = (states >> 3) & 7
    l1 = (states >> 6) & 1
    l2 = (states >> 7) & 1
    c1 = (states >> 8) & 7
    c2 = (states >> 11) & 7
    cx = (a1 | ((a2 ^ a1) << 3) | (l1 << 6) | ((l2 ^ l1) << 7)
          | ((c1 ^ c2) << 8) | (c2 << 11))

    # Likelihood of a six-bit readout: W[measured, true]
    six = np.arange(64)
    wt = np.array([bin(i).count("1") for i in range(64)])
    W = (PM ** wt * (1 - PM) ** (6 - wt))[six[:, None] ^ six[None, :]]
    abits = states & 63
    cbits = states >> 8
    WA = W[:, abits]
    WC = W[:, cbits]

    # Predicted state distribution just before round 2, for each round 1 outcome
    alpha1 = init[None, :] * WA
    pred2 = np.maximum(wht(wht(alpha1[:, cx]) * khat) / N, 0.0)
    pred2 = pred2[:, cx]  # pre-apply the second CNOT's relabelling
    WAcx = WA[:, cx]
    WCcx = WC[:, cx]
    lasthat = khat * xflip

    def decode(dets):
        dets = np.asarray(dets)
        shots = dets.shape[0]
        out = np.zeros((shots, 2), dtype=bool)
        if shots == 0:
            return out
        d = dets.astype(np.int64)

        def tri(start, step):
            return (d[:, start] | (d[:, start + step] << 1)
                    | (d[:, start + 2 * step] << 2))

        # Turn detectors into measured syndromes
        m1z1, m1z2 = tri(0, 2), tri(1, 2)
        m2z1 = tri(6, 4) ^ m1z1
        m2z2 = tri(7, 4) ^ m1z2 ^ m1z1
        m2x1 = tri(8, 4)
        m2x2 = tri(9, 4)
        m3z1 = tri(18, 4) ^ m2z1
        m3z2 = tri(19, 4) ^ m2z2 ^ m2z1
        m3x1 = tri(20, 4) ^ m2x1 ^ m2x2
        m3x2 = tri(21, 4) ^ m2x2
        # Final data readout is noiseless, so it gives the exact Z syndrome
        fz1 = tri(30, 1) ^ m3z1
        fz2 = tri(33, 1) ^ m3z2

        past = ((m1z1 | (m1z2 << 3)) | ((m2z1 | (m2z2 << 3)) << 6)
                | ((m2x1 | (m2x2 << 3)) << 12))
        target = fz1 | (fz2 << 3) | (m3x1 << 8) | (m3x2 << 11)

        uniq, inv = np.unique(past, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        order = np.argsort(inv, kind="stable")
        sinv = inv[order]
        logical = np.arange(4) << 6

        B = 64
        for s in range(0, len(uniq), B):
            u = uniq[s:s + B]
            a = pred2[u & 63] * WAcx[(u >> 6) & 63]
            a *= WCcx[(u >> 12) & 63]
            f = wht(a)
            f *= lasthat
            res = wht(f)
            lo = np.searchsorted(sinv, s, side="left")
            hi = np.searchsorted(sinv, s + len(u), side="left")
            idx = order[lo:hi]
            rows = sinv[lo:hi] - s
            scores = res[rows[:, None], target[idx][:, None] | logical[None, :]]
            best = np.argmax(scores, axis=1)
            out[idx, 0] = (best & 1).astype(bool)
            out[idx, 1] = (best >> 1).astype(bool)
        return out

    return decode
