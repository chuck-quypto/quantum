import numpy as np

CIRCUIT = """
R 0 1 2 3 4 5 6 7 8 9 10 11 12 13
DEPOLARIZE1(0.01) 0 1 2 3 4 5 6 7 8 9 10 11 12 13
MPP(0.005) Z0*Z1*Z2*Z3 Z1*Z2*Z4*Z5 Z2*Z3*Z5*Z6 X0*X1*X2*X3 X1*X2*X4*X5 X2*X3*X5*X6 Z7*Z8*Z9*Z10 Z8*Z9*Z11*Z12 Z9*Z10*Z12*Z13 X7*X8*X9*X10 X8*X9*X11*X12 X9*X10*X12*X13
DETECTOR rec[-12]
DETECTOR rec[-6]
DETECTOR rec[-11]
DETECTOR rec[-5]
DETECTOR rec[-10]
DETECTOR rec[-4]
CX 0 7 1 8 2 9 3 10 4 11 5 12 6 13
DEPOLARIZE2(0.01) 0 7 1 8 2 9 3 10 4 11 5 12 6 13
DEPOLARIZE1(0.01) 0 1 2 3 4 5 6 7 8 9 10 11 12 13
MPP(0.005) Z0*Z1*Z2*Z3 Z1*Z2*Z4*Z5 Z2*Z3*Z5*Z6 X0*X1*X2*X3 X1*X2*X4*X5 X2*X3*X5*X6 Z7*Z8*Z9*Z10 Z8*Z9*Z11*Z12 Z9*Z10*Z12*Z13 X7*X8*X9*X10 X8*X9*X11*X12 X9*X10*X12*X13
DETECTOR rec[-12] rec[-24]
DETECTOR rec[-6] rec[-18] rec[-24]
DETECTOR rec[-9] rec[-21] rec[-15]
DETECTOR rec[-3] rec[-15]
DETECTOR rec[-11] rec[-23]
DETECTOR rec[-5] rec[-17] rec[-23]
DETECTOR rec[-8] rec[-20] rec[-14]
DETECTOR rec[-2] rec[-14]
DETECTOR rec[-10] rec[-22]
DETECTOR rec[-4] rec[-16] rec[-22]
DETECTOR rec[-7] rec[-19] rec[-13]
DETECTOR rec[-1] rec[-13]
CX 0 7 1 8 2 9 3 10 4 11 5 12 6 13
DEPOLARIZE2(0.01) 0 7 1 8 2 9 3 10 4 11 5 12 6 13
DEPOLARIZE1(0.01) 0 1 2 3 4 5 6 7 8 9 10 11 12 13
MPP(0.005) Z0*Z1*Z2*Z3 Z1*Z2*Z4*Z5 Z2*Z3*Z5*Z6 X0*X1*X2*X3 X1*X2*X4*X5 X2*X3*X5*X6 Z7*Z8*Z9*Z10 Z8*Z9*Z11*Z12 Z9*Z10*Z12*Z13 X7*X8*X9*X10 X8*X9*X11*X12 X9*X10*X12*X13
DETECTOR rec[-12] rec[-24]
DETECTOR rec[-6] rec[-18] rec[-24]
DETECTOR rec[-9] rec[-21] rec[-15]
DETECTOR rec[-3] rec[-15]
DETECTOR rec[-11] rec[-23]
DETECTOR rec[-5] rec[-17] rec[-23]
DETECTOR rec[-8] rec[-20] rec[-14]
DETECTOR rec[-2] rec[-14]
DETECTOR rec[-10] rec[-22]
DETECTOR rec[-4] rec[-16] rec[-22]
DETECTOR rec[-7] rec[-19] rec[-13]
DETECTOR rec[-1] rec[-13]
M 0 1 2 3 4 5 6 7 8 9 10 11 12 13
DETECTOR rec[-14] rec[-13] rec[-12] rec[-11] rec[-26]
DETECTOR rec[-13] rec[-12] rec[-10] rec[-9] rec[-25]
DETECTOR rec[-12] rec[-11] rec[-9] rec[-8] rec[-24]
DETECTOR rec[-7] rec[-6] rec[-5] rec[-4] rec[-20]
DETECTOR rec[-6] rec[-5] rec[-3] rec[-2] rec[-19]
DETECTOR rec[-5] rec[-4] rec[-2] rec[-1] rec[-18]
OBSERVABLE_INCLUDE(0) rec[-14] rec[-13] rec[-12] rec[-11] rec[-10] rec[-9] rec[-8]
OBSERVABLE_INCLUDE(1) rec[-7] rec[-6] rec[-5] rec[-4] rec[-3] rec[-2] rec[-1]
"""

# Exact maximum-likelihood decoder via a hidden-Markov forward pass.
# Hidden state (14 bits):
#   bits 0-2  : Z-syndrome of accumulated X error, block 1
#   bits 3-5  : Z-syndrome of accumulated X error, block 2
#   bit  6    : logical parity of X error, block 1 (observable 0)
#   bit  7    : logical parity of X error, block 2 (observable 1)
#   bits 8-10 : X-syndrome of accumulated Z error (+ random frame), block 1
#   bits 11-13: X-syndrome of accumulated Z error (+ random frame), block 2

N = 1 << 14
P1 = 0.01
P2 = 0.01
PM = 0.005
GENS = [(0, 1, 2, 3), (1, 2, 4, 5), (2, 3, 5, 6)]


def _cx_map(v):
    a1 = v & 7
    a2 = (v >> 3) & 7
    l1 = (v >> 6) & 1
    l2 = (v >> 7) & 1
    c1 = (v >> 8) & 7
    c2 = (v >> 11) & 7
    return (a1 | ((a2 ^ a1) << 3) | (l1 << 6) | ((l2 ^ l1) << 7)
            | ((c1 ^ c2) << 8) | (c2 << 11))


def solve():
    H = np.array([[1.0]])
    for _ in range(7):
        H = np.block([[H, H], [H, -H]])
    H = np.ascontiguousarray(H)

    def wht(x):
        return (H @ x.reshape(128, 128) @ H).reshape(-1)

    ar = np.arange(N, dtype=np.int64)

    # single-qubit error masks
    vx = []
    vz = []
    for q in range(14):
        b, i = divmod(q, 7)
        h = 0
        for j, g in enumerate(GENS):
            if i in g:
                h |= 1 << j
        vx.append((h << (3 * b)) | (1 << (6 + b)))
        vz.append(h << (8 + 3 * b))

    K1hat = np.ones(N)
    for q in range(14):
        k = np.zeros(N)
        k[0] += 1 - P1
        k[vx[q]] += P1 / 3
        k[vz[q]] += P1 / 3
        k[vx[q] ^ vz[q]] += P1 / 3
        K1hat *= wht(k)
    K2hat = K1hat.copy()
    for q in range(7):
        k = np.zeros(N)
        ms = [vx[q], vz[q], vx[q + 7], vz[q + 7]]
        for p in range(16):
            m = 0
            for bit in range(4):
                if (p >> bit) & 1:
                    m ^= ms[bit]
            if p == 0:
                k[0] += 1 - P2
            else:
                k[m] += P2 / 15
        K2hat *= wht(k)

    # emission tables
    pop12 = np.zeros(N, dtype=np.int64)
    for bit in list(range(6)) + list(range(8, 14)):
        pop12 += (ar >> bit) & 1
    Etab = (PM ** pop12) * ((1 - PM) ** (12 - pop12))
    popx = np.zeros(N, dtype=np.int64)
    for bit in range(8, 14):
        popx += (ar >> bit) & 1
    g = np.where((ar & 0xFF) == 0, (PM ** popx) * ((1 - PM) ** (6 - popx)), 0.0)
    Fhat = (K2hat * wht(g)).reshape(128, 128)

    permA = _cx_map(ar)
    invA = np.argsort(permA)

    init = np.where((ar & 0xFF) == 0, 1.0 / 64, 0.0)
    pi1 = np.maximum(wht(K1hat * wht(init)) / N, 0.0)

    G = np.zeros((64, N))
    for d in range(64):
        a1 = pi1 * Etab[ar ^ d]
        a1 = a1 / a1.sum()
        G[d] = np.maximum(wht(K2hat * wht(a1[invA])) / N, 0.0)

    omask = np.array([0, 64, 128, 192], dtype=np.int64)
    CH = 128

    def decode(dets):
        dets = np.asarray(dets).astype(np.int64)
        S = dets.shape[0]
        d1 = np.zeros(S, dtype=np.int64)
        D4 = np.zeros(S, dtype=np.int64)
        D2 = np.zeros(S, dtype=np.int64)
        D3 = np.zeros(S, dtype=np.int64)
        for j in range(3):
            for b in range(2):
                d1 |= dets[:, 2 * j + b] << (3 * b + j)
                D4 |= dets[:, 30 + 3 * b + j] << (3 * b + j)
            for D, off in ((D2, 6), (D3, 18)):
                D |= dets[:, off + 4 * j + 0] << j
                D |= dets[:, off + 4 * j + 1] << (3 + j)
                D |= dets[:, off + 4 * j + 2] << (8 + j)
                D |= dets[:, off + 4 * j + 3] << (11 + j)
        m1 = d1
        m2 = D2 ^ _cx_map(m1)
        m3 = D3 ^ _cx_map(m2)
        t0 = ((m3 & 0x3F) ^ D4) | (m3 & 0x3F00)

        keys = d1 * N + m2
        uk, inv = np.unique(keys, return_inverse=True)
        inv = inv.reshape(-1)
        order = np.argsort(inv, kind='stable')
        sinv = inv[order]
        U = len(uk)
        pred = np.zeros((S, 2), dtype=bool)
        for start in range(0, U, CH):
            end = min(start + CH, U)
            k = uk[start:end]
            ud1 = k // N
            um2 = k % N
            alpha = G[ud1] * Etab[ar[None, :] ^ um2[:, None]]
            s = alpha.sum(axis=1, keepdims=True)
            s[s <= 0] = 1.0
            alpha /= s
            pa = alpha[:, invA].reshape(-1, 128, 128)
            hat = np.matmul(np.matmul(H, pa), H) * Fhat
            C = np.matmul(np.matmul(H, hat), H).reshape(-1, N)
            lo, hi = np.searchsorted(sinv, [start, end])
            sh = order[lo:hi]
            if len(sh) == 0:
                continue
            rows = inv[sh] - start
            vals = C[rows[:, None], t0[sh][:, None] ^ omask[None, :]]
            best = np.argmax(vals, axis=1)
            pred[sh, 0] = (best & 1).astype(bool)
            pred[sh, 1] = ((best >> 1) & 1).astype(bool)
        return pred

    return decode
