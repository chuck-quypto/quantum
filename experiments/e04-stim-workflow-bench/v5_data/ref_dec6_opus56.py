import itertools

import numpy as np

# Near-exact maximum-likelihood decoder (hidden Markov model over the Pauli frame).
#
# State index (14 bits), covering both blocks k = 0, 1:
#   bits 3k+i      : value of Z check i (flipped by X errors)
#   bits 6+3k+i    : value of X check i (flipped by Z errors)
#   bit  12+k      : logical Z parity of block k (flipped by X errors)

CHECKS = [(0, 1, 2, 3), (1, 2, 4, 5), (2, 3, 5, 6)]
P = 0.01
PM = 0.005
NS = 1 << 14


def _x_vec(k, q):
    v = 1 << (12 + k)
    for i, c in enumerate(CHECKS):
        if q in c:
            v |= 1 << (3 * k + i)
    return v


def _z_vec(k, q):
    v = 0
    for i, c in enumerate(CHECKS):
        if q in c:
            v |= 1 << (6 + 3 * k + i)
    return v


def _apply(arr, outcomes):
    """Convolve arr (last axis = state) with a channel [(prob, vector), ...]."""
    idx = np.arange(NS)
    merged = {}
    for p, v in outcomes:
        merged[v] = merged.get(v, 0.0) + p
    out = np.zeros_like(arr)
    for v, p in merged.items():
        out += p * (arr if v == 0 else arr[..., idx ^ v])
    return out


def _paulis(k, q):
    x, z = _x_vec(k, q), _z_vec(k, q)
    return [0, x, z, x ^ z]


def _layer(arr):
    """Noise after each transversal CNOT: DEPOLARIZE2, then DEPOLARIZE1."""
    for q in range(7):
        a, b = _paulis(0, q), _paulis(1, q)
        ch = []
        for i in range(4):
            for j in range(4):
                p = 1 - P if i == 0 and j == 0 else P / 15
                ch.append((p, a[i] ^ b[j]))
        arr = _apply(arr, ch)
    for k in range(2):
        for q in range(7):
            v = _paulis(k, q)
            arr = _apply(arr, [(1 - P, v[0])] + [(P / 3, w) for w in v[1:]])
    return arr


def _flip_likelihood(nbits):
    n = np.arange(1 << nbits)
    w = np.zeros(1 << nbits, dtype=np.int64)
    for i in range(nbits):
        w += (n >> i) & 1
    return PM ** w * (1 - PM) ** (nbits - w)


def solve():
    idx = np.arange(NS)

    # Action of the transversal CNOT (block 0 controls block 1) on the state.
    cx = idx.copy()
    cx ^= (idx & 7) << 3               # Z checks: block 1 ^= block 0
    cx ^= ((idx >> 9) & 7) << 6        # X checks: block 0 ^= block 1
    cx ^= ((idx >> 12) & 1) << 13      # logical Z: block 1 ^= block 0

    like6 = _flip_likelihood(6)

    # Initial X-error distribution. X checks start out uniformly random.
    init = np.zeros(NS)
    init[0] = 1.0
    for k in range(2):
        for q in range(7):
            init = _apply(init, [(1 - 2 * P / 3, 0), (2 * P / 3, _x_vec(k, q))])
    a_part = idx & ~(63 << 6)
    prior = init[a_part] * like6[(idx >> 6) & 63]

    # F[m1z, state]: forward message just before the second check round.
    m1 = np.arange(64)[:, None]
    f1 = prior[None, :] * like6[(idx & 63)[None, :] ^ m1]
    F = np.zeros_like(f1)
    F[:, cx] = f1
    F = _layer(F)
    F /= F.max()
    F_flat = F.ravel()

    # K: last noise layer combined with the noisy final X-check measurement.
    K = np.zeros(NS)
    K[0] = 1.0
    K = _layer(K)
    for i in range(6):
        K = _apply(K, [(1 - PM, 0), (PM, 1 << (6 + i))])
    K /= K.max()

    # Second-round measurement error patterns, up to weight 4.
    patterns = []
    for w in range(5):
        pw = (PM / (1 - PM)) ** w
        for comb in itertools.combinations(range(12), w):
            patterns.append((sum(1 << b for b in comb), pw))

    def pack(bits):
        out = np.zeros(bits.shape[0], dtype=np.int64)
        for i in range(bits.shape[1]):
            out |= bits[:, i].astype(np.int64) << i
        return out

    def decode_chunk(d):
        # Rebuild measurement values, with round-one X checks fixed to 0.
        z0_1 = pack(d[:, [0, 2, 4]])
        z1_1 = pack(d[:, [1, 3, 5]])

        z0_2 = pack(d[:, [6, 10, 14]]) ^ z0_1
        z1_2 = pack(d[:, [7, 11, 15]]) ^ z1_1 ^ z0_1
        x0_2 = pack(d[:, [8, 12, 16]])
        x1_2 = pack(d[:, [9, 13, 17]])

        z0_3 = pack(d[:, [18, 22, 26]]) ^ z0_2
        z1_3 = pack(d[:, [19, 23, 27]]) ^ z1_2 ^ z0_2
        x0_3 = pack(d[:, [20, 24, 28]]) ^ x0_2 ^ x1_2
        x1_3 = pack(d[:, [21, 25, 29]]) ^ x1_2

        s0 = pack(d[:, [30, 31, 32]]) ^ z0_3
        s1 = pack(d[:, [33, 34, 35]]) ^ z1_3

        row = (z0_1 | (z1_1 << 3)) * NS
        m2 = z0_2 | (z1_2 << 3) | (x0_2 << 6) | (x1_2 << 9)
        final = s0 | (s1 << 3) | (x0_3 << 6) | (x1_3 << 9)

        res = np.zeros((4, d.shape[0]))
        for u, pw in patterns:
            sb = m2 ^ u
            for l in range(4):
                st = sb | (l << 12)
                fw = F_flat[row + st] * pw
                base = cx[st] ^ final
                for lf in range(4):
                    res[lf] += fw * K[base ^ (lf << 12)]
        best = np.argmax(res, axis=0)
        return np.stack([(best & 1) != 0, (best & 2) != 0], axis=1)

    def decoder(dets):
        dets = np.asarray(dets, dtype=bool)
        n = dets.shape[0]
        out = np.zeros((n, 2), dtype=bool)
        if n == 0:
            return out
        uniq, inv = np.unique(np.packbits(dets, axis=1), axis=0, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        ud = np.unpackbits(uniq, axis=1)[:, : dets.shape[1]].astype(bool)
        pred = np.zeros((ud.shape[0], 2), dtype=bool)
        step = 8192
        for i in range(0, ud.shape[0], step):
            pred[i:i + step] = decode_chunk(ud[i:i + step])
        out[:] = pred[inv]
        return out

    return decoder
