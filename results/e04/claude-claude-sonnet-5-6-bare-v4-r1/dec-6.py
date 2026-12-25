import numpy as np

# Exact maximum-likelihood decoding of the X-error sector.
# Both observables are Z-basis, so only X errors can flip them. The hidden state
# is the 14-qubit X frame (2^14 states), stored as a [block2, block1] 128x128 array.
# The forward algorithm uses the Z-check outcomes of all rounds.
# X-check detectors are ignored (they only carry information through Y correlations).


def solve():
    p = 0.01      # depolarizing strength
    q = 0.005     # measurement flip probability
    N = 128

    states = np.arange(N)
    bits = (states[:, None] >> np.arange(7)) & 1
    supports = [(0, 1, 2, 3), (1, 2, 4, 5), (2, 3, 5, 6)]
    syn = sum((bits[:, list(s)].sum(1) % 2) << k for k, s in enumerate(supports))
    parity = bits.sum(1) % 2

    # like[m, x]: probability of measuring syndrome m on a block with frame x
    flips = np.array([bin(i).count("1") for i in range(8)])
    diff = flips[np.arange(8)[:, None] ^ syn[None, :]]
    like = (q ** diff * (1 - q) ** (3 - diff)).astype(np.float32)

    # mask[s, obs, x]: frame x has syndrome s and logical parity obs
    mask = np.array(
        [[(syn == s) & (parity == o) for o in range(2)] for s in range(8)],
        dtype=np.float32,
    )

    H = np.array(
        [[(-1) ** bin(i & j).count("1") for j in range(N)] for i in range(N)],
        dtype=np.float32,
    )

    def walsh(v):
        right = (v.reshape(-1, N) @ H).reshape(v.shape)
        return np.matmul(H, right)

    a = states[None, :]
    b = states[:, None]
    wa = bits.sum(1)[None, :]
    wb = bits.sum(1)[:, None]

    # Walsh eigenvalues of the noise layers
    lam_init = (1 - 4 * p / 3) ** (wa + wb)
    pair_weight = bits.sum(1)[a | b]  # number of CNOT pairs with a nontrivial character
    lam_round = (1 - 16 * p / 15) ** pair_weight * (1 - 4 * p / 3) ** (wa + wb)
    lam_init = lam_init.astype(np.float32)
    lam_round = lam_round.astype(np.float32)

    def noise(v, lam):
        out = walsh(walsh(v) * lam) / (N * N)
        np.maximum(out, 0, out=out)
        return out

    # CNOT from block1 (control) to block2 (target): x2 -> x2 ^ x1
    src_b = b ^ a
    src_a = np.broadcast_to(a, (N, N))
    perm = (src_b * N + src_a).ravel()

    def cnot(v):
        return v.reshape(len(v), N * N)[:, perm].reshape(len(v), N, N)

    delta = np.zeros((1, N, N), dtype=np.float32)
    delta[0, 0, 0] = 1
    prior = noise(delta, lam_init)[0]

    # Cache the state after round 1, the first CNOT and its noise
    first = np.empty((64, N, N), dtype=np.float32)
    for m1 in range(8):
        for m2 in range(8):
            v = prior * like[m2][:, None] * like[m1][None, :]
            v = noise(cnot(v[None]), lam_round)[0]
            first[m1 + 8 * m2] = v / v.max()

    def decode(dets):
        dets = np.asarray(dets, dtype=np.int64)
        weights = np.array([1, 2, 4])

        def pick(cols):
            return dets[:, cols] @ weights

        # Rebuild raw Z-check outcomes from the detectors
        m1_r1 = pick([0, 2, 4])
        m2_r1 = pick([1, 3, 5])
        m1_r2 = pick([6, 10, 14]) ^ m1_r1
        m2_r2 = pick([7, 11, 15]) ^ m2_r1 ^ m1_r1
        m1_r3 = pick([18, 22, 26]) ^ m1_r2
        m2_r3 = pick([19, 23, 27]) ^ m2_r2 ^ m1_r2
        s1 = pick([30, 31, 32]) ^ m1_r3
        s2 = pick([33, 34, 35]) ^ m2_r3

        key = np.zeros(len(dets), dtype=np.int64)
        for k, col in enumerate([m1_r1, m2_r1, m1_r2, m2_r2, m1_r3, m2_r3, s1, s2]):
            key |= col << (3 * k)
        uniq, inverse = np.unique(key, return_inverse=True)
        f = [(uniq >> (3 * k)) & 7 for k in range(8)]

        result = np.zeros((len(uniq), 2), dtype=bool)
        # np.unique sorts by the high bits first, so group by the round-2 inputs
        group = uniq & ((1 << 12) - 1)
        groups, group_inv = np.unique(group, return_inverse=True)
        order = np.argsort(group_inv, kind="stable")

        batch = 64
        for start in range(0, len(groups), batch):
            g = groups[start:start + batch]
            g1 = g & 63
            m1b = (g >> 6) & 7
            m2b = (g >> 9) & 7
            v = first[g1] * like[m2b][:, :, None] * like[m1b][:, None, :]
            v = noise(cnot(v), lam_round)
            v /= v.max(axis=(1, 2), keepdims=True)

            lo, hi = np.searchsorted(group_inv[order], [start, start + len(g)])
            members = order[lo:hi]
            for c in range(0, len(members), 256):
                idx = members[c:c + 256]
                w = v[group_inv[idx] - start]
                w = w * like[f[5][idx]][:, :, None]
                w *= like[f[4][idx]][:, None, :]
                left = mask[f[7][idx]]                       # (n, 2, 128)
                right = mask[f[6][idx]].transpose(0, 2, 1)   # (n, 128, 2)
                score = np.matmul(np.matmul(left, w), right)  # [obs2, obs1]
                best = score.reshape(len(idx), 4).argmax(1)
                result[idx, 0] = (best & 1).astype(bool)
                result[idx, 1] = (best >> 1).astype(bool)

        return result[inverse.ravel()]

    return decode
