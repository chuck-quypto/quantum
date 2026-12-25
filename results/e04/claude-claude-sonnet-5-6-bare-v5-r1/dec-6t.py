"""Exact maximum-likelihood decoder for the two-block Steane circuit.

The circuit is a small hidden Markov model with a 14-bit state:
  bits 0-2  : Z-check syndrome of the X error, block A
  bits 3-5  : Z-check syndrome of the X error, block B
  bits 6-7  : logical X parity of blocks A and B
  bits 8-10 : X-check syndrome of the Z error, block A
  bits 11-13: X-check syndrome of the Z error, block B
The raw check outcomes follow from the detectors, so each round is an independent
likelihood weighting. The forward pass is computed once per distinct prefix of
the first two rounds. The last round only needs a small sum per shot.
"""
import numpy as np
import stim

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


def solve():
    N = 1 << 14
    P1, P2, PM = 0.01, 0.01, 0.005
    states = np.arange(N)

    # Parse detector definitions as absolute measurement record indices.
    detectors = []
    count = 0
    for inst in stim.Circuit(CIRCUIT).flattened():
        if inst.name == "DETECTOR":
            detectors.append([count + t.value for t in inst.targets_copy()])
        elif inst.name != "OBSERVABLE_INCLUDE":
            count += inst.num_measurements

    checks = [(0, 1, 2, 3), (1, 2, 4, 5), (2, 3, 5, 6)]

    def x_delta(q):
        b, i = divmod(q, 7)
        syn = sum(1 << k for k, c in enumerate(checks) if i in c)
        return (syn << (3 * b)) | (1 << (6 + b))

    def z_delta(q):
        b, i = divmod(q, 7)
        syn = sum(1 << k for k, c in enumerate(checks) if i in c)
        return syn << (3 * b + 8)

    def parity(v):
        v = v.copy()
        for s in (8, 4, 2, 1):
            v ^= v >> s
        return v & 1

    def sign(delta):
        return 1.0 - 2.0 * parity(states & delta)

    def paulis(q):
        return [0, x_delta(q), z_delta(q), x_delta(q) ^ z_delta(q)]

    # Fourier eigenvalues of the noise channels.
    lam1 = np.ones(N)
    for q in range(14):
        lam1 *= (1 - P1) + P1 / 3 * sum(sign(d) for d in paulis(q)[1:])
    lam2 = np.ones(N)
    for q in range(7):
        total = 0
        for i, a in enumerate(paulis(q)):
            for j, b in enumerate(paulis(q + 7)):
                if i or j:
                    total = total + sign(a ^ b)
        lam2 *= (1 - P2) + P2 / 15 * total
    lam_round = lam1 * lam2

    had = np.array([[1.0]])
    for _ in range(7):
        had = np.block([[had, had], [had, -had]])

    def transform(v):
        """2D Walsh-Hadamard transform; the output is transposed."""
        n = len(v)
        y = (v.reshape(-1, 128) @ had).reshape(n, 128, 128)
        y = y.transpose(0, 2, 1).reshape(-1, 128) @ had
        return y.reshape(n, 128, 128).transpose(0, 2, 1).transpose(0, 2, 1)

    def noise(v, lam):
        lam_t = lam.reshape(128, 128).T
        w = transform(v)
        w *= lam_t
        out = transform(w).reshape(len(v), N)
        out /= N
        np.maximum(out, 0, out=out)
        return out

    # CX action on the state (an involution).
    cx = states.copy()
    cx ^= (states & 7) << 3
    cx ^= ((states >> 6) & 1) << 7
    cx ^= ((states >> 11) & 7) << 8

    # Predicted 12-bit check record, ordered ZA, XA, ZB, XB.
    pred = ((states & 7)
            | (((states >> 8) & 7) << 3)
            | (((states >> 3) & 7) << 6)
            | (((states >> 11) & 7) << 9))
    weight = np.array([bin(i).count("1") for i in range(4096)])
    lik = PM ** weight * (1 - PM) ** (12 - weight)

    # Round 0: X-check reference outcomes are fixed to zero.
    start = np.zeros((1, N))
    start[0, (states & 255) == 0] = 1.0 / 64
    start = noise(start, lam1)[0]
    m0_values = np.array([(a & 7) | ((a >> 3) << 6) for a in range(64)])
    first = start[None, :] * lik[m0_values[:, None] ^ pred[None, :]]
    after0 = noise(first[:, cx], lam_round)

    def decode(dets):
        dets = np.asarray(dets, dtype=bool)
        shots = len(dets)
        rec = np.zeros((shots, 36), dtype=np.int64)
        final_syn = np.zeros(shots, dtype=np.int64)
        final_count = 0
        for i, targets in enumerate(detectors):
            val = dets[:, i].astype(np.int64)
            if max(targets) < 36:
                cur = max(targets)
                for t in targets:
                    if t != cur:
                        val = val ^ rec[:, t]
                rec[:, cur] = val
            else:
                for t in targets:
                    if t < 36:
                        val = val ^ rec[:, t]
                final_syn |= val << final_count
                final_count += 1

        pack = 1 << np.arange(12)
        m0 = rec[:, 0:12] @ pack
        m1 = rec[:, 12:24] @ pack
        m2 = rec[:, 24:36] @ pack
        m0_index = (m0 & 7) | (((m0 >> 6) & 7) << 3)

        keys, inverse = np.unique(m0_index * 4096 + m1, return_inverse=True)
        inverse = inverse.reshape(-1)
        order = np.argsort(inverse, kind="stable")
        sorted_inv = inverse[order]

        # State indices for each (logical value, Z syndrome) pair.
        offsets = (np.arange(4)[:, None] << 6) + (np.arange(64)[None, :] << 8)
        z_pred = pred[np.arange(64) << 8]

        result = np.zeros((shots, 2), dtype=bool)
        batch = 32
        for lo in range(0, len(keys), batch):
            k = keys[lo:lo + batch]
            f = after0[k >> 12] * lik[(k & 4095)[:, None] ^ pred[None, :]]
            f /= f.sum(axis=1, keepdims=True)
            g = noise(f[:, cx], lam_round)

            a, b = np.searchsorted(sorted_inv, [lo, lo + len(k)])
            for c in range(a, b, 4096):
                sel = order[c:min(c + 4096, b)]
                row = inverse[sel] - lo
                idx = final_syn[sel][:, None, None] + offsets[None, :, :]
                values = g[row[:, None, None], idx]
                # Only the X-check bits of the last round vary over the sum.
                diff = (m2[sel][:, None] ^ z_pred[None, :]) & 0b111000111000
                scores = np.einsum("soz,sz->so", values, lik[diff])
                best = scores.argmax(axis=1)
                result[sel, 0] = best & 1
                result[sel, 1] = best >> 1
        return result

    return decode
