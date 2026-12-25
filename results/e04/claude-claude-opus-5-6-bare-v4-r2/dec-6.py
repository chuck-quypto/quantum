import itertools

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

# Maximum-likelihood decoding. The 36 detectors are cut into an early half
# (0-17: rounds 1, 2) and a late half (18-35: round 3, final readout). Only the
# 12 round-2 measurement errors touch both halves, so
#   P(d, o) = sum_m p(m) sum_o1 T[early ^ A(m), o1] * U[late ^ B(m), o ^ o1]
# with T and U exact 2^20-entry tables. Only m of weight > MAX_WEIGHT is dropped.
HALF = 18
MAX_WEIGHT = 5


def _table(mechanisms):
    """Exact joint distribution over 18 detector bits + 2 observable bits."""
    idx = np.arange(1 << (HALF + 2), dtype=np.int64)
    dist = np.zeros(1 << (HALF + 2), dtype=np.float64)
    dist[0] = 1.0
    for p, mask in mechanisms:
        dist = (1.0 - p) * dist + p * dist[idx ^ mask]
    return dist.reshape(4, 1 << HALF)


def solve():
    dem = stim.Circuit(CIRCUIT).detector_error_model(decompose_errors=False)
    low = (1 << HALF) - 1

    early, late, middle = [], [], []
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        det = 0
        obs = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                det ^= 1 << t.val
            elif t.is_logical_observable_id():
                obs ^= 1 << t.val
        a = det & low
        b = det >> HALF
        if a and b:
            if obs:
                raise ValueError("unexpected observable on a spanning error")
            middle.append((p, a, b))
        elif b:
            late.append((p, b | (obs << HALF)))
        else:
            early.append((p, a | (obs << HALF)))

    had = np.array(
        [[(-1.0) ** bin(i & j).count("1") for j in range(4)] for i in range(4)]
    )
    # Walsh transform on the observable axis turns the o-convolution into a product.
    t_hat = np.ascontiguousarray((had @ _table(early)).T)
    u_hat = np.ascontiguousarray((had @ _table(late)).T)

    a_masks, b_masks, weights = [], [], []
    base = 1.0
    for p, _, _ in middle:
        base *= 1.0 - p
    for w in range(min(MAX_WEIGHT, len(middle)) + 1):
        for combo in itertools.combinations(middle, w):
            a = b = 0
            q = base
            for p, ma, mb in combo:
                a ^= ma
                b ^= mb
                q *= p / (1.0 - p)
            a_masks.append(a)
            b_masks.append(b)
            weights.append(q)
    a_masks = np.array(a_masks, dtype=np.int64)
    b_masks = np.array(b_masks, dtype=np.int64)
    weights = np.array(weights, dtype=np.float64)
    powers = 1 << np.arange(HALF, dtype=np.int64)

    def decode(dets):
        dets = np.asarray(dets, dtype=bool)
        shots = dets.shape[0]
        out = np.zeros((shots, 2), dtype=bool)
        if shots == 0:
            return out
        e = dets[:, :HALF].astype(np.int64) @ powers
        l = dets[:, HALF:].astype(np.int64) @ powers
        keys, inverse = np.unique(e | (l << HALF), return_inverse=True)
        inverse = np.asarray(inverse).reshape(-1)
        ue = keys & low
        ul = keys >> HALF
        best = np.zeros(len(keys), dtype=np.int64)
        chunk = 256
        for s in range(0, len(keys), chunk):
            x = t_hat[ue[s:s + chunk, None] ^ a_masks[None, :]]
            y = u_hat[ul[s:s + chunk, None] ^ b_masks[None, :]]
            x *= y
            f = np.einsum("smk,m->sk", x, weights)
            best[s:s + chunk] = np.argmax(f @ had, axis=1)
        pred = best[inverse]
        out[:, 0] = (pred & 1) != 0
        out[:, 1] = (pred & 2) != 0
        return out

    return decode
