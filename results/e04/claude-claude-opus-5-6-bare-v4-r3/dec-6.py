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

HALF = 18  # detectors 0..17 are "early", 18..35 are "late"
LOW = (1 << HALF) - 1

# 4x4 Hadamard matrix over the two observable bits
HAD = np.array(
    [[(-1.0) ** bin(a & b).count("1") for b in range(4)] for a in range(4)]
)


def _table(columns):
    """Exact distribution over 18 detector bits + 2 observable bits,
    Fourier transformed over the observable bits. Shape (2^18, 4)."""
    size = 1 << (HALF + 2)
    idx = np.arange(size)
    p = np.zeros(size)
    p[0] = 1.0
    for mask, q in columns:
        p = (1.0 - q) * p + q * p[idx ^ mask]
    return np.ascontiguousarray(p.reshape(4, 1 << HALF).T @ HAD)


def solve():
    """Exact maximum-likelihood decoder.

    The error mechanisms split into those touching only early detectors, those
    touching only late detectors, and a few (middle-round measurement flips)
    touching both. The last group is summed over explicitly.
    """
    dem = stim.Circuit(CIRCUIT).detector_error_model(decompose_errors=False)
    assert dem.num_detectors == 2 * HALF and dem.num_observables == 2

    early, late, bridge = [], [], []
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        q = inst.args_copy()[0]
        det = 0
        obs = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                det ^= 1 << t.val
            elif t.is_logical_observable_id():
                obs ^= 1 << t.val
        a = det & LOW
        b = det >> HALF
        if a and b:
            bridge.append((a, b, obs, q))
        elif b:
            late.append((b | (obs << HALF), q))
        else:
            early.append((a | (obs << HALF), q))
    assert len(bridge) <= 14

    h1 = _table(early)
    h2 = _table(late)

    # Enumerate every subset of the bridging mechanisms.
    A = np.zeros(1, dtype=np.int64)
    B = np.zeros(1, dtype=np.int64)
    O = np.zeros(1, dtype=np.int64)
    W = np.ones(1)
    for a, b, o, q in bridge:
        A = np.concatenate([A, A ^ a])
        B = np.concatenate([B, B ^ b])
        O = np.concatenate([O, O ^ o])
        W = np.concatenate([W * (1.0 - q), W * q])
    Wc = W[:, None] * HAD[O]

    powers = (1 << np.arange(2 * HALF, dtype=np.int64)).astype(np.int64)

    def decode(dets):
        dets = np.asarray(dets, dtype=bool)
        shots = dets.shape[0]
        if shots == 0:
            return np.zeros((0, 2), dtype=bool)
        keys = dets.astype(np.int64) @ powers
        uniq, inverse = np.unique(keys, return_inverse=True)
        inverse = np.asarray(inverse).reshape(-1)
        s1 = uniq & LOW
        s2 = uniq >> HALF
        best = np.zeros(len(uniq), dtype=np.int64)
        batch = 64
        for i in range(0, len(uniq), batch):
            x = np.take(h1, s1[i:i + batch, None] ^ A[None, :], axis=0)
            y = np.take(h2, s2[i:i + batch, None] ^ B[None, :], axis=0)
            x *= y
            score = np.einsum("smc,mc->sc", x, Wc)
            best[i:i + batch] = np.argmax(score @ HAD, axis=1)
        pred = best[inverse]
        return np.stack([(pred & 1) != 0, (pred & 2) != 0], axis=1)

    return decode
