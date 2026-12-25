import numpy as np
import stim

_MPP = (
    "MPP(0.005) Z0*Z1*Z2*Z3 Z1*Z2*Z4*Z5 Z2*Z3*Z5*Z6 X0*X1*X2*X3 X1*X2*X4*X5 X2*X3*X5*X6 "
    "Z7*Z8*Z9*Z10 Z8*Z9*Z11*Z12 Z9*Z10*Z12*Z13 X7*X8*X9*X10 X8*X9*X11*X12 X9*X10*X12*X13\n"
)

_ROUND = """CX 0 7 1 8 2 9 3 10 4 11 5 12 6 13
DEPOLARIZE2(0.01) 0 7 1 8 2 9 3 10 4 11 5 12 6 13
DEPOLARIZE1(0.01) 0 1 2 3 4 5 6 7 8 9 10 11 12 13
""" + _MPP + """DETECTOR rec[-12] rec[-24]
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
"""

CIRCUIT = """R 0 1 2 3 4 5 6 7 8 9 10 11 12 13
DEPOLARIZE1(0.01) 0 1 2 3 4 5 6 7 8 9 10 11 12 13
""" + _MPP + """DETECTOR rec[-12]
DETECTOR rec[-6]
DETECTOR rec[-11]
DETECTOR rec[-5]
DETECTOR rec[-10]
DETECTOR rec[-4]
""" + _ROUND * 2 + """M 0 1 2 3 4 5 6 7 8 9 10 11 12 13
DETECTOR rec[-14] rec[-13] rec[-12] rec[-11] rec[-26]
DETECTOR rec[-13] rec[-12] rec[-10] rec[-9] rec[-25]
DETECTOR rec[-12] rec[-11] rec[-9] rec[-8] rec[-24]
DETECTOR rec[-7] rec[-6] rec[-5] rec[-4] rec[-20]
DETECTOR rec[-6] rec[-5] rec[-3] rec[-2] rec[-19]
DETECTOR rec[-5] rec[-4] rec[-2] rec[-1] rec[-18]
OBSERVABLE_INCLUDE(0) rec[-14] rec[-13] rec[-12] rec[-11] rec[-10] rec[-9] rec[-8]
OBSERVABLE_INCLUDE(1) rec[-7] rec[-6] rec[-5] rec[-4] rec[-3] rec[-2] rec[-1]
"""

HALF = 18  # detectors 0..17 (rounds 1,2) and 18..35 (round 3, final)
LOW = (1 << HALF) - 1


def _wht(a, bits):
    """Unnormalised Walsh-Hadamard transform over the given index bits."""
    a = a.copy()
    for b in bits:
        v = a.reshape(-1, 2, 1 << b)
        x = v[:, 0, :].copy()
        y = v[:, 1, :].copy()
        v[:, 0, :] = x + y
        v[:, 1, :] = x - y
    return a


def _half_table(mechs):
    """Distribution over 18 detector bits, with the 2 observable bits
    left in the Walsh-Hadamard domain. Shape (2**18, 4)."""
    logs = np.zeros(1 << (HALF + 2))
    for mask, obs, p in mechs:
        logs[mask | (obs << HALF)] += np.log1p(-2.0 * p)
    chi = np.exp((logs.sum() - _wht(logs, range(HALF + 2))) / 2)
    t = _wht(chi, range(HALF)) / (1 << HALF)
    return np.ascontiguousarray(t.reshape(4, 1 << HALF).T)


def solve():
    # Exact maximum-likelihood decoder. Only the round-2 measurement errors
    # link the two halves of the detector set, so we sum over all of them.
    dem = stim.Circuit(CIRCUIT).detector_error_model(decompose_errors=False)
    first, second, cross = [], [], []
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        det = obs = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                det ^= 1 << t.val
            elif t.is_logical_observable_id():
                obs ^= 1 << t.val
        lo, hi = det & LOW, det >> HALF
        if lo and hi:
            cross.append((lo, hi, obs, p))
        elif hi:
            second.append((hi, obs, p))
        else:
            first.append((lo, obs, p))

    B = _half_table(first)
    C = _half_table(second)

    # Enumerate every subset of the linking errors.
    mb = np.zeros(1, dtype=np.int64)
    mc = np.zeros(1, dtype=np.int64)
    mo = np.zeros(1, dtype=np.int64)
    w = np.ones(1)
    for lo, hi, obs, p in cross:
        mb = np.concatenate([mb, mb ^ lo])
        mc = np.concatenate([mc, mc ^ hi])
        mo = np.concatenate([mo, mo ^ obs])
        w = np.concatenate([w * (1 - p), w * p])

    had = np.array(
        [[(-1.0) ** bin(i & j).count("1") for j in range(4)] for i in range(4)]
    )
    weights = w[:, None] * had[mo]

    def decode(dets):
        dets = np.asarray(dets, dtype=bool)
        if dets.shape[0] == 0:
            return np.zeros((0, 2), dtype=bool)
        powers = np.left_shift(
            np.int64(1), np.arange(dets.shape[1], dtype=np.int64)
        )
        keys = dets.astype(np.int64) @ powers
        uniq, inv = np.unique(keys, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        best = np.zeros(len(uniq), dtype=np.int64)
        batch = 256
        for s in range(0, len(uniq), batch):
            u = uniq[s:s + batch]
            b = (u & LOW)[:, None] ^ mb[None, :]
            c = (u >> HALF)[:, None] ^ mc[None, :]
            prod = B[b]
            prod *= C[c]
            score = np.einsum("nmk,mk->nk", prod, weights)
            best[s:s + batch] = np.argmax(score @ had, axis=1)
        r = best[inv]
        return np.stack([(r & 1) != 0, (r & 2) != 0], axis=1)

    return decode
