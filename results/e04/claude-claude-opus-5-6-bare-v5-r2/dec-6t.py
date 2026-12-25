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

# Exact maximum-likelihood decoding.
# Detectors fall in 4 time layers of 6, 12, 12, 6 bits. Data errors touch one
# layer; measurement errors link neighbouring layers. We sum over all of them,
# using a Walsh transform over the two observables.
STARTS = [0, 6, 18, 30]
SIZES = [6, 12, 12, 6]


def _subsets(mechs, la, lb):
    """Enumerate all subsets of linking mechanisms: probability and masks."""
    prob = np.ones(1)
    a = np.zeros(1, dtype=np.int64)
    b = np.zeros(1, dtype=np.int64)
    for p, m, _ in mechs:
        prob = np.concatenate([prob * (1 - p), prob * p])
        a = np.concatenate([a, a ^ m[la]])
        b = np.concatenate([b, b ^ m[lb]])
    return prob, a, b


def solve():
    dem = stim.Circuit(CIRCUIT).detector_error_model().flattened()
    groups = {}
    for inst in dem:
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        masks = [0, 0, 0, 0]
        obs = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                d = t.val
                layer = max(i for i in range(4) if d >= STARTS[i])
                masks[layer] ^= 1 << (d - STARTS[layer])
            elif t.is_logical_observable_id():
                obs ^= 1 << t.val
        key = tuple(i for i in range(4) if masks[i])
        groups.setdefault(key, []).append((p, masks, obs))

    allowed = {(), (0,), (1,), (2,), (0, 1), (1, 2), (2, 3)}
    assert set(groups) <= allowed, "unexpected error structure"
    for key in [(0, 1), (1, 2), (2, 3)]:
        assert all(o == 0 for _, _, o in groups[key])

    parity = np.array([[bin(l & o).count("1") & 1 for l in range(4)]
                       for o in range(4)])
    signs = 1.0 - 2.0 * parity  # signs[obs, l]

    def layer_table(layer):
        n = 1 << SIZES[layer]
        idx = np.arange(n)
        arr = np.zeros((n, 4))
        arr[0] = 1.0
        mechs = list(groups.get((layer,), []))
        if layer == 0:
            mechs += groups.get((), [])
        for p, m, o in mechs:
            arr = (1 - p) * arr + p * signs[o] * arr[idx ^ m[layer]]
        return arr

    A0, A1, A2 = layer_table(0), layer_table(1), layer_table(2)

    # Combine layer 0 and layer 1 over first-round measurement errors.
    prob01, s0, s1 = _subsets(groups[(0, 1)], 0, 1)
    i0, i1 = np.arange(64), np.arange(4096)
    T = np.zeros((64, 4096, 4))
    for p, a, b in zip(prob01, s0, s1):
        T += p * A0[i0 ^ a][:, None, :] * A1[i1 ^ b][None, :, :]
    T = T.reshape(64 * 4096, 4)

    prob12, k1, k2 = _subsets(groups[(1, 2)], 1, 2)

    # The last layer fixes the last-round Z measurement errors exactly.
    _, f2, f3 = _subsets(groups[(2, 3)], 2, 3)
    assert len(f3) == 64 and len(np.unique(f3)) == 64
    last_map = np.zeros(64, dtype=np.int64)
    last_map[f3] = f2

    def decode(dets):
        dets = np.asarray(dets, dtype=bool)
        shots = dets.shape[0]
        if shots == 0:
            return np.zeros((0, 2), dtype=bool)
        parts = []
        for s, n in zip(STARTS, SIZES):
            v = np.zeros(shots, dtype=np.int64)
            for j in range(n):
                v |= dets[:, s + j].astype(np.int64) << j
            parts.append(v)
        d0, d1, d2, d3 = parts
        d2 = d2 ^ last_map[d3]
        key = (d0 << 24) | (d1 << 12) | d2
        uniq, inv = np.unique(key, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        best = np.zeros(len(uniq), dtype=np.int64)
        batch = 128
        for st in range(0, len(uniq), batch):
            u = uniq[st:st + batch]
            left = (u >> 12)[:, None] ^ k1[None, :]
            right = (u & 4095)[:, None] ^ k2[None, :]
            prod = T[left] * A2[right]
            q = np.einsum("bkl,k->bl", prod, prob12)
            best[st:st + batch] = np.argmax(q @ signs.T, axis=1)
        res = best[inv]
        return np.stack([(res & 1) != 0, (res & 2) != 0], axis=1)

    return decode
