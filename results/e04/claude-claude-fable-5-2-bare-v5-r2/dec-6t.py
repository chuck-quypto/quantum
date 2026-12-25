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

# Detector layers: (offset, size)
_OFF = [0, 6, 18, 30]
_SIZE = [6, 12, 12, 6]
_NL = 4


def _layer_of(d):
    for k in range(_NL - 1, -1, -1):
        if d >= _OFF[k]:
            return k
    return 0


def solve():
    circuit = stim.Circuit(CIRCUIT)
    dem = circuit.detector_error_model()

    data = [[] for _ in range(_NL)]   # per layer: (p, combined mask)
    bridges = []                      # (p, [mask per layer], obsmask)

    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = float(inst.args_copy()[0])
        if p <= 0:
            continue
        masks = [0] * _NL
        obs = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                k = _layer_of(t.val)
                masks[k] ^= 1 << (t.val - _OFF[k])
            elif t.is_logical_observable_id():
                obs ^= 1 << t.val
        touched = [k for k in range(_NL) if masks[k]]
        if len(touched) == 0:
            if obs:
                data[_NL - 1].append((p, obs << _SIZE[_NL - 1]))
        elif len(touched) == 1:
            k = touched[0]
            data[k].append((p, masks[k] | (obs << _SIZE[k])))
        else:
            bridges.append((p, masks, obs))

    H4 = np.array([[(-1.0) ** bin(a & b).count("1") for b in range(4)]
                   for a in range(4)])

    # Per-layer distribution of data errors over (layer syndrome, observables),
    # Walsh-transformed over the observable bits.
    E = []
    for k in range(_NL):
        n = _SIZE[k]
        size = 1 << (n + 2)
        idx = np.arange(size)
        D = np.zeros(size, dtype=np.float64)
        D[0] = 1.0
        for p, v in data[k]:
            if v == 0:
                continue
            D = (1.0 - p) * D + p * D[idx ^ v]
        D2 = D.reshape(4, 1 << n).T.copy()   # [a, l]
        E.append(np.ascontiguousarray(D2 @ H4))  # [a, t]

    nb = len(bridges)

    def build_patterns(maxw):
        ws, ms, sg = [], [], []
        for w in range(0, maxw + 1):
            for combo in itertools.combinations(range(nb), w):
                weight = 1.0
                m = [0] * _NL
                o = 0
                for j in combo:
                    q, masks, ob = bridges[j]
                    weight *= q / (1.0 - q)
                    for k in range(_NL):
                        m[k] ^= masks[k]
                    o ^= ob
                ws.append(weight)
                ms.append(m)
                sg.append(H4[o])
        ws = np.array(ws)
        ms = np.array(ms, dtype=np.int64).reshape(-1, _NL)
        sg = np.array(sg).reshape(-1, 4)
        return ms, ws[:, None] * sg

    if nb <= 30:
        pat3 = build_patterns(3)
    else:
        pat3 = None
    pat2 = build_patterns(2)

    def decoder(dets):
        dets = np.asarray(dets).astype(bool)
        shots = dets.shape[0]
        d64 = dets.astype(np.uint64)
        key = np.zeros(shots, dtype=np.uint64)
        for j in range(dets.shape[1]):
            key |= d64[:, j] << np.uint64(j)
        ukeys, inv = np.unique(key, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        U = len(ukeys)
        syn = []
        for k in range(_NL):
            s = (ukeys >> np.uint64(_OFF[k])) & np.uint64((1 << _SIZE[k]) - 1)
            syn.append(s.astype(np.int64))

        if pat3 is not None and U * len(pat3[1]) <= 2.5e8:
            pm, wsg = pat3
        else:
            pm, wsg = pat2
        P = pm.shape[0]
        chunk = max(1, int(600000 // P))
        res = np.empty((U, 4), dtype=np.float64)
        for start in range(0, U, chunk):
            end = min(U, start + chunk)
            T = None
            for k in range(_NL):
                idx = syn[k][start:end, None] ^ pm[None, :, k]
                g = E[k][idx]  # (u, P, 4)
                if T is None:
                    T = g
                else:
                    T *= g
            res[start:end] = np.einsum("upt,pt->ut", T, wsg)
        R = res @ H4
        best = np.argmax(R, axis=1)
        lab = best[inv]
        out = np.zeros((shots, 2), dtype=bool)
        out[:, 0] = (lab & 1).astype(bool)
        out[:, 1] = ((lab >> 1) & 1).astype(bool)
        return out

    return decoder
