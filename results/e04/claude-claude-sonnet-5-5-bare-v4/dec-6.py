import numpy as np
import stim
import scipy.sparse as sp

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


def _build():
    circuit = stim.Circuit(CIRCUIT)
    dem = circuit.detector_error_model(decompose_errors=False,
                                       ignore_decomposition_failures=True)
    nd = dem.num_detectors
    merged = {}
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        dets = set()
        obs = set()
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets ^= {t.val}
            elif t.is_logical_observable_id():
                obs ^= {t.val}
        key = (tuple(sorted(dets)), tuple(sorted(obs)))
        if not key[0] and not key[1]:
            continue
        if key in merged:
            q = merged[key]
            merged[key] = q * (1 - p) + p * (1 - q)
        else:
            merged[key] = p
    keys = list(merged.keys())
    n = len(keys)
    H = np.zeros((nd, n), dtype=np.uint8)
    L = np.zeros((2, n), dtype=np.uint8)
    probs = np.zeros(n)
    for j, (d, o) in enumerate(keys):
        for i in d:
            H[i, j] = 1
        for i in o:
            L[i, j] = 1
        probs[j] = merged[(d, o)]
    return H, L, probs


def solve():
    from ldpc import BpOsdDecoder

    H, L, probs = _build()
    probs = np.clip(probs, 1e-9, 0.5 - 1e-9)
    Hs = sp.csc_matrix(H)
    dec = BpOsdDecoder(
        Hs,
        error_channel=list(probs),
        max_iter=40,
        bp_method="product_sum",
        osd_method="osd_cs",
        osd_order=8,
    )

    def decoder(dets):
        dets = np.asarray(dets, dtype=np.uint8)
        shots = dets.shape[0]
        out = np.zeros((shots, 2), dtype=bool)
        if shots == 0:
            return out
        uniq, inv = np.unique(dets, axis=0, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        res = np.zeros((len(uniq), 2), dtype=bool)
        for i in range(len(uniq)):
            s = uniq[i]
            if not s.any():
                continue
            e = np.asarray(dec.decode(s), dtype=np.uint8)
            res[i] = (L.astype(np.int64) @ e.astype(np.int64)) % 2 == 1
        return res[inv]

    return decoder
