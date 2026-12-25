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

# Z-type detectors (the ones that see the X errors which flip the Z observables).
# Exact maximum-likelihood decoding is done on these 24 detectors, marginalising
# over the remaining 12 X-type detectors.
_SEL = (
    [0, 1, 2, 3, 4, 5]
    + [6, 7, 10, 11, 14, 15]
    + [18, 19, 22, 23, 26, 27]
    + [30, 31, 32, 33, 34, 35]
)
_CHUNK_BITS = [6, 6, 6, 8]  # last chunk = 6 final-layer detectors + 2 observable bits


def _parity_sign(size, mask):
    vals = np.arange(size, dtype=np.int64)
    par = np.zeros(size, dtype=np.int64)
    b = 0
    while (mask >> b) != 0:
        if (mask >> b) & 1:
            par ^= (vals >> b) & 1
        b += 1
    return (1 - 2 * par).astype(np.float64)


def _build_table():
    circuit = stim.Circuit(CIRCUIT)
    dem = circuit.detector_error_model()

    det_pos = {d: k for k, d in enumerate(_SEL)}
    sizes = [1 << b for b in _CHUNK_BITS]

    # Collect mechanisms: per-chunk masks -> combined q = prod (1 - 2p)
    mech = {}
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        masks = [0, 0, 0, 0]
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                k = det_pos.get(t.val)
                if k is None:
                    continue
                masks[k // 6] ^= 1 << (k % 6)
            elif t.is_logical_observable_id():
                masks[3] ^= 1 << (6 + t.val)
        key = tuple(masks)
        if key == (0, 0, 0, 0):
            continue
        mech[key] = mech.get(key, 1.0) * (1.0 - 2.0 * p)

    # Fourier-domain characteristic function, as product of small broadcast tables.
    groups = {}
    for masks, q in mech.items():
        touched = tuple(c for c in range(4) if masks[c] != 0)
        sign = None
        for c in touched:
            shape = [1, 1, 1, 1]
            shape[c] = sizes[c]
            s = _parity_sign(sizes[c], masks[c]).reshape(shape)
            sign = s if sign is None else sign * s
        tab = (1.0 + q) / 2.0 + ((1.0 - q) / 2.0) * sign
        if touched in groups:
            groups[touched] = groups[touched] * tab
        else:
            groups[touched] = tab

    F = np.ones(tuple(sizes), dtype=np.float64)
    for tab in groups.values():
        F *= tab

    # In-place Walsh-Hadamard transform over all 26 bits.
    # Low 8 bits: matrix multiplication by H256.
    H = np.array([[1.0]])
    H2 = np.array([[1.0, 1.0], [1.0, -1.0]])
    for _ in range(8):
        H = np.kron(H, H2)
    H = np.ascontiguousarray(H)
    X2 = F.reshape(-1, 256)
    rows = X2.shape[0]
    step = 16384
    for i in range(0, rows, step):
        X2[i:i + step] = X2[i:i + step] @ H
    # High 18 bits: butterflies.
    flat = F.reshape(-1)
    nbits = sum(_CHUNK_BITS)
    for k in range(8, nbits):
        h = 1 << k
        y = flat.reshape(-1, 2, h)
        a = y[:, 0, :]
        b = y[:, 1, :]
        a += b
        b *= -2.0
        b += a

    # F now holds (unnormalised) P(syndrome, observables).
    # Layout: index = c0<<20 | c1<<14 | c2<<8 | (obs<<6 | c3)
    P = F.reshape(1 << 18, 4, 64)
    table = P.argmax(axis=1).astype(np.uint8).reshape(-1)  # index: (c0,c1,c2)<<6 | c3
    del P, F, flat, X2
    return table


def solve():
    table = _build_table()
    sel = np.array(_SEL, dtype=np.int64)
    # bit weight of each selected detector in the 24-bit table index
    weights = np.zeros(24, dtype=np.int64)
    for k in range(24):
        chunk = k // 6
        local = k % 6
        weights[k] = 1 << ((3 - chunk) * 6 + local)

    def decoder(dets):
        dets = np.asarray(dets)
        if dets.ndim == 1:
            dets = dets.reshape(1, -1)
        d = dets[:, sel].astype(bool).astype(np.int64)
        idx = d @ weights
        o = table[idx]
        out = np.zeros((dets.shape[0], 2), dtype=bool)
        out[:, 0] = (o & 1).astype(bool)
        out[:, 1] = ((o >> 1) & 1).astype(bool)
        return out

    return decoder
