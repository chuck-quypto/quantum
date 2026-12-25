import numpy as np
import stim

CIRCUIT = globals().get("CIRCUIT", """R 0 1 2 3 4 5 6 7 8
TICK
DEPOLARIZE1(0.01) 0 2 4 6 8
CX 0 1 2 3 4 5 6 7
DEPOLARIZE2(0.01) 0 1 2 3 4 5 6 7
TICK
CX 2 1 4 3 6 5 8 7
DEPOLARIZE2(0.01) 2 1 4 3 6 5 8 7
TICK
X_ERROR(0.01) 1 3 5 7
MR 1 3 5 7
DETECTOR(1, 0) rec[-4]
DETECTOR(3, 0) rec[-3]
DETECTOR(5, 0) rec[-2]
DETECTOR(7, 0) rec[-1]
REPEAT 2 {
    TICK
    DEPOLARIZE1(0.01) 0 2 4 6 8
    CX 0 1 2 3 4 5 6 7
    DEPOLARIZE2(0.01) 0 1 2 3 4 5 6 7
    TICK
    CX 2 1 4 3 6 5 8 7
    DEPOLARIZE2(0.01) 2 1 4 3 6 5 8 7
    TICK
    X_ERROR(0.01) 1 3 5 7
    MR 1 3 5 7
    SHIFT_COORDS(0, 1)
    DETECTOR(1, 0) rec[-4] rec[-8]
    DETECTOR(3, 0) rec[-3] rec[-7]
    DETECTOR(5, 0) rec[-2] rec[-6]
    DETECTOR(7, 0) rec[-1] rec[-5]
}
X_ERROR(0.01) 0 2 4 6 8
M 0 2 4 6 8
DETECTOR(1, 1) rec[-4] rec[-5] rec[-9]
DETECTOR(3, 1) rec[-3] rec[-4] rec[-8]
DETECTOR(5, 1) rec[-2] rec[-3] rec[-7]
DETECTOR(7, 1) rec[-1] rec[-2] rec[-6]
OBSERVABLE_INCLUDE(0) rec[-1]
""")
TRAIN_PATH = globals().get("TRAIN_PATH", "train.b8")

ND = 16          # detectors
NN = ND + 1      # detectors + observable as an extra node
THR = 4e-4


def _fit_mechanisms(data):
    """Fit independent 1- and 2-node flip mechanisms over (detectors + observable)."""
    x = data.astype(np.float64)
    n = x.shape[0]
    m = x.mean(axis=0)
    cc = (x.T @ x) / n
    pij = np.zeros((NN, NN))
    for i in range(NN):
        for j in range(i + 1, NN):
            num = cc[i, j] - m[i] * m[j]
            den = 1 - 2 * m[i] - 2 * m[j] + 4 * cc[i, j]
            if den <= 1e-9:
                continue
            val = 1 - 4 * num / den
            p = 0.5 - 0.5 * np.sqrt(max(val, 0.0))
            if p > THR:
                p = min(p, 0.45)
                pij[i, j] = p
                pij[j, i] = p
    mechs = []
    for i in range(NN):
        for j in range(i + 1, NN):
            if pij[i, j] > 0:
                mechs.append(((1 << i) | (1 << j), pij[i, j]))
    for i in range(NN):
        prod = np.prod(1 - 2 * pij[i])
        r = (1 - 2 * m[i]) / prod
        p = (1 - r) / 2
        thr = THR if i == ND else 1e-5
        if p > thr:
            mechs.append((1 << i, min(p, 0.45)))
    return mechs


def _model_dist(mechs):
    """Exact joint distribution over (syndrome, observable) for the fitted model."""
    size = 1 << NN
    P = np.zeros(size)
    P[0] = 1.0
    idx = np.arange(size)
    for mask, p in mechs:
        P = (1 - p) * P + p * P[idx ^ mask]
    return P


def _syn_index(dets):
    w = (1 << np.arange(ND)).astype(np.int64)
    return dets.astype(np.int64) @ w


def _counts(data):
    idx = _syn_index(data[:, :ND]) + (data[:, ND].astype(np.int64) << ND)
    return np.bincount(idx, minlength=1 << NN).astype(np.float64)


def _table(P, cnt, C):
    half = 1 << ND
    s0 = C * P[:half] + cnt[:half]
    s1 = C * P[half:] + cnt[half:]
    return s1 > s0


def solve():
    data = stim.read_shot_data_file(
        path=TRAIN_PATH, format="b8", num_detectors=ND, num_observables=1
    )
    data = np.asarray(data, dtype=bool)
    N = data.shape[0]

    cands = [1e-6, 1e3, 1e4, 3e4, 1e5, 3e5, 1e6, 1e7, 1e13]
    errs = np.zeros(len(cands))
    K = 4
    try:
        rng = np.random.default_rng(12345)
        perm = rng.permutation(N)
        folds = np.array_split(perm, K)
        for k in range(K):
            val = data[folds[k]]
            mask = np.ones(N, dtype=bool)
            mask[folds[k]] = False
            tr = data[mask]
            P = _model_dist(_fit_mechanisms(tr))
            cnt = _counts(tr)
            vidx = _syn_index(val[:, :ND])
            vobs = val[:, ND]
            for ci, C in enumerate(cands):
                t = _table(P, cnt, C)
                errs[ci] += np.count_nonzero(t[vidx] != vobs)
        best = cands[int(np.argmin(errs))]
    except Exception:
        best = 1e13

    P = _model_dist(_fit_mechanisms(data))
    cnt = _counts(data)
    if best < 1e12 and best > 1e-3:
        best = best * K / (K - 1)
    table = _table(P, cnt, best)

    def decoder(dets):
        dets = np.asarray(dets, dtype=bool)
        return table[_syn_index(dets[:, :ND])]

    return decoder
