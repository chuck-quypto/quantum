import numpy as np
import stim

# CIRCUIT and TRAIN_PATH are already defined at the top of this file.

ND = 16
NB = ND + 1
M = 1 << NB


def _hadamard(bits):
    h = np.ones((1, 1))
    for _ in range(bits):
        h = np.block([[h, h], [h, -h]])
    return h


_HI = _hadamard(NB - 8)
_LO = _hadamard(8)


def _wht(v):
    return (_HI @ v.reshape(1 << (NB - 8), 1 << 8) @ _LO).reshape(-1)


def _annotated_mechanisms():
    dem = stim.Circuit(CIRCUIT).detector_error_model(decompose_errors=False)
    masks = set()
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        m = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                m ^= 1 << t.val
            elif t.is_logical_observable_id():
                m ^= 1 << (ND + t.val)
        if m:
            masks.add(m)
    return np.array(sorted(masks), dtype=np.int64)


def _model(p):
    """Exact joint distribution of (detectors, observable) and its transform."""
    l = np.log1p(-2.0 * p)
    chi = np.exp(0.5 * (l.sum() - _wht(l)))
    P = _wht(chi) / M
    return np.maximum(P, 1e-13), chi


def _fit(counts, annotated, iters=600):
    n = counts.sum()
    f = counts / n

    # Invert the characteristic function: this estimates the probability of
    # every possible independent error mechanism (every detector/obs mask).
    e = np.clip(_wht(f), 0.02, 1.0)
    coef = _wht(np.log(e)) / M
    est = 0.5 * (1.0 - np.exp(np.clip(-2.0 * coef, -5.0, 5.0)))
    est[0] = 0.0

    # Standard error of each of those estimates.
    pinv = _wht(1.0 / e) / M
    var = _wht(_wht(pinv * pinv) * _wht(f)) / M / n
    sd = np.sqrt(np.maximum(var, 1.0 / n ** 2))

    active = (est > 4.0 * sd) & (est > 2e-5)
    active[annotated] = True
    active[0] = False
    p = np.where(active, np.clip(est, 1e-4, 0.4), 0.0)

    # Maximum likelihood refinement by exact EM, with a small sparsity penalty.
    penalty = 1.0 / n
    for _ in range(iters):
        P, chi = _model(p)
        C = _wht(_wht(f / P) * chi) / M
        new = p / (1.0 - 2.0 * p) * ((1.0 - p) * C - p)
        new = np.clip(new - penalty, 0.0, 0.45)
        new[~active] = 0.0
        delta = np.abs(new - p).max()
        p = new
        if delta < 1e-8:
            break
    return _model(p)[0]


def _holdout_loss(score, test_counts):
    s = score.reshape(2, 1 << ND)
    q = np.clip(s / s.sum(axis=0, keepdims=True), 1e-6, 1.0)
    return -(test_counts.reshape(2, 1 << ND) * np.log(q)).sum()


def solve():
    data = stim.read_shot_data_file(
        path=TRAIN_PATH, format="b8", num_detectors=ND, num_observables=1
    )
    weights = (1 << np.arange(NB)).astype(np.int64)
    idx = data.astype(np.int64) @ weights
    annotated = _annotated_mechanisms()

    # Use a held-out split to choose how much to trust raw syndrome counts
    # relative to the fitted model (in case the noise isn't independent).
    cut = int(len(idx) * 0.75)
    train = np.bincount(idx[:cut], minlength=M).astype(float)
    test = np.bincount(idx[cut:], minlength=M).astype(float)
    P = _fit(train, annotated, iters=400)
    best_a, best_loss = None, None
    for a in [1e10, 1e7, 3e6, 1e6, 3e5, 1e5, 3e4, 1e4]:
        loss = _holdout_loss(train + a * P, test)
        if best_loss is None or loss < best_loss - 1.0:
            best_a, best_loss = a, loss

    counts = np.bincount(idx, minlength=M).astype(float)
    P = _fit(counts, annotated, iters=600)
    score = (counts + best_a * P).reshape(2, 1 << ND)
    table = score[1] > score[0]
    det_weights = weights[:ND]

    def decode(dets):
        dets = np.asarray(dets, dtype=bool)
        out = np.empty(dets.shape[0], dtype=bool)
        step = 100000
        for i in range(0, dets.shape[0], step):
            out[i:i + step] = table[
                dets[i:i + step].astype(np.int64) @ det_weights
            ]
        return out

    return decode
