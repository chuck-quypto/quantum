import time

import numpy as np
import stim

# CIRCUIT and TRAIN_PATH are already defined at the top of this file.

ND = 16
NB = ND + 1          # 16 detectors + 1 observable (top bit)
M = 1 << NB


def _hadamard(k):
    h = np.ones((1, 1))
    for _ in range(k):
        h = np.block([[h, h], [h, -h]])
    return h


_HA = _hadamard(9)
_HB = _hadamard(8)


def _wht(v):
    return (_HA @ v.reshape(512, 256) @ _HB).reshape(-1)


def _annotated_masks():
    dem = stim.Circuit(CIRCUIT).detector_error_model().flattened()
    masks = set()
    for inst in dem:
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
    return masks


def _model_walsh(masks, p):
    a = np.zeros(M)
    a[masks] = -np.log(1 - 2 * p)
    return np.exp(-0.5 * (a.sum() - _wht(a)))


def _fit(counts, base, budget):
    """Fit independent error mechanisms with arbitrary symptoms.

    Returns the model's joint distribution over (detectors, observable)."""
    start = time.time()
    n = counts.sum()
    emp = counts / n

    # Invert the empirical Walsh spectrum to estimate every possible mechanism.
    w = np.clip(_wht(emp), 0.01, 1.0)
    a = 2.0 * _wht(np.log(w)) / M
    kernel = _wht(1.0 / w) / M
    second = _wht(_wht(emp) * _wht(kernel ** 2)) / M
    first = _wht(_wht(emp) * _wht(kernel)) / M
    var = 4.0 / n * np.maximum(second - first ** 2, 1.0 / n)
    z = a / np.sqrt(var)
    z[0] = 0.0

    chosen = set(np.flatnonzero(z > 4.0).tolist()) | set(base)
    masks = np.array(sorted(chosen), dtype=np.int64)
    p = np.clip((1 - np.exp(-np.maximum(a[masks], 0.0))) / 2, 1e-4, 0.4)

    # Exact maximum likelihood refinement by EM.
    for _ in range(400):
        w = _model_walsh(masks, p)
        prob = np.maximum(_wht(w) / M, 1e-10)
        c = (_wht(_wht(emp / prob) * w) / M)[masks]
        new = p * ((1 - p) * c - p) / (1 - 2 * p)
        new = np.clip(new, 1e-9, 0.45)
        delta = np.abs(new - p).max()
        p = new
        if delta < 1e-8 or time.time() - start > budget:
            break
    return np.maximum(_wht(_model_walsh(masks, p)) / M, 1e-13)


def _posterior(counts, model, kappa):
    joint = (counts + kappa * model).reshape(2, 1 << ND)
    return joint[1] / joint.sum(axis=0)


def solve():
    data = stim.read_shot_data_file(
        path=str(TRAIN_PATH),
        format="b8",
        num_detectors=ND,
        num_observables=1,
    )
    idx = data.astype(np.int64) @ (1 << np.arange(NB, dtype=np.int64))
    base = _annotated_masks()

    # Choose how strongly to trust the model relative to the raw counts.
    split = len(idx) * 3 // 4
    c_fit = np.bincount(idx[:split], minlength=M).astype(float)
    c_val = np.bincount(idx[split:], minlength=M).astype(float)
    val = c_val.reshape(2, 1 << ND)
    model = _fit(c_fit, base, 25.0)
    best_loss, best_kappa = np.inf, 1e9
    for kappa in (1e9, 1e7, 3e6, 1e6, 3e5, 1e5, 3e4, 1e4, 3e3):
        q = np.clip(_posterior(c_fit, model, kappa), 1e-9, 1 - 1e-9)
        loss = -(val[1] * np.log(q) + val[0] * np.log(1 - q)).sum()
        if loss < best_loss - 1e-9:
            best_loss, best_kappa = loss, kappa

    counts = np.bincount(idx, minlength=M).astype(float)
    model = _fit(counts, base, 35.0)
    table = _posterior(counts, model, best_kappa) > 0.5
    weights = 1 << np.arange(ND, dtype=np.int64)

    def decode(dets):
        dets = np.asarray(dets, dtype=bool)
        out = np.zeros(dets.shape[0], dtype=bool)
        step = 100000
        for i in range(0, dets.shape[0], step):
            out[i:i + step] = table[dets[i:i + step].astype(np.int64) @ weights]
        return out

    return decode
