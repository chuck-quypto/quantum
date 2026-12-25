import time

import numpy as np
import stim

# CIRCUIT and TRAIN_PATH are provided at the top of solution.py.


def _wht(values):
    """Unnormalised Walsh-Hadamard transform of a length 2^n vector."""
    a = np.array(values, dtype=np.float64)
    h = 1
    while h < a.size:
        b = a.reshape(-1, 2, h)
        x = b[:, 0, :].copy()
        y = b[:, 1, :]
        b[:, 0, :] = x + y
        b[:, 1, :] = x - y
        h *= 2
    return a


def _fit_error_model(circuit, hist, nbits, deadline):
    """Maximum-likelihood fit of independent error mechanisms (exact likelihood)."""
    size = 1 << nbits
    nd = nbits - 1

    mechanisms = {}
    for inst in circuit.detector_error_model().flattened():
        if inst.type != "error":
            continue
        mask = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                mask ^= 1 << t.val
            elif t.is_logical_observable_id():
                mask ^= 1 << nd
        p = inst.args_copy()[0]
        q = mechanisms.get(mask, 0.0)
        mechanisms[mask] = p * (1 - q) + q * (1 - p)
    for i in range(nbits):
        mechanisms.setdefault(1 << i, 2e-4)
        for j in range(i):
            mechanisms.setdefault((1 << i) | (1 << j), 2e-4)
    mechanisms.pop(0, None)

    masks = list(mechanisms)
    index = np.arange(size)
    bits = [((index >> i) & 1).astype(bool) for i in range(nbits)]
    A = np.zeros((len(masks), size), dtype=np.float32)
    for k, mask in enumerate(masks):
        parity = np.zeros(size, dtype=bool)
        for i in range(nbits):
            if mask >> i & 1:
                parity ^= bits[i]
        A[k] = parity

    init = np.clip(2 * np.array([mechanisms[m] for m in masks]), 1e-5, 0.9)
    theta = np.log(init / (1 - init))
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)

    def distribution(th):
        s = 1 / (1 + np.exp(-th))  # s = 2p
        w = np.log1p(-s).astype(np.float32)
        F = np.exp((w @ A).astype(np.float64))
        P = np.maximum(_wht(F) / size, 1e-12)
        return s, F, P

    for step in range(1, 401):
        s, F, P = distribution(theta)
        dF = _wht(-hist / P) / size
        dw = (A @ (dF * F).astype(np.float32)).astype(np.float64)
        grad = -dw * s
        m = 0.9 * m + 0.1 * grad
        v = 0.99 * v + 0.01 * grad * grad
        lr = 0.1 if step < 250 else 0.03
        theta -= lr * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.99**step)) + 1e-8)
        theta = np.clip(theta, -12, 3)
        if time.time() > deadline:
            break

    return distribution(theta)[2]


def _train_net(X, base, n0, n1, steps, val, deadline, seed):
    """MLP correction on top of the error-model logit, full batch on unique syndromes."""
    rng = np.random.default_rng(seed)
    sizes = [X.shape[1], 96, 96, 1]
    params = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        params.append((rng.standard_normal((a, b)) / np.sqrt(a)).astype(np.float32))
        params.append(np.zeros(b, dtype=np.float32))
    params[-2] *= 0  # start exactly at the error-model prediction
    mom = [np.zeros_like(p) for p in params]
    vel = [np.zeros_like(p) for p in params]
    total = (n0 + n1).sum()

    def forward(inp, offset):
        W1, b1, W2, b2, W3, b3 = params
        h1 = np.tanh(inp @ W1 + b1)
        h2 = np.tanh(h1 @ W2 + b2)
        z = offset + (h2 @ W3 + b3)[:, 0]
        return h1, h2, np.clip(z, -30, 30)

    best_loss, best_step = np.inf, 0
    for step in range(1, steps + 1):
        h1, h2, z = forward(X, base)
        p = 1 / (1 + np.exp(-z))
        g = (((n0 + n1) * p - n1) / total).astype(np.float32)[:, None]
        W1, b1, W2, b2, W3, b3 = params
        g2 = (g @ W3.T) * (1 - h2 * h2)
        g1 = (g2 @ W2.T) * (1 - h1 * h1)
        grads = [X.T @ g1, g1.sum(0), h1.T @ g2, g2.sum(0), h2.T @ g, g.sum(0)]
        for i, (par, gr) in enumerate(zip(params, grads)):
            mom[i] = 0.9 * mom[i] + 0.1 * gr
            vel[i] = 0.99 * vel[i] + 0.01 * gr * gr
            upd = (mom[i] / (1 - 0.9**step)) / (np.sqrt(vel[i] / (1 - 0.99**step)) + 1e-7)
            par -= 0.005 * upd
            if par.ndim == 2:
                par *= 1 - 0.005 * 0.02

        if val is not None and step % 10 == 0:
            v0, v1 = val
            zv = forward(X, base)[2].astype(np.float64)
            loss = (v1 * np.logaddexp(0, -zv) + v0 * np.logaddexp(0, zv)).sum()
            if loss < best_loss:
                best_loss, best_step = loss, step
            elif step - best_step > 200:
                break
        if time.time() > deadline:
            break

    return forward(X, base)[2], best_step


def solve():
    start = time.time()
    circuit = stim.Circuit(CIRCUIT)
    nd = circuit.num_detectors
    nbits = nd + 1
    data = stim.read_shot_data_file(
        path=TRAIN_PATH, format="b8", num_detectors=nd, num_observables=1
    )
    weights = 1 << np.arange(nbits, dtype=np.int64)
    codes = data.astype(np.int64) @ weights
    hist = np.bincount(codes, minlength=1 << nbits).astype(np.float64)

    P = _fit_error_model(circuit, hist / hist.sum(), nbits, start + 45)
    half = 1 << nd
    base_all = np.clip(np.log(P[half:]) - np.log(P[:half]), -25, 25).astype(np.float32)

    index = np.arange(half)
    X_all = (((index[:, None] >> np.arange(nd)) & 1) * 2 - 1).astype(np.float32)

    c0, c1 = hist[:half], hist[half:]
    seen = np.flatnonzero(c0 + c1)

    # Hold out 20% of shots to choose the amount of network training.
    cut = len(codes) * 4 // 5
    held = np.bincount(codes[cut:], minlength=1 << nbits).astype(np.float64)
    v0, v1 = held[:half][seen], held[half:][seen]
    _, best_step = _train_net(
        X_all[seen], base_all[seen],
        c0[seen] - v0, c1[seen] - v1,
        1500, (v0, v1), start + 75, 0,
    )

    z_all = base_all.astype(np.float64).copy()
    if best_step > 0:
        # Retrain on all shots, then evaluate on every possible syndrome.
        rows = seen
        n0, n1 = c0[rows], c1[rows]
        unseen = np.flatnonzero(c0 + c1 == 0)
        rows_all = np.concatenate([rows, unseen])
        zeros = np.zeros(len(unseen))
        # Unseen rows carry zero weight, so they only receive predictions.
        z, _ = _train_net(
            X_all[rows_all], base_all[rows_all],
            np.concatenate([n0, zeros]), np.concatenate([n1, zeros]),
            best_step, None, start + 100, 0,
        )
        z_all[rows_all] = z

    prior = 1 / (1 + np.exp(-z_all))
    strength = 30.0
    posterior = (c1 + strength * prior) / (c0 + c1 + strength)
    table = posterior > 0.5

    def decode(dets):
        idx = np.asarray(dets, dtype=np.int64) @ weights[:nd]
        return table[idx]

    return decode
