import itertools
import time

import numpy as np
import stim

# CIRCUIT and TRAIN_PATH are provided as constants at the top of this file.


def _wht(a):
    """Walsh-Hadamard transform (unnormalised) of a length 2^k vector."""
    a = a.copy()
    h = 1
    while h < a.size:
        b = a.reshape(-1, 2, h)
        x = b[:, 0, :].copy()
        y = b[:, 1, :]
        b[:, 0, :] += y
        b[:, 1, :] = x - y
        h *= 2
    return a


class _ErrorModel:
    """Independent XOR error mechanisms, fitted by exact maximum likelihood."""

    def __init__(self, circuit, nd):
        self.size = 1 << (nd + 1)
        obs_bit = 1 << nd
        masks = {}
        for r in range(1, 5):
            for combo in itertools.combinations(range(nd), r):
                m = sum(1 << i for i in combo)
                init = {1: 1e-3, 2: 3e-4, 3: 3e-5, 4: 1e-5}[r]
                masks[m] = init
                masks[m | obs_bit] = init * 0.3
        masks[obs_bit] = 1e-5
        for inst in circuit.detector_error_model().flattened():
            if inst.type != "error":
                continue
            m = 0
            for t in inst.targets_copy():
                if t.is_relative_detector_id():
                    m ^= 1 << t.val
                elif t.is_logical_observable_id():
                    m ^= obs_bit
            if m:
                masks[m] = max(masks.get(m, 0), 2 * inst.args_copy()[0])
        self.masks = np.array(list(masks.keys()), dtype=np.int64)
        self.v = np.log(np.array(list(masks.values()), dtype=np.float64))
        self.m1 = np.zeros_like(self.v)
        self.m2 = np.zeros_like(self.v)
        self.t = 0

    def _spectrum(self):
        w = np.exp(self.v)
        full = np.zeros(self.size)
        full[self.masks] = w
        q = np.exp(-(w.sum() - _wht(full)) / 2)
        return w, q

    def probs(self):
        _, q = self._spectrum()
        return np.maximum(_wht(q) / self.size, 1e-13)

    def fit(self, freq, iters, lr, deadline):
        for i in range(iters):
            if time.time() > deadline:
                break
            w, q = self._spectrum()
            p = np.maximum(_wht(q) / self.size, 1e-13)
            g = _wht(freq / p) / self.size * q
            grad_w = -(g.sum() - _wht(g)[self.masks]) / 2
            # gradient of the negative log likelihood, with a tiny L1 penalty
            grad = (-grad_w + 3e-6) * w
            self.t += 1
            self.m1 = 0.9 * self.m1 + 0.1 * grad
            self.m2 = 0.99 * self.m2 + 0.01 * grad * grad
            mh = self.m1 / (1 - 0.9 ** self.t)
            vh = self.m2 / (1 - 0.99 ** self.t)
            step = lr * (1.0 if i < iters * 0.6 else 0.3)
            self.v -= step * mh / (np.sqrt(vh) + 1e-9)
            self.v = np.clip(self.v, -16.0, 0.0)


def _train_mlp(x, y, all_x, deadline, seed=0):
    rng = np.random.default_rng(seed)
    nd = x.shape[1]
    sizes = [nd, 128, 128, 1]
    params = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        params.append((rng.standard_normal((a, b)) / np.sqrt(a)).astype(np.float32))
        params.append(np.zeros(b, dtype=np.float32))
    params[-1] -= 4.0
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    xs = x.astype(np.float32) * 2 - 1
    ys = y.astype(np.float32)
    batch, epochs, t = 512, 14, 0
    for ep in range(epochs):
        if time.time() > deadline:
            break
        order = rng.permutation(len(xs))
        lr = 3e-3 * (1 - ep / epochs) + 1e-4
        for s in range(0, len(xs) - batch + 1, batch):
            idx = order[s:s + batch]
            xb, yb = xs[idx], ys[idx]
            W1, b1, W2, b2, W3, b3 = params
            h1 = np.tanh(xb @ W1 + b1)
            h2 = np.tanh(h1 @ W2 + b2)
            z = np.clip(h2 @ W3 + b3, -30, 30)[:, 0]
            dz = ((1 / (1 + np.exp(-z)) - yb) / batch)[:, None]
            g3 = h2.T @ dz
            d2 = (dz @ W3.T) * (1 - h2 * h2)
            g2 = h1.T @ d2
            d1 = (d2 @ W2.T) * (1 - h1 * h1)
            g1 = xb.T @ d1
            grads = [g1, d1.sum(0), g2, d2.sum(0), g3, dz.sum(0)]
            t += 1
            corr = lr * np.sqrt(1 - 0.99 ** t) / (1 - 0.9 ** t)
            for p, g, mi, vi in zip(params, grads, m, v):
                mi *= 0.9
                mi += 0.1 * g
                vi *= 0.99
                vi += 0.01 * g * g
                p -= corr * mi / (np.sqrt(vi) + 1e-8)
    W1, b1, W2, b2, W3, b3 = params
    h = all_x.astype(np.float32) * 2 - 1
    h = np.tanh(h @ W1 + b1)
    h = np.tanh(h @ W2 + b2)
    z = np.clip(h @ W3 + b3, -30, 30)[:, 0].astype(np.float64)
    return 1 / (1 + np.exp(-z))


def solve():
    start = time.time()
    circuit = stim.Circuit(CIRCUIT)
    nd = circuit.num_detectors
    data = stim.read_shot_data_file(
        path=TRAIN_PATH, format="b8", num_detectors=nd, num_observables=1
    )
    n = len(data)
    weights = 1 << np.arange(nd + 1, dtype=np.int64)
    keys = data.astype(np.int64) @ weights
    half = 1 << nd

    split = int(n * 0.8)
    train_counts = np.bincount(keys[:split], minlength=2 * half).astype(np.float64)
    val_counts = np.bincount(keys[split:], minlength=2 * half).astype(np.float64)

    model = _ErrorModel(circuit, nd)
    model.fit(train_counts / split, 600, 0.08, start + 45)
    p = model.probs()
    dem_post = p[half:] / (p[:half] + p[half:])

    all_x = ((np.arange(half)[:, None] >> np.arange(nd)) & 1).astype(bool)
    mlp_post = _train_mlp(data[:split, :nd], data[:split, nd], all_x, start + 75)

    # choose the blend of the two models and the count prior strength on held-out data
    n0, n1 = train_counts[:half], train_counts[half:]
    best = None
    for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
        prior = np.clip((1 - lam) * dem_post + lam * mlp_post, 1e-7, 1 - 1e-7)
        for alpha in (3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 1e6):
            post = (n1 + alpha * prior) / (n0 + n1 + alpha)
            post = np.clip(post, 1e-7, 1 - 1e-7)
            loss = -(val_counts[half:] @ np.log(post)
                     + val_counts[:half] @ np.log1p(-post))
            if best is None or loss < best[0]:
                best = (loss, lam, alpha)
    _, lam, alpha = best

    # refine the error model on all the data
    counts = train_counts + val_counts
    model.fit(counts / n, 150, 0.03, start + 95)
    p = model.probs()
    dem_post = p[half:] / (p[:half] + p[half:])
    prior = (1 - lam) * dem_post + lam * mlp_post
    post = (counts[half:] + alpha * prior) / (counts[:half] + counts[half:] + alpha)
    table = post > 0.5

    def decode(dets):
        idx = np.asarray(dets, dtype=np.int64) @ weights[:nd]
        return table[idx]

    return decode
