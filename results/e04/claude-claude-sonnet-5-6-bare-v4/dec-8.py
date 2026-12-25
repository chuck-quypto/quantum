import time
import numpy as np
import stim
import pymatching


def solve():
    start = time.time()
    circuit = stim.Circuit(CIRCUIT)
    nd = circuit.num_detectors
    dets, obs = stim.read_shot_data_file(
        path=TRAIN_PATH, format="b8", num_detectors=nd,
        num_observables=1, separate_observables=True)

    powers = 1 << np.arange(nd, dtype=np.int64)
    size = 1 << nd
    idx = dets.astype(np.int64) @ powers
    n = np.bincount(idx, minlength=size).astype(np.float64)
    k = np.bincount(idx, weights=obs[:, 0].astype(np.float64), minlength=size)

    all_x = ((np.arange(size)[:, None] >> np.arange(nd)) & 1).astype(bool)
    matching = pymatching.Matching.from_detector_error_model(
        circuit.detector_error_model(decompose_errors=True))
    mwpm = matching.decode_batch(all_x)[:, 0].astype(np.float32)

    # Features: detectors, neighbouring-pair products, and the matching prediction.
    x = all_x.astype(np.float32)
    coords = circuit.get_detector_coordinates()
    pairs = [
        x[:, i] * x[:, j]
        for i in range(nd) for j in range(i + 1, nd)
        if abs(coords[i][0] - coords[j][0]) <= 2 and abs(coords[i][1] - coords[j][1]) <= 1
    ]
    sign = 2 * mwpm - 1
    feats = np.column_stack([2 * x - 1, sign] + pairs).astype(np.float32)
    offset = 3.0 * sign

    seen = np.flatnonzero(n)
    X = feats[seen]
    off = offset[seen]
    N = n[seen].astype(np.float32)
    K = k[seen].astype(np.float32)
    total = N.sum()

    def forward(params, inp):
        W1, b1, W2, b2, W3, b3 = params
        h1 = np.maximum(inp @ W1 + b1, 0)
        h2 = np.maximum(h1 @ W2 + b2, 0)
        return h1, h2, h2 @ W3 + b3

    def sigmoid(z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def train(seed, deadline, steps=900):
        rng = np.random.default_rng(seed)
        dims = [X.shape[1], 96, 64]
        params = []
        for a, b in zip(dims[:-1], dims[1:]):
            params.append((rng.standard_normal((a, b)) * np.sqrt(2 / a)).astype(np.float32))
            params.append(np.zeros(b, np.float32))
        params.append(np.zeros(dims[-1], np.float32))
        params.append(np.zeros((), np.float32))
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        for t in range(1, steps + 1):
            if time.time() > deadline:
                break
            W1, b1, W2, b2, W3, b3 = params
            h1, h2, z = forward(params, X)
            g = (N * sigmoid(z + off) - K) / total
            g3 = h2.T @ g
            d2 = np.outer(g, W3) * (h2 > 0)
            g2 = h1.T @ d2
            d1 = (d2 @ W2.T) * (h1 > 0)
            g1 = X.T @ d1
            grads = [g1, d1.sum(0), g2, d2.sum(0), g3, g.sum()]
            lr = 0.01 * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * t / steps)))
            for i, gr in enumerate(grads):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.99 * v[i] + 0.01 * gr * gr
                mh = m[i] / (1 - 0.9 ** t)
                vh = v[i] / (1 - 0.99 ** t)
                decay = 0.03 * params[i] if params[i].ndim else 0
                params[i] = params[i] - lr * (mh / (np.sqrt(vh) + 1e-7) + decay)
        return params

    prob = np.zeros(size)
    count = 0
    for seed in range(3):
        if seed and time.time() - start > 55:
            break
        params = train(seed, start + 30 * (seed + 1))
        out = np.concatenate([
            forward(params, feats[i:i + 8192])[2] for i in range(0, size, 8192)])
        prob += sigmoid(out + offset)
        count += 1
    prob /= count

    # Blend the smooth model with the observed frequencies of each syndrome.
    strength = 30.0
    table = (k + strength * prob) / (n + strength) > 0.5

    def decoder(detectors):
        return table[np.asarray(detectors, dtype=np.int64) @ powers]

    return decoder
