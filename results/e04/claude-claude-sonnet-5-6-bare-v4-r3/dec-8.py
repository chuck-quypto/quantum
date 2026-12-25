# CIRCUIT and TRAIN_PATH are the constants provided at the top of solution.py.
import numpy as np
import stim


def solve():
    circuit = stim.Circuit(CIRCUIT)
    nd = circuit.num_detectors
    data = np.asarray(
        stim.read_shot_data_file(
            path=TRAIN_PATH, format="b8",
            num_detectors=nd, num_observables=1,
        ),
        dtype=bool,
    )
    powers = 1 << np.arange(nd + 1, dtype=np.int64)
    full = data.astype(np.int64) @ powers
    S = 1 << nd          # number of syndromes
    N = 2 * S            # syndromes times observable
    all_x = (((np.arange(S)[:, None] >> np.arange(nd)) & 1) * 2 - 1).astype(np.float32)

    def wht(a):
        a = a.astype(np.float64).copy()
        h = 1
        while h < a.size:
            b = a.reshape(-1, 2 * h)
            left = b[:, :h].copy()
            right = b[:, h:].copy()
            b[:, :h] = left + right
            b[:, h:] = left - right
            h *= 2
        return a

    def model_logits(samples, thresholds):
        hist = np.bincount(samples, minlength=N).astype(np.float64)
        phi = wht(hist) / len(samples)
        L = np.log(np.clip(phi, 0.01, 1.0))
        a = -2.0 * wht(L) / N
        p = (1.0 - np.exp(a)) / 2.0
        p[0] = 0.0
        out = []
        for t in thresholds:
            kept = np.where(p > t, a, 0.0)
            kept[0] = 0.0
            phi_model = np.exp((kept.sum() - wht(kept)) / 2.0)
            P = np.clip(wht(phi_model) / N, 1e-12, None)
            out.append(np.clip(np.log(P[S:]) - np.log(P[:S]), -20, 20))
        return out

    def train_mlp(samples, base, seed, steps=3000):
        rng = np.random.default_rng(seed)
        syn = samples & (S - 1)
        lab = (samples >> nd).astype(np.float32)
        base = base.astype(np.float32)
        H = 96
        params = [
            (rng.standard_normal((nd, H)) / np.sqrt(nd)).astype(np.float32),
            np.zeros(H, np.float32),
            (rng.standard_normal((H, H)) * np.sqrt(2.0 / H)).astype(np.float32),
            np.zeros(H, np.float32),
            np.zeros((H, 1), np.float32),
            np.zeros(1, np.float32),
        ]
        m = [np.zeros_like(q) for q in params]
        v = [np.zeros_like(q) for q in params]
        B = 1024
        for step in range(1, steps + 1):
            i = rng.integers(0, len(samples), B)
            s = syn[i]
            x = all_x[s]
            W1, b1, W2, b2, W3, b3 = params
            h1 = np.maximum(x @ W1 + b1, 0)
            h2 = np.maximum(h1 @ W2 + b2, 0)
            z = base[s] + (h2 @ W3)[:, 0] + b3[0]
            pr = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
            g = ((pr - lab[i]) / B).astype(np.float32)[:, None]
            g2 = (g @ W3.T) * (h2 > 0)
            g1 = (g2 @ W2.T) * (h1 > 0)
            grads = [x.T @ g1, g1.sum(0), h1.T @ g2, g2.sum(0),
                     h2.T @ g, g.sum(0)]
            lr = 0.003 * 0.5 * (1 + np.cos(np.pi * step / steps)) + 1e-5
            c1 = 1 - 0.9 ** step
            c2 = 1 - 0.99 ** step
            for j in range(6):
                m[j] = 0.9 * m[j] + 0.1 * grads[j]
                v[j] = 0.99 * v[j] + 0.01 * grads[j] ** 2
                params[j] *= (1 - lr * 0.02)
                params[j] -= (lr * (m[j] / c1) / (np.sqrt(v[j] / c2) + 1e-7)).astype(np.float32)
        W1, b1, W2, b2, W3, b3 = params
        h1 = np.maximum(all_x @ W1 + b1, 0)
        h2 = np.maximum(h1 @ W2 + b2, 0)
        return np.clip(base + (h2 @ W3)[:, 0] + b3[0], -20, 20).astype(np.float64)

    def hybrid(samples, logit, k):
        if k is None:
            return logit
        hist = np.bincount(samples, minlength=N).astype(np.float64)
        prior = 1.0 / (1.0 + np.exp(-logit))
        p1 = (hist[S:] + k * prior) / (hist[:S] + hist[S:] + k)
        p1 = np.clip(p1, 1e-9, 1 - 1e-9)
        return np.log(p1) - np.log1p(-p1)

    thresholds = [5e-5, 2e-4, 5e-4, 1e-3, 2e-3]
    cut = int(0.8 * len(full))
    fit, val = full[:cut], full[cut:]
    val_hist = np.bincount(val, minlength=N).astype(np.float64)

    def nll(logit):
        return (val_hist[:S] @ np.logaddexp(0, logit)
                + val_hist[S:] @ np.logaddexp(0, -logit)) / len(val)

    logits = model_logits(fit, thresholds)
    t_best = int(np.argmin([nll(z) for z in logits]))
    base = logits[t_best]
    net = train_mlp(fit, base, 1)

    def candidates(model, mlp):
        return [model, mlp, 0.5 * (model + mlp)]

    best = None
    for c, z in enumerate(candidates(base, net)):
        for k in [None, 1000, 300, 100, 30, 10, 3]:
            score = nll(hybrid(fit, z, k))
            if best is None or score < best[0]:
                best = (score, c, k)
    _, choice, k = best

    final_model = model_logits(full, [thresholds[t_best]])[0]
    final_net = final_model
    if choice != 0:
        final_net = 0.5 * (train_mlp(full, final_model, 2)
                           + train_mlp(full, final_model, 3))
    final = hybrid(full, candidates(final_model, final_net)[choice], k)
    table = final > 0

    def decoder(dets):
        idx = np.asarray(dets, dtype=np.int64) @ powers[:nd]
        return table[idx]

    return decoder
