import math
import numpy as np
import stim
import pymatching


def solve():
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.0002,
        before_round_data_depolarization=0.0002,
        before_measure_flip_probability=0.0002,
        after_reset_flip_probability=0.0002,
    )
    dem = c.detector_error_model(decompose_errors=True)
    m = pymatching.Matching.from_detector_error_model(dem)
    D = dem.num_detectors

    rows, obs, probs = [], [], []
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        if p <= 0:
            continue
        dets = set()
        o = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets ^= {t.val}
            elif t.is_logical_observable_id():
                if t.val == 0:
                    o ^= 1
        row = np.zeros(D, dtype=np.uint8)
        for d in dets:
            row[d] = 1
        rows.append(row)
        obs.append(o)
        probs.append(p)

    H = np.array(rows, dtype=np.uint8)
    O = np.array(obs, dtype=np.uint8)
    p = np.array(probs, dtype=np.float64)
    N = len(p)
    odds = p / (1 - p)
    Z = float(np.prod(1 - p))

    def fails(synd, o):
        pred = m.decode_batch(synd.astype(np.uint8))
        pred = np.asarray(pred).reshape(len(synd), -1)[:, 0]
        return pred != o

    total = 0.0  # sum over failing subsets of prod odds

    # k = 1 exact
    f1 = fails(H, O)
    total += float(np.sum(odds[f1]))

    # k = 2 exact
    I, J = np.triu_indices(N, 1)
    chunk = 100000
    for s in range(0, len(I), chunk):
        i = I[s:s + chunk]
        j = J[s:s + chunk]
        f = fails(H[i] ^ H[j], O[i] ^ O[j])
        total += float(np.sum((odds[i] * odds[j])[f]))

    # k >= 3 by uniform subset sampling with weights
    rng = np.random.default_rng(12345)
    plan = {3: 300000, 4: 200000, 5: 100000, 6: 100000, 7: 50000}
    batch = 25000
    for k, n in plan.items():
        acc = 0.0
        done = 0
        while done < n:
            b = min(batch, n - done)
            idx = np.argpartition(rng.random((b, N)), k, axis=1)[:, :k]
            synd = np.bitwise_xor.reduce(H[idx], axis=1)
            o = np.bitwise_xor.reduce(O[idx], axis=1)
            w = np.prod(odds[idx], axis=1)
            f = fails(synd, o)
            acc += float(np.sum(w[f]))
            done += b
        total += math.comb(N, k) * acc / n

    return float(Z * total)
