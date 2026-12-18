import numpy as np
import stim


def solve():
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.004,
        before_round_data_depolarization=0.004,
        before_measure_flip_probability=0.004,
        after_reset_flip_probability=0.004,
    )
    dem = c.detector_error_model().flattened()
    nd = dem.num_detectors
    n = nd + 1  # last bit = observable 0

    # Sparse function g(m) = sum of log(1-2p) over mechanisms with symptom mask m
    g = {}
    for inst in dem:
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        mask = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                mask ^= 1 << t.val
            elif t.is_logical_observable_id() and t.val == 0:
                mask ^= 1 << nd
        w = np.log1p(-2.0 * p)
        g[mask] = g.get(mask, 0.0) + w

    size = 1 << n
    x = np.zeros(size, dtype=np.float64)
    total_w = 0.0
    for m, w in g.items():
        x[m] += w
        total_w += w

    # Walsh-Hadamard transform in place
    h = 1
    while h < size:
        v = x.reshape(-1, 2, h)
        a = v[:, 0, :].copy()
        b = v[:, 1, :]
        v[:, 0, :] = a + b
        v[:, 1, :] = a - b
        h <<= 1

    # L(s) = (total_w - G(s)) / 2 ; F = exp(L)
    x *= -0.5
    x += total_w * 0.5
    np.exp(x, out=x)

    f = x.reshape(2, -1)
    return float((f[0].sum() - f[1].sum()) / size)
