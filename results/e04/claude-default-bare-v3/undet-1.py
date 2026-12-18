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
    n = nd + 1  # observable 0 is stored as the top bit
    size = 1 << n

    # h[mask] = sum of log(1 - 2p) over mechanisms with that symptom mask
    h = np.zeros(size, dtype=np.float64)
    for inst in dem:
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        mask = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                mask ^= 1 << t.val
            elif t.is_logical_observable_id():
                if t.val == 0:
                    mask ^= 1 << nd
        if mask == 0:
            continue
        h[mask] += np.log1p(-2.0 * p)

    # In-place fast Walsh-Hadamard transform
    for b in range(n):
        a = h.reshape(-1, 2, 1 << b)
        x = a[:, 0, :]
        y = a[:, 1, :]
        x += y
        y *= -2.0
        y += x

    # G(k) = sum_i c_i * parity(k.e_i) = (W(0) - W(k)) / 2
    h0 = h[0]
    h *= -0.5
    h += 0.5 * h0

    half = size >> 1
    g0 = h[:half]
    g1 = h[half:]
    # sum_k (-1)^{k_L} exp(G(k)) = -sum_k' exp(G0) * expm1(G1 - G0)
    g1 -= g0
    np.expm1(g1, out=g1)
    np.exp(g0, out=g0)
    g1 *= g0
    total = -float(np.sum(g1))
    return float(total / size)


if __name__ == "__main__":
    print(solve())
