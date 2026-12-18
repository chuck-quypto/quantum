import numpy as np
import stim


def _wht(x):
    """Unnormalized Walsh-Hadamard transform of a length 2^n float64 array."""
    n = x.size
    # low 8 bits via a dense 256x256 Hadamard matrix (BLAS)
    k = 8
    while (1 << k) > n:
        k -= 1
    H = np.array([[1.0]])
    H2 = np.array([[1.0, 1.0], [1.0, -1.0]])
    for _ in range(k):
        H = np.kron(H2, H)
    blk = 1 << k
    y = np.empty_like(x)
    x2 = x.reshape(-1, blk)
    y2 = y.reshape(-1, blk)
    step = max(1, (1 << 20) // blk)
    for i in range(0, x2.shape[0], step):
        y2[i:i + step] = x2[i:i + step] @ H
    x = y
    h = blk
    while h < n:
        a = x.reshape(-1, 2, h)
        t = a[:, 0, :] - a[:, 1, :]
        a[:, 0, :] += a[:, 1, :]
        a[:, 1, :] = t
        del t
        h *= 2
    return x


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
    nbits = nd + 1  # observable 0 is the top bit
    N = 1 << nbits

    g = np.zeros(N, dtype=np.float64)
    A = 0.0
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
        a = 0.5 * np.log1p(-2.0 * p)
        g[mask] += a
        A += a

    # log F[s] = sum_i log(1-2p_i) * (1 - chi_{m_i}(s)) / 2 = A - WHT(g)[s]
    F = _wht(g)
    del g
    np.subtract(A, F, out=F)
    np.exp(F, out=F)

    P = _wht(F)
    del F
    half = N >> 1
    m = np.minimum(P[:half], P[half:])
    np.maximum(m, 0.0, out=m)
    return float(m.sum() / N)


if __name__ == "__main__":
    print(solve())
