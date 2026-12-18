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
    obs_bit = nd
    n = nd + 1

    # Merge mechanisms with identical symptoms (independent XOR combination).
    mech = {}
    for inst in dem:
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        m = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                m ^= 1 << t.val
            elif t.is_logical_observable_id():
                if t.val == 0:
                    m ^= 1 << obs_bit
        if m == 0 or p <= 0:
            continue
        q = mech.get(m, 0.0)
        mech[m] = q * (1 - p) + p * (1 - q)

    lbits = n // 2
    hbits = n - lbits
    H = 1 << hbits
    L = 1 << lbits
    hidx = np.arange(H)
    lidx = np.arange(L)

    a = np.zeros((H, L), dtype=np.float64)
    a[0, 0] = 1.0

    for m, p in mech.items():
        mh = m >> lbits
        ml = m & (L - 1)
        b = a[hidx ^ mh] if mh else a
        if ml:
            b = b[:, lidx ^ ml]
        a = (1 - p) * a + p * b
        del b

    flat = a.reshape(2, 1 << nd)
    return float(np.minimum(flat[0], flat[1]).sum())


if __name__ == "__main__":
    print(solve())
