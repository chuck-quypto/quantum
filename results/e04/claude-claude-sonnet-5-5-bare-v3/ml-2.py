import numpy as np
import stim


def _circuit(p):
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=3,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


def _wht(x):
    n = x.size
    h = 1
    while h < n:
        a = x.reshape(-1, 2, h)
        u = a[:, 0, :].copy()
        v = a[:, 1, :]
        a[:, 0, :] = u + v
        np.subtract(u, v, out=v)
        h *= 2
    return x


def _mechanisms(dem, nd):
    mech = {}
    for inst in dem.flattened():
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
        if mask == 0 or p <= 0:
            continue
        if mask in mech:
            q = mech[mask]
            mech[mask] = q * (1 - p) + p * (1 - q)
        else:
            mech[mask] = p
    return mech


def _distribution(mech, nd):
    size = 1 << (nd + 1)
    w = np.zeros(size, dtype=np.float64)
    total = 0.0
    for m, p in mech.items():
        lw = np.log1p(-2 * p)
        w[m] += lw
        total += lw
    _wht(w)
    # log F(s) = (total - What(s)) / 2
    np.subtract(total, w, out=w)
    w *= 0.5
    np.exp(w, out=w)
    _wht(w)
    w /= size
    return w


def solve():
    c_assumed = _circuit(0.002)
    c_true = _circuit(0.004)
    dem_a = c_assumed.detector_error_model()
    dem_t = c_true.detector_error_model()
    nd = dem_a.num_detectors
    assert nd == dem_t.num_detectors

    pa = _distribution(_mechanisms(dem_a, nd), nd)
    half = 1 << nd
    guess = pa[half:] > pa[:half]
    del pa

    pt = _distribution(_mechanisms(dem_t, nd), nd)
    err = np.where(guess, pt[:half], pt[half:])
    return float(err.sum())


if __name__ == "__main__":
    print(solve())
