import numpy as np
import stim

# Ties (and differences below numerical noise, ~1e-18 here) are treated as a tie.
# A tie guesses 0, as the spec requires.
_TIE_TOL = 1e-16


def _parity(x, bits):
    """Bitwise parity of each entry of integer array x, using only the low `bits` bits."""
    out = np.zeros(x.shape, dtype=np.uint8)
    for b in range(bits):
        out ^= ((x >> b) & 1).astype(np.uint8)
    return out


def _fourier_of_dem(dem, n):
    """
    Walsh-Hadamard transform of the joint distribution of (detectors, observable 0).

    Bit j < D is detector j; bit D is observable 0. Each independent error
    mechanism with mask m and probability p contributes the factor
    (1 - 2p) when f.m is odd, and 1 otherwise. The result is F_hat(f), unnormalized.
    """
    L = n // 2
    nhi = n - L
    lo_mask = (1 << L) - 1
    obs_bit = n - 1

    F = np.ones(1 << n, dtype=np.float64)
    F2 = F.reshape(1 << nhi, 1 << L)  # row = high bits, column = low bits
    ar_lo = np.arange(1 << L, dtype=np.int64)
    ar_hi = np.arange(1 << nhi, dtype=np.int64)

    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = float(inst.args_copy()[0])
        mask = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                mask ^= 1 << t.val
            elif t.is_logical_observable_id() and t.val == 0:
                mask ^= 1 << obs_bit
        if mask == 0:
            continue
        c = 1.0 - 2.0 * p
        m_lo = mask & lo_mask
        m_hi = mask >> L
        # parity(f & mask) = parity(lo & m_lo) xor parity(hi & m_hi)
        vlo = _parity(ar_lo & m_lo, L).astype(bool)
        vhi = _parity(ar_hi & m_hi, nhi).astype(bool)
        sign = np.logical_xor.outer(vhi, vlo)
        np.multiply(F2, c, out=F2, where=sign)
    return F


def _wht_inplace(a):
    """Unnormalized Walsh-Hadamard transform, in place. Length must be a power of 2."""
    n = a.size
    h = 1
    while h < n:
        x = a.reshape(-1, 2, h)
        u = x[:, 0, :].copy()
        x[:, 0, :] += x[:, 1, :]
        np.subtract(u, x[:, 1, :], out=x[:, 1, :])
        h *= 2
    return a


def _joint_distribution(dem, n):
    """Return P(x) for x = detectors | (observable0 << D), as a float64 array of length 2^n."""
    F = _fourier_of_dem(dem, n)
    _wht_inplace(F)
    F *= 1.0 / (1 << n)
    return F


def solve() -> float:
    c_assumed = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.002,
        before_round_data_depolarization=0.002,
        before_measure_flip_probability=0.002,
        after_reset_flip_probability=0.002,
    )
    c_true = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.004,
        before_round_data_depolarization=0.004,
        before_measure_flip_probability=0.004,
        after_reset_flip_probability=0.004,
    )

    dem_a = c_assumed.detector_error_model()
    dem_t = c_true.detector_error_model()

    D = dem_a.num_detectors
    assert dem_t.num_detectors == D
    n = D + 1
    half = 1 << D

    # Decoder: guess observable 0 = 1 iff P_assumed(d, 1) > P_assumed(d, 0).
    Pa = _joint_distribution(dem_a, n)
    P0a = Pa[:half]
    P1a = Pa[half:]
    guess_is_one = (P1a - P0a) > _TIE_TOL
    del Pa, P0a, P1a

    # Truth: wrong when observable != guess.
    Pt = _joint_distribution(dem_t, n)
    Pt0 = Pt[:half]
    Pt1 = Pt[half:]
    p_wrong = float(np.sum(Pt1[~guess_is_one]) + np.sum(Pt0[guess_is_one]))
    return p_wrong


if __name__ == "__main__":
    print(solve())
