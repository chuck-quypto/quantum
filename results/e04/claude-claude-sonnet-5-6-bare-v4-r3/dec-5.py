import numpy as np
import stim


def _wht(x):
    """In-place unnormalized Walsh-Hadamard transform of a length-2^n array."""
    h = 1
    n = x.size
    while h < n:
        a = x.reshape(-1, 2, h)
        lo = a[:, 0, :]
        hi = a[:, 1, :]
        lo += hi          # lo = u + v
        hi *= -2.0
        hi += lo          # hi = u - v
        h *= 2


def solve():
    """Exact maximum-likelihood decoder built from the detector error model."""
    base = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.001,
        before_round_data_depolarization=0.01,
        before_measure_flip_probability=0.002,
    )
    c = stim.Circuit(
        str(base).replace("DEPOLARIZE1(0.01)", "PAULI_CHANNEL_1(0.00025, 0.01, 0.00025)")
    )
    dem = c.detector_error_model(approximate_disjoint_errors=True).flattened()
    nd = c.num_detectors
    size = 1 << (nd + 1)  # bit nd holds the logical observable

    weights = np.zeros(size, dtype=np.float64)
    total = 0.0
    for inst in dem:
        if inst.type != "error":
            continue
        q = inst.args_copy()[0]
        mask = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                mask ^= 1 << t.val
            elif t.is_logical_observable_id():
                mask ^= 1 << nd
        w = np.log1p(-2.0 * q)
        weights[mask] += w
        total += w

    # Fourier coefficient at k is exp(sum of w over mechanisms with odd overlap with k).
    _wht(weights)
    weights *= -0.5
    weights += 0.5 * total
    np.exp(weights, out=weights)
    _wht(weights)  # joint distribution, up to a constant factor

    half = 1 << nd
    table = weights[half:] > weights[:half]
    del weights

    powers = (1 << np.arange(nd)).astype(np.int64)

    def decode(dets):
        dets = np.asarray(dets, dtype=bool)
        idx = np.zeros(dets.shape[0], dtype=np.int64)
        for i in range(nd):
            idx += dets[:, i] * powers[i]
        return table[idx]

    return decode
