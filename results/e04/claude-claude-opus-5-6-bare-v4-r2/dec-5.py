import numpy as np
import stim


def _circuit():
    text = str(
        stim.Circuit.generated(
            "surface_code:rotated_memory_x",
            distance=3,
            rounds=3,
            after_clifford_depolarization=0.001,
            before_round_data_depolarization=0.01,
            before_measure_flip_probability=0.002,
        )
    )
    return stim.Circuit(
        text.replace("DEPOLARIZE1(0.01)", "PAULI_CHANNEL_1(0.00025, 0.01, 0.00025)")
    )


def _wht(a):
    """Unnormalized Walsh-Hadamard transform of a length 2**25 vector."""
    h = np.array([[1.0]])
    for _ in range(5):
        h = np.block([[h, h], [h, -h]])
    # Each pass transforms the top 5 index bits and rotates them to the bottom,
    # so five passes transform all 25 bits and restore the original order.
    for _ in range(5):
        a = (a.reshape(32, -1).T @ h).reshape(-1)
    return a


def solve():
    """Exact maximum-likelihood lookup decoder.

    The joint distribution over (24 detectors, observable) is computed from all
    error mechanisms, including hyperedges, through its Walsh spectrum.
    """
    dem = _circuit().detector_error_model(
        decompose_errors=False, approximate_disjoint_errors=True
    )
    num_det = dem.num_detectors
    obs_bit = 24
    if num_det > obs_bit:
        raise ValueError("too many detectors for the lookup table")

    w = np.zeros(1 << 25, dtype=np.float64)
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        mask = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                mask ^= 1 << t.val
            elif t.is_logical_observable_id() and t.val == 0:
                mask ^= 1 << obs_bit
        if mask:
            w[mask] += np.log1p(-2.0 * inst.args_copy()[0])

    # Walsh spectrum: chi(s) = prod_e (1 - 2 p_e)^(s.e mod 2)
    total = w.sum()
    chi = _wht(w)
    del w
    np.subtract(total, chi, out=chi)
    chi *= 0.5
    np.exp(chi, out=chi)

    # The inverse transform gives probabilities up to a constant factor.
    prob = _wht(chi)
    del chi
    half = 1 << obs_bit
    table = prob[half:] > prob[:half]
    del prob

    weights = np.left_shift(np.int64(1), np.arange(num_det, dtype=np.int64))

    def decode(dets):
        dets = np.asarray(dets, dtype=np.bool_)
        out = np.empty(dets.shape[0], dtype=np.bool_)
        step = 50000
        for i in range(0, dets.shape[0], step):
            idx = dets[i:i + step].astype(np.int64) @ weights
            out[i:i + step] = table[idx]
        return out

    return decode
