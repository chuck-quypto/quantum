import numpy as np
import stim


def _circuit():
    return stim.Circuit(
        str(
            stim.Circuit.generated(
                "surface_code:rotated_memory_x",
                distance=3,
                rounds=3,
                after_clifford_depolarization=0.001,
                before_round_data_depolarization=0.01,
                before_measure_flip_probability=0.002,
            )
        ).replace("DEPOLARIZE1(0.01)", "PAULI_CHANNEL_1(0.00025, 0.01, 0.00025)")
    )


def _fwht(a):
    """In-place unnormalised Walsh-Hadamard transform."""
    h = 1
    while h < a.size:
        x = a.reshape(-1, 2, h)
        diff = x[:, 0] - x[:, 1]
        x[:, 0] += x[:, 1]
        x[:, 1] = diff
        h *= 2


def solve():
    # Maximum-likelihood decoding over the full syndrome space (24 detectors).
    # D(s) = P(s, obs=0) - P(s, obs=1) is computed with Walsh-Hadamard
    # transforms, and the prediction is simply D(s) < 0.
    c = _circuit()
    n = c.num_detectors
    dem = c.detector_error_model(
        decompose_errors=False, approximate_disjoint_errors=True
    ).flattened()

    a = np.zeros(1 << n, dtype=np.float64)
    total = 0.0
    for inst in dem:
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        mask = 0
        obs = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                mask ^= 1 << t.val
            elif t.is_logical_observable_id() and t.val == 0:
                obs ^= 1
        half = 0.5 * np.log1p(-2.0 * p)
        total += half
        a[mask] += -half if obs else half

    # Log of the characteristic function with the observable bit set.
    _fwht(a)
    np.subtract(total, a, out=a)
    np.exp(a, out=a)
    # Transform back (up to a positive scale) to get D(s).
    _fwht(a)
    table = a < 0
    del a

    weights = np.left_shift(np.int64(1), np.arange(n, dtype=np.int64))

    def decode(dets):
        dets = np.asarray(dets, dtype=np.bool_)
        idx = dets.astype(np.int64) @ weights
        return table[idx]

    return decode
