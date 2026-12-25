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


def _wht(x):
    """In-place unnormalized Walsh-Hadamard transform."""
    h = 1
    n = x.shape[0]
    while h < n:
        v = x.reshape(-1, 2, h)
        d = v[:, 0, :] - v[:, 1, :]
        v[:, 0, :] += v[:, 1, :]
        v[:, 1, :] = d
        h *= 2


def solve():
    # Maximum-likelihood decoding by a full lookup table over all 2^24 syndromes.
    # For each syndrome s we need the sign of D(s) = P(s, obs=0) - P(s, obs=1).
    # Its Walsh transform is a product over the independent error mechanisms of
    # (1 - 2p) whenever parity(k & s_mech) xor obs_mech is odd, and 1 otherwise.
    dem = _circuit().detector_error_model(
        decompose_errors=False, approximate_disjoint_errors=True
    )
    n = dem.num_detectors

    weights = np.zeros(1 << n, dtype=np.float64)
    total = 0.0
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        if p <= 0:
            continue
        mask = 0
        obs = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                mask ^= 1 << t.val
            elif t.is_logical_observable_id() and t.val == 0:
                obs ^= 1
        w = np.log(1.0 - 2.0 * p)
        total += w
        weights[mask] += -w if obs else w

    _wht(weights)
    # log F(k) = sum_m w_m * (1 - (-1)^(obs_m + k.s_m)) / 2
    np.subtract(total, weights, out=weights)
    weights *= 0.5
    np.exp(weights, out=weights)
    _wht(weights)
    table = weights < 0
    del weights

    powers = np.left_shift(np.int64(1), np.arange(n, dtype=np.int64))

    def decoder(dets):
        dets = np.asarray(dets, dtype=bool)
        idx = np.zeros(dets.shape[0], dtype=np.int64)
        for i in range(n):
            idx += dets[:, i] * powers[i]
        return table[idx]

    return decoder
