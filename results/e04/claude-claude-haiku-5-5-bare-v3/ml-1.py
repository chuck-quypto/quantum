import numpy as np
import stim


def solve() -> float:
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.004,
        before_round_data_depolarization=0.004,
        before_measure_flip_probability=0.004,
        after_reset_flip_probability=0.004,
    )
    dem = circuit.detector_error_model(decompose_errors=False)

    k = circuit.num_detectors  # detector bits: 0..k-1
    obs_bit = k                # observable 0 is bit k
    m = k + 1
    size = 1 << m
    u = np.arange(size, dtype=np.int64)

    # Walsh-Hadamard transform of the joint distribution of (detectors, obs0).
    # For an independent error with probability p and signature x, the
    # transform value at u is (1 - 2p) if <u, x> is odd, else 1.
    f = np.ones(size, dtype=np.float64)
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = float(inst.args_copy()[0])
        x_bits = []
        for t in inst.targets_copy():
            if t.is_separator():
                continue
            if t.is_relative_detector_id():
                x_bits.append(t.val)
            elif t.is_logical_observable_id() and t.val == 0:
                x_bits.append(obs_bit)
        if not x_bits or p == 0.0:
            continue
        sign = np.zeros(size, dtype=np.int64)
        for b in x_bits:
            sign ^= (u >> b) & 1
        f *= np.where(sign == 1, 1.0 - 2.0 * p, 1.0)

    # Inverse WHT (unnormalized WHT followed by division by 2^m).
    h = f
    step = 1
    while step < size:
        h = h.reshape(-1, 2, step)
        a = h[:, 0, :].copy()
        b = h[:, 1, :].copy()
        h[:, 0, :] = a + b
        h[:, 1, :] = a - b
        h = h.reshape(size)
        step *= 2
    joint = h / size  # joint[y] = P(detectors = y & mask, obs0 = y >> k)

    half = 1 << k
    p_obs0 = joint[:half]
    p_obs1 = joint[half:]

    # ML decoder picks the more likely observable value for each syndrome;
    # its failure probability is the mass of the less likely one.
    failure = float(np.sum(np.minimum(p_obs0, p_obs1)))
    return failure
