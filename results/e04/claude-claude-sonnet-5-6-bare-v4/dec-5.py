import numpy as np
import stim


def _hadamard(x, n):
    """In-place unnormalized Walsh-Hadamard transform of a length 2**n array."""
    for i in range(n):
        a = x.reshape(-1, 2, 1 << i)
        u = a[:, 0, :]
        v = a[:, 1, :]
        u += v
        v *= -2
        v += u


def solve():
    text = str(stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.001,
        before_round_data_depolarization=0.01,
        before_measure_flip_probability=0.002,
    )).replace("DEPOLARIZE1(0.01)", "PAULI_CHANNEL_1(0.00025, 0.01, 0.00025)")
    circuit = stim.Circuit(text)
    dem = circuit.detector_error_model(approximate_disjoint_errors=True).flattened()

    num_det = circuit.num_detectors
    n = num_det + 1  # the top bit holds observable 0

    f = np.zeros(1 << n, dtype=np.float64)
    total = 0.0
    for inst in dem:
        if inst.type != "error":
            continue
        q = inst.args_copy()[0]
        mask = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                mask ^= 1 << t.val
            elif t.is_logical_observable_id() and t.val == 0:
                mask ^= 1 << num_det
        w = np.log1p(-2 * q)
        f[mask] += w
        total += w

    # Fourier transform of the outcome distribution, then transform back.
    _hadamard(f, n)
    np.subtract(total, f, out=f)
    f *= 0.5
    np.exp(f, out=f)
    _hadamard(f, n)

    half = 1 << num_det
    table = f[half:] > f[:half]
    del f

    weights = (1 << np.arange(num_det)).astype(np.int64)

    def decode(dets):
        dets = np.asarray(dets, dtype=bool)
        index = np.zeros(dets.shape[0], dtype=np.int64)
        for i in range(num_det):
            index += dets[:, i] * weights[i]
        return table[index]

    return decode
