import numpy as np
import stim


def _make_circuit():
    base = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.001,
        before_round_data_depolarization=0.01,
        before_measure_flip_probability=0.002,
    )
    return stim.Circuit(
        str(base).replace("DEPOLARIZE1(0.01)", "PAULI_CHANNEL_1(0.00025, 0.01, 0.00025)")
    )


def _butterflies(a, first_bit, last_bit):
    """In-place Walsh-Hadamard butterflies on the bits [first_bit, last_bit)."""
    for bit in range(first_bit, last_bit):
        v = a.reshape(-1, 2, 1 << bit)
        x = v[:, 0, :]
        y = v[:, 1, :]
        x += y
        y *= -2.0
        y += x


def _wht(a, nbits):
    low = min(nbits, 15)
    # Low bits are processed block by block so that each block stays in cache.
    for start in range(0, a.size, 1 << low):
        _butterflies(a[start:start + (1 << low)], 0, low)
    _butterflies(a, low, nbits)


def solve():
    circuit = _make_circuit()
    dem = circuit.detector_error_model(approximate_disjoint_errors=True).flattened()
    n = circuit.num_detectors
    nbits = n + 1

    table = np.zeros(1 << nbits, dtype=np.float64)
    total = 0.0
    for inst in dem:
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        mask = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                mask ^= 1 << t.val
            elif t.is_logical_observable_id():
                mask ^= 1 << (n + t.val)
        w = np.log1p(-2.0 * p)
        table[mask] += w
        total += w

    # Fourier transform of the error distribution, then transform back.
    _wht(table, nbits)
    np.subtract(total, table, out=table)
    table *= 0.5
    np.exp(table, out=table)
    _wht(table, nbits)

    half = 1 << n
    prediction = table[half:] > table[:half]
    del table

    def decoder(detectors):
        detectors = np.asarray(detectors, dtype=bool)
        index = np.zeros(detectors.shape[0], dtype=np.int64)
        for k in range(n):
            index |= detectors[:, k].astype(np.int64) << k
        return prediction[index]

    return decoder
