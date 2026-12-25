import numpy as np
import stim


def _butterflies(x, start, stop):
    """In-place Walsh-Hadamard butterflies on bits start..stop-1 of the index."""
    for bit in range(start, stop):
        a = x.reshape(-1, 2, 1 << bit)
        lo = a[:, 0, :]
        hi = a[:, 1, :]
        lo += hi
        hi *= -2.0
        hi += lo


def _wht(x, nbits):
    # Transform the low bits block by block to stay in cache, then the high bits.
    low = min(nbits, 16)
    for block in x.reshape(-1, 1 << low):
        _butterflies(block, 0, low)
    _butterflies(x, low, nbits)


def solve():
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

    n = c.num_detectors
    nbits = n + 1  # the top bit is observable 0
    size = 1 << nbits

    x = np.zeros(size, dtype=np.float64)
    total = 0.0
    for inst in dem:
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        mask = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                mask ^= 1 << t.val
            elif t.is_logical_observable_id() and t.val == 0:
                mask ^= 1 << n
        weight = np.log1p(-2.0 * p)
        x[mask] += weight
        total += weight

    # The Fourier transform of the error distribution is a product over mechanisms.
    # Its logarithm is (total - WHT(weights)) / 2.
    _wht(x, nbits)
    np.subtract(total, x, out=x)
    x *= 0.5
    np.exp(x, out=x)
    # Inverse transform. The overall 1/size factor does not affect comparisons.
    _wht(x, nbits)

    half = 1 << n
    table = x[half:] > x[:half]
    del x

    def decode(dets):
        dets = np.asarray(dets, dtype=bool)
        packed = np.packbits(dets, axis=1, bitorder="little")
        index = np.zeros(dets.shape[0], dtype=np.int64)
        for k in range(packed.shape[1]):
            index |= packed[:, k].astype(np.int64) << (8 * k)
        return table[index]

    return decode
