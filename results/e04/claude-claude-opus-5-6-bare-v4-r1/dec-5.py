import numpy as np
import stim


def _build_circuit():
    text = str(stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.001,
        before_round_data_depolarization=0.01,
        before_measure_flip_probability=0.002,
    ))
    return stim.Circuit(text.replace(
        "DEPOLARIZE1(0.01)", "PAULI_CHANNEL_1(0.00025, 0.01, 0.00025)"))


def _wht(x, n):
    # Each pass transforms the top index bit and moves it to the bottom,
    # so the original bit order is restored after n passes.
    for _ in range(n):
        x = x.reshape(2, -1)
        y = np.empty((x.shape[1], 2), dtype=np.float64)
        np.add(x[0], x[1], out=y[:, 0])
        np.subtract(x[0], x[1], out=y[:, 1])
        x = y.reshape(-1)
    return x


def solve():
    # Maximum-likelihood decoding by full enumeration of the 2^24 syndromes.
    # D(s) = P(s, obs=0) - P(s, obs=1) is computed with Walsh-Hadamard
    # transforms over all independent error mechanisms, including those that
    # flip more than two detectors (Y errors).
    circuit = _build_circuit()
    n = circuit.num_detectors
    dem = circuit.detector_error_model(
        decompose_errors=False, approximate_disjoint_errors=True).flattened()

    w = np.zeros(1 << n, dtype=np.float64)
    total = 0.0
    for inst in dem:
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        if p <= 0:
            continue
        idx = 0
        obs = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                idx ^= 1 << t.val
            elif t.is_logical_observable_id() and t.val == 0:
                obs ^= 1
        l = float(np.log1p(-2.0 * p))
        total += l
        w[idx] += -l if obs else l

    # Fourier coefficients of the joint distribution with the observable
    # character switched on.
    f = _wht(w, n)
    del w
    np.subtract(total, f, out=f)
    f *= 0.5
    np.exp(f, out=f)

    diff = _wht(f, n)
    del f
    table = diff < 0
    del diff

    weights = np.left_shift(np.int64(1), np.arange(n, dtype=np.int64))

    def decode(dets):
        dets = np.asarray(dets, dtype=bool)
        index = dets.astype(np.int64) @ weights
        return table[index]

    return decode
