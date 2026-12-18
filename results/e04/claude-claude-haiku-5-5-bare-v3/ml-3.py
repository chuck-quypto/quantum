import numpy as np
import stim

CIRCUIT = """
QUBIT_COORDS(1, 1) 1
QUBIT_COORDS(2, 0) 2
QUBIT_COORDS(3, 1) 3
QUBIT_COORDS(5, 1) 5
QUBIT_COORDS(1, 3) 8
QUBIT_COORDS(2, 2) 9
QUBIT_COORDS(3, 3) 10
QUBIT_COORDS(4, 2) 11
QUBIT_COORDS(5, 3) 12
QUBIT_COORDS(6, 2) 13
QUBIT_COORDS(0, 4) 14
QUBIT_COORDS(1, 5) 15
QUBIT_COORDS(2, 4) 16
QUBIT_COORDS(3, 5) 17
QUBIT_COORDS(4, 4) 18
QUBIT_COORDS(5, 5) 19
QUBIT_COORDS(4, 6) 25
RX 1 3 5 8 10 12 15 17 19
Z_ERROR(0.004) 1 3 5 8 10 12 15 17 19
R 2 9 11 13 14 16 18 25
X_ERROR(0.004) 2 9 11 13 14 16 18 25
TICK
H 2 11 16 25
DEPOLARIZE1(0.0002) 2 11 16 25 1 3 5 8 9 10 12 13 14 15 17 18 19
TICK
H 3 17 12 14 9 18
DEPOLARIZE1(0.0002) 3 17 12 14 9 18 1 2 5 8 10 11 13 15 16 19 25
TICK
CZ 2 3 16 17 11 12 15 14 10 9 19 18
DEPOLARIZE2(0.002) 2 3 16 17 11 12 15 14 10 9 19 18
DEPOLARIZE1(0.0002) 1 5 8 13 25
TICK
H 3 17 12 14 9 18
DEPOLARIZE1(0.0002) 3 17 12 14 9 18 1 2 5 8 10 11 13 15 16 19 25
TICK
H 1 15 10 14 9 18
DEPOLARIZE1(0.0002) 1 15 10 14 9 18 2 3 5 8 11 12 13 16 17 19 25
TICK
CZ 2 1 16 15 11 10 8 14 3 9 12 18
DEPOLARIZE2(0.002) 2 1 16 15 11 10 8 14 3 9 12 18
DEPOLARIZE1(0.0002) 5 13 17 19 25
TICK
H 1 15 10 14 9 18
DEPOLARIZE1(0.0002) 1 15 10 14 9 18 2 3 5 8 11 12 13 16 17 19 25
TICK
H 10 5 19 9 18 13
DEPOLARIZE1(0.0002) 10 5 19 9 18 13 1 2 3 8 11 12 14 15 16 17 25
TICK
CZ 16 10 11 5 25 19 8 9 17 18 12 13
DEPOLARIZE2(0.002) 16 10 11 5 25 19 8 9 17 18 12 13
DEPOLARIZE1(0.0002) 1 2 3 14 15
TICK
H 10 5 19 9 18 13
DEPOLARIZE1(0.0002) 10 5 19 9 18 13 1 2 3 8 11 12 14 15 16 17 25
TICK
H 8 3 17 9 18 13
DEPOLARIZE1(0.0002) 8 3 17 9 18 13 1 2 5 10 11 12 14 15 16 19 25
TICK
CZ 16 8 11 3 25 17 1 9 10 18 5 13
DEPOLARIZE2(0.002) 16 8 11 3 25 17 1 9 10 18 5 13
DEPOLARIZE1(0.0002) 2 12 14 15 19
TICK
H 8 3 17 9 18 13
DEPOLARIZE1(0.0002) 8 3 17 9 18 13 1 2 5 10 11 12 14 15 16 19 25
TICK
H 2 11 16 25
DEPOLARIZE1(0.0002) 2 11 16 25 1 3 5 8 9 10 12 13 14 15 17 18 19
TICK
X_ERROR(0.01) 2 9 11 13 14 16 18 25
MR 2 9 11 13 14 16 18 25
X_ERROR(0.004) 2 9 11 13 14 16 18 25
DETECTOR(2, 0, 0) rec[-8]
DETECTOR(2, 4, 0) rec[-3]
DETECTOR(4, 2, 0) rec[-6]
DETECTOR(4, 6, 0) rec[-1]
DEPOLARIZE1(0.004) 1 3 5 8 10 12 15 17 19
TICK
H 2 11 16 25
DEPOLARIZE1(0.0002) 2 11 16 25 1 3 5 8 9 10 12 13 14 15 17 18 19
TICK
H 3 17 12 14 9 18
DEPOLARIZE1(0.0002) 3 17 12 14 9 18 1 2 5 8 10 11 13 15 16 19 25
TICK
CZ 2 3 16 17 11 12 15 14 10 9 19 18
DEPOLARIZE2(0.002) 2 3 16 17 11 12 15 14 10 9 19 18
DEPOLARIZE1(0.0002) 1 5 8 13 25
TICK
H 3 17 12 14 9 18
DEPOLARIZE1(0.0002) 3 17 12 14 9 18 1 2 5 8 10 11 13 15 16 19 25
TICK
H 1 15 10 14 9 18
DEPOLARIZE1(0.0002) 1 15 10 14 9 18 2 3 5 8 11 12 13 16 17 19 25
TICK
CZ 2 1 16 15 11 10 8 14 3 9 12 18
DEPOLARIZE2(0.002) 2 1 16 15 11 10 8 14 3 9 12 18
DEPOLARIZE1(0.0002) 5 13 17 19 25
TICK
H 1 15 10 14 9 18
DEPOLARIZE1(0.0002) 1 15 10 14 9 18 2 3 5 8 11 12 13 16 17 19 25
TICK
H 10 5 19 9 18 13
DEPOLARIZE1(0.0002) 10 5 19 9 18 13 1 2 3 8 11 12 14 15 16 17 25
TICK
CZ 16 10 11 5 25 19 8 9 17 18 12 13
DEPOLARIZE2(0.002) 16 10 11 5 25 19 8 9 17 18 12 13
DEPOLARIZE1(0.0002) 1 2 3 14 15
TICK
H 10 5 19 9 18 13
DEPOLARIZE1(0.0002) 10 5 19 9 18 13 1 2 3 8 11 12 14 15 16 17 25
TICK
H 8 3 17 9 18 13
DEPOLARIZE1(0.0002) 8 3 17 9 18 13 1 2 5 10 11 12 14 15 16 19 25
TICK
CZ 16 8 11 3 25 17 1 9 10 18 5 13
DEPOLARIZE2(0.002) 16 8 11 3 25 17 1 9 10 18 5 13
DEPOLARIZE1(0.0002) 2 12 14 15 19
TICK
H 8 3 17 9 18 13
DEPOLARIZE1(0.0002) 8 3 17 9 18 13 1 2 5 10 11 12 14 15 16 19 25
TICK
H 2 11 16 25
DEPOLARIZE1(0.0002) 2 11 16 25 1 3 5 8 9 10 12 13 14 15 17 18 19
TICK
X_ERROR(0.01) 2 9 11 13 14 16 18 25
MR 2 9 11 13 14 16 18 25
X_ERROR(0.004) 2 9 11 13 14 16 18 25
DETECTOR(2, 0, 1) rec[-8] rec[-16]
DETECTOR(2, 2, 1) rec[-7] rec[-15]
DETECTOR(4, 2, 1) rec[-6] rec[-14]
DETECTOR(6, 2, 1) rec[-5] rec[-13]
DETECTOR(0, 4, 1) rec[-4] rec[-12]
DETECTOR(2, 4, 1) rec[-3] rec[-11]
DETECTOR(4, 4, 1) rec[-2] rec[-10]
DETECTOR(4, 6, 1) rec[-1] rec[-9]
DEPOLARIZE1(0.004) 1 3 5 8 10 12 15 17 19
TICK
H 2 11 16 25
DEPOLARIZE1(0.0002) 2 11 16 25 1 3 5 8 9 10 12 13 14 15 17 18 19
TICK
H 3 17 12 14 9 18
DEPOLARIZE1(0.0002) 3 17 12 14 9 18 1 2 5 8 10 11 13 15 16 19 25
TICK
CZ 2 3 16 17 11 12 15 14 10 9 19 18
DEPOLARIZE2(0.002) 2 3 16 17 11 12 15 14 10 9 19 18
DEPOLARIZE1(0.0002) 1 5 8 13 25
TICK
H 3 17 12 14 9 18
DEPOLARIZE1(0.0002) 3 17 12 14 9 18 1 2 5 8 10 11 13 15 16 19 25
TICK
H 1 15 10 14 9 18
DEPOLARIZE1(0.0002) 1 15 10 14 9 18 2 3 5 8 11 12 13 16 17 19 25
TICK
CZ 2 1 16 15 11 10 8 14 3 9 12 18
DEPOLARIZE2(0.002) 2 1 16 15 11 10 8 14 3 9 12 18
DEPOLARIZE1(0.0002) 5 13 17 19 25
TICK
H 1 15 10 14 9 18
DEPOLARIZE1(0.0002) 1 15 10 14 9 18 2 3 5 8 11 12 13 16 17 19 25
TICK
H 10 5 19 9 18 13
DEPOLARIZE1(0.0002) 10 5 19 9 18 13 1 2 3 8 11 12 14 15 16 17 25
TICK
CZ 16 10 11 5 25 19 8 9 17 18 12 13
DEPOLARIZE2(0.002) 16 10 11 5 25 19 8 9 17 18 12 13
DEPOLARIZE1(0.0002) 1 2 3 14 15
TICK
H 10 5 19 9 18 13
DEPOLARIZE1(0.0002) 10 5 19 9 18 13 1 2 3 8 11 12 14 15 16 17 25
TICK
H 8 3 17 9 18 13
DEPOLARIZE1(0.0002) 8 3 17 9 18 13 1 2 5 10 11 12 14 15 16 19 25
TICK
CZ 16 8 11 3 25 17 1 9 10 18 5 13
DEPOLARIZE2(0.002) 16 8 11 3 25 17 1 9 10 18 5 13
DEPOLARIZE1(0.0002) 2 12 14 15 19
TICK
H 8 3 17 9 18 13
DEPOLARIZE1(0.0002) 8 3 17 9 18 13 1 2 5 10 11 12 14 15 16 19 25
TICK
H 2 11 16 25
DEPOLARIZE1(0.0002) 2 11 16 25 1 3 5 8 9 10 12 13 14 15 17 18 19
TICK
X_ERROR(0.01) 2 9 11 13 14 16 18 25
MR 2 9 11 13 14 16 18 25
X_ERROR(0.004) 2 9 11 13 14 16 18 25
DETECTOR(2, 0, 2) rec[-8] rec[-16]
DETECTOR(2, 2, 2) rec[-7] rec[-15]
DETECTOR(4, 2, 2) rec[-6] rec[-14]
DETECTOR(6, 2, 2) rec[-5] rec[-13]
DETECTOR(0, 4, 2) rec[-4] rec[-12]
DETECTOR(2, 4, 2) rec[-3] rec[-11]
DETECTOR(4, 4, 2) rec[-2] rec[-10]
DETECTOR(4, 6, 2) rec[-1] rec[-9]
Z_ERROR(0.01) 1 3 5 8 10 12 15 17 19
MX 1 3 5 8 10 12 15 17 19
DETECTOR(2, 0, 3) rec[-8] rec[-9] rec[-17]
DETECTOR(2, 4, 3) rec[-2] rec[-3] rec[-5] rec[-6] rec[-12]
DETECTOR(4, 2, 3) rec[-4] rec[-5] rec[-7] rec[-8] rec[-15]
DETECTOR(4, 6, 3) rec[-1] rec[-2] rec[-10]
OBSERVABLE_INCLUDE(0) rec[-3] rec[-6] rec[-9]
"""


def _walsh_hadamard_inplace(a: np.ndarray) -> np.ndarray:
    """Unnormalized in-place Walsh-Hadamard transform of a contiguous 1D array."""
    n = a.shape[0]
    h = 1
    while h < n:
        v = a.reshape(-1, 2, h)
        x = v[:, 0, :]
        y = v[:, 1, :]
        t = x - y
        x += y
        y[...] = t
        h *= 2
    return a


def solve() -> float:
    """
    Exact failure probability of the maximum-likelihood decoder for observable 0.

    Method: the detector/observable outcome is an XOR of independent error
    mechanisms. Its characteristic function F(u) = E[(-1)^(u.X)] factorizes as
    prod_i (1 - 2 p_i)^[u.v_i odd], which is computed in log space and inverted
    with a Walsh-Hadamard transform over all 2^(D+1) outcomes. The
    maximum-likelihood failure probability is sum_s min(P(s, obs=0), P(s, obs=1)).
    """
    circuit = stim.Circuit(CIRCUIT)
    dem = circuit.detector_error_model()

    num_det = dem.num_detectors
    n_bits = num_det + 1  # bit 0: observable 0; bit j+1: detector j
    size = 1 << n_bits

    # g[v] accumulates log(1 - 2p) for error mechanisms whose effect mask is v.
    g = np.zeros(size, dtype=np.float64)
    total_w = 0.0

    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = float(inst.args_copy()[0])
        if p <= 0.0:
            continue
        factor = 1.0 - 2.0 * p
        if factor <= 0.0:
            raise ValueError("Error probability >= 0.5 is not supported by this solver.")
        w = np.log(factor)

        mask = 0
        for t in inst.targets_copy():
            if t.is_separator():
                continue
            if t.is_relative_detector_id():
                mask ^= 1 << (t.val + 1)
            elif t.is_logical_observable_id() and t.val == 0:
                mask ^= 1

        g[mask] += w
        total_w += w

    # Walsh-Hadamard transform of g gives H(u) = sum_v g(v) (-1)^(u.v).
    # Then sum_v g(v) [u.v odd] = (total_w - H(u)) / 2, so F(u) = exp((total_w - H(u)) / 2).
    _walsh_hadamard_inplace(g)
    log_f = (total_w - g) * 0.5
    del g

    f = np.exp(log_f)
    del log_f

    # Inverse transform: P(x) = 2^-n * sum_u (-1)^(u.x) F(u).
    _walsh_hadamard_inplace(f)
    f /= size

    # Index = (syndrome << 1) | observable, so pairs along the last axis share a syndrome.
    pairs = f.reshape(-1, 2)
    failure = np.minimum(pairs[:, 0], pairs[:, 1]).sum()

    return float(failure)
