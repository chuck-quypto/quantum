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


def _wht_inplace(a):
    """Unnormalized Walsh-Hadamard transform, in place, on a 1-D array of length 2^n."""
    n = a.size
    h = 1
    while h < n:
        v = a.reshape(-1, 2, h)
        x = v[:, 0, :]
        y = v[:, 1, :]
        x += y          # x' = x + y
        y *= -2.0
        y += x          # y' = x' - 2y = x - y
        h *= 2
    return a


def solve():
    dem = stim.Circuit(CIRCUIT).detector_error_model().flattened()
    n = dem.num_detectors
    size = 1 << n

    # h[m] = sum over mechanisms with detector mask m of log(1-2p) * (-1)^(flips observable 0)
    h = np.zeros(size, dtype=np.float64)
    total_c = 0.0
    for inst in dem:
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        mask = 0
        obs = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                mask ^= 1 << t.val
            elif t.is_logical_observable_id():
                if t.val == 0:
                    obs ^= 1
        c = float(np.log1p(-2.0 * p))
        total_c += c
        h[mask] += -c if obs else c

    # Fourier transform of the joint (syndrome, observable) distribution at
    # frequencies (k, observable bit = 1):
    #   F[k] = prod_i (1-2p_i)^{parity(m_i.k) xor L_i} = exp((C - WHT(h)[k]) / 2)
    _wht_inplace(h)
    np.subtract(total_c, h, out=h)
    h *= 0.5
    np.exp(h, out=h)

    # D[s] = P(s, L=0) - P(s, L=1) = WHT(F)[s] / 2^n
    _wht_inplace(h)
    np.abs(h, out=h)
    s = float(h.sum()) / size

    # failure = sum_s min(P(s,0), P(s,1)) = (1 - sum_s |D[s]|) / 2
    return (1.0 - s) / 2.0


if __name__ == "__main__":
    print(solve())
