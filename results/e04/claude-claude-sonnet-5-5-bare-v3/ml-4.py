import numpy as np
import stim

CIRCUIT = """
R 0 1 2 3 4 5 6
DEPOLARIZE1(0.01) 0 1 2 3 4 5 6
MPP(0.005) Z0*Z1*Z2*Z3 Z1*Z2*Z4*Z5 Z2*Z3*Z5*Z6 X0*X1*X2*X3 X1*X2*X4*X5 X2*X3*X5*X6
DETECTOR rec[-6]
DETECTOR rec[-5]
DETECTOR rec[-4]
DEPOLARIZE1(0.01) 0 1 2 3 4 5 6
MPP(0.005) Z0*Z1*Z2*Z3 Z1*Z2*Z4*Z5 Z2*Z3*Z5*Z6 X0*X1*X2*X3 X1*X2*X4*X5 X2*X3*X5*X6
DETECTOR rec[-6] rec[-12]
DETECTOR rec[-5] rec[-11]
DETECTOR rec[-4] rec[-10]
DETECTOR rec[-3] rec[-9]
DETECTOR rec[-2] rec[-8]
DETECTOR rec[-1] rec[-7]
DEPOLARIZE1(0.01) 0 1 2 3 4 5 6
MPP(0.005) Z0*Z1*Z2*Z3 Z1*Z2*Z4*Z5 Z2*Z3*Z5*Z6 X0*X1*X2*X3 X1*X2*X4*X5 X2*X3*X5*X6
DETECTOR rec[-6] rec[-12]
DETECTOR rec[-5] rec[-11]
DETECTOR rec[-4] rec[-10]
DETECTOR rec[-3] rec[-9]
DETECTOR rec[-2] rec[-8]
DETECTOR rec[-1] rec[-7]
M 0 1 2 3 4 5 6
DETECTOR rec[-7] rec[-6] rec[-5] rec[-4] rec[-13]
DETECTOR rec[-6] rec[-5] rec[-3] rec[-2] rec[-12]
DETECTOR rec[-5] rec[-4] rec[-2] rec[-1] rec[-11]
OBSERVABLE_INCLUDE(0) rec[-7] rec[-6] rec[-5] rec[-4] rec[-3] rec[-2] rec[-1]
"""


def _wht(a, n):
    a = a.copy()
    for i in range(n):
        a = a.reshape(-1, 2, 2 ** i)
        x = a[:, 0, :] + a[:, 1, :]
        y = a[:, 0, :] - a[:, 1, :]
        a = np.stack([x, y], axis=1).reshape(-1)
    return a.reshape(-1)


def solve():
    dem = stim.Circuit(CIRCUIT).detector_error_model().flattened()
    nd = dem.num_detectors
    n = nd + 1  # observable 0 is the top bit
    size = 1 << n
    k = np.arange(size, dtype=np.int64)

    # Merge errors with identical masks (XOR-combine probabilities).
    merged = {}
    for inst in dem:
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        mask = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                mask ^= 1 << t.val
            elif t.is_logical_observable_id():
                if t.val == 0:
                    mask ^= 1 << nd
        if mask == 0:
            continue
        q = merged.get(mask, 0.0)
        merged[mask] = q * (1 - p) + p * (1 - q)

    F = np.ones(size, dtype=np.float64)
    for mask, p in merged.items():
        par = np.zeros(size, dtype=np.int64)
        b = 0
        m = mask
        while m:
            if m & 1:
                par ^= (k >> b) & 1
            m >>= 1
            b += 1
        F *= np.where(par == 1, 1.0 - 2.0 * p, 1.0)

    P = _wht(F, n) / size
    P = P.reshape(2, 1 << nd)
    return float(np.minimum(P[0], P[1]).sum())


if __name__ == "__main__":
    print(solve())
