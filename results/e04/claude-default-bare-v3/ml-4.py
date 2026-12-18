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


def solve():
    dem = stim.Circuit(CIRCUIT).detector_error_model().flattened()
    n = dem.num_detectors
    obs_bit = 1 << n

    # Collect (probability, bitmask) for every independent error mechanism.
    errors = []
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
                    mask ^= obs_bit
            # separators are ignored
        errors.append((p, mask))

    # Exact joint distribution over (syndrome, observable flip).
    size = 1 << (n + 1)
    dist = np.zeros(size, dtype=np.float64)
    dist[0] = 1.0
    idx = np.arange(size, dtype=np.int64)
    for p, mask in errors:
        if mask == 0:
            continue
        dist = (1.0 - p) * dist + p * dist[idx ^ mask]

    # ML decoder picks the likelier observable value for each syndrome;
    # it fails with the probability of the less likely one.
    p0 = dist[: 1 << n]
    p1 = dist[1 << n:]
    return float(np.minimum(p0, p1).sum())


if __name__ == "__main__":
    print(solve())
