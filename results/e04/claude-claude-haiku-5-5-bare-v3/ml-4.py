"""Exact maximum-likelihood failure probability for observable 0.

Method: the decoder's failure probability is sum over syndromes s of
min(P(s, L=0), P(s, L=1)). The joint distribution of (detector syndrome,
observable flip) is built exactly by convolving each independent DEM error
mechanism into a dense distribution over 2^(num_detectors + 1) states. Each
step is a non-negative mix of old values, so there is no cancellation.
"""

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


def solve() -> float:
    circuit = stim.Circuit(CIRCUIT)
    dem = circuit.detector_error_model()

    d = dem.num_detectors
    n_states = 1 << (d + 1)  # low d bits: detector syndrome, bit d: observable 0
    obs_bit = 1 << d

    idx = np.arange(n_states, dtype=np.int64)
    dist = np.zeros(n_states, dtype=np.float64)
    dist[0] = 1.0

    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = float(inst.args_copy()[0])
        if p == 0.0:
            continue

        mask = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                mask ^= 1 << t.val
            elif t.is_logical_observable_id() and t.val == 0:
                mask ^= obs_bit

        if mask == 0:
            continue

        # Independent mechanism: unchanged with prob 1-p, flipped by mask with prob p.
        dist = (1.0 - p) * dist + p * dist[idx ^ mask]

    p_obs0 = dist[:obs_bit]
    p_obs1 = dist[obs_bit:]

    # ML decoder fails on syndrome s with probability min(P(s,0), P(s,1)).
    return float(np.sum(np.minimum(p_obs0, p_obs1)))
