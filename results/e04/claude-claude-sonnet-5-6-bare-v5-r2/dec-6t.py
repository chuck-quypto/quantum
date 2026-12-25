import numpy as np
import stim

CIRCUIT = """
R 0 1 2 3 4 5 6 7 8 9 10 11 12 13
DEPOLARIZE1(0.01) 0 1 2 3 4 5 6 7 8 9 10 11 12 13
MPP(0.005) Z0*Z1*Z2*Z3 Z1*Z2*Z4*Z5 Z2*Z3*Z5*Z6 X0*X1*X2*X3 X1*X2*X4*X5 X2*X3*X5*X6 Z7*Z8*Z9*Z10 Z8*Z9*Z11*Z12 Z9*Z10*Z12*Z13 X7*X8*X9*X10 X8*X9*X11*X12 X9*X10*X12*X13
DETECTOR rec[-12]
DETECTOR rec[-6]
DETECTOR rec[-11]
DETECTOR rec[-5]
DETECTOR rec[-10]
DETECTOR rec[-4]
CX 0 7 1 8 2 9 3 10 4 11 5 12 6 13
DEPOLARIZE2(0.01) 0 7 1 8 2 9 3 10 4 11 5 12 6 13
DEPOLARIZE1(0.01) 0 1 2 3 4 5 6 7 8 9 10 11 12 13
MPP(0.005) Z0*Z1*Z2*Z3 Z1*Z2*Z4*Z5 Z2*Z3*Z5*Z6 X0*X1*X2*X3 X1*X2*X4*X5 X2*X3*X5*X6 Z7*Z8*Z9*Z10 Z8*Z9*Z11*Z12 Z9*Z10*Z12*Z13 X7*X8*X9*X10 X8*X9*X11*X12 X9*X10*X12*X13
DETECTOR rec[-12] rec[-24]
DETECTOR rec[-6] rec[-18] rec[-24]
DETECTOR rec[-9] rec[-21] rec[-15]
DETECTOR rec[-3] rec[-15]
DETECTOR rec[-11] rec[-23]
DETECTOR rec[-5] rec[-17] rec[-23]
DETECTOR rec[-8] rec[-20] rec[-14]
DETECTOR rec[-2] rec[-14]
DETECTOR rec[-10] rec[-22]
DETECTOR rec[-4] rec[-16] rec[-22]
DETECTOR rec[-7] rec[-19] rec[-13]
DETECTOR rec[-1] rec[-13]
CX 0 7 1 8 2 9 3 10 4 11 5 12 6 13
DEPOLARIZE2(0.01) 0 7 1 8 2 9 3 10 4 11 5 12 6 13
DEPOLARIZE1(0.01) 0 1 2 3 4 5 6 7 8 9 10 11 12 13
MPP(0.005) Z0*Z1*Z2*Z3 Z1*Z2*Z4*Z5 Z2*Z3*Z5*Z6 X0*X1*X2*X3 X1*X2*X4*X5 X2*X3*X5*X6 Z7*Z8*Z9*Z10 Z8*Z9*Z11*Z12 Z9*Z10*Z12*Z13 X7*X8*X9*X10 X8*X9*X11*X12 X9*X10*X12*X13
DETECTOR rec[-12] rec[-24]
DETECTOR rec[-6] rec[-18] rec[-24]
DETECTOR rec[-9] rec[-21] rec[-15]
DETECTOR rec[-3] rec[-15]
DETECTOR rec[-11] rec[-23]
DETECTOR rec[-5] rec[-17] rec[-23]
DETECTOR rec[-8] rec[-20] rec[-14]
DETECTOR rec[-2] rec[-14]
DETECTOR rec[-10] rec[-22]
DETECTOR rec[-4] rec[-16] rec[-22]
DETECTOR rec[-7] rec[-19] rec[-13]
DETECTOR rec[-1] rec[-13]
M 0 1 2 3 4 5 6 7 8 9 10 11 12 13
DETECTOR rec[-14] rec[-13] rec[-12] rec[-11] rec[-26]
DETECTOR rec[-13] rec[-12] rec[-10] rec[-9] rec[-25]
DETECTOR rec[-12] rec[-11] rec[-9] rec[-8] rec[-24]
DETECTOR rec[-7] rec[-6] rec[-5] rec[-4] rec[-20]
DETECTOR rec[-6] rec[-5] rec[-3] rec[-2] rec[-19]
DETECTOR rec[-5] rec[-4] rec[-2] rec[-1] rec[-18]
OBSERVABLE_INCLUDE(0) rec[-14] rec[-13] rec[-12] rec[-11] rec[-10] rec[-9] rec[-8]
OBSERVABLE_INCLUDE(1) rec[-7] rec[-6] rec[-5] rec[-4] rec[-3] rec[-2] rec[-1]
"""


def solve():
    """Exact maximum-likelihood decoder using a round-by-round transfer method."""
    dem = stim.Circuit(CIRCUIT).detector_error_model(flatten_loops=True)

    # Detector ranges for the four detector rounds.
    starts = [0, 6, 18, 30, 36]
    round_of = [r for r in range(4) for _ in range(starts[r + 1] - starts[r])]

    def bits(dets, r):
        return sum(1 << (d - starts[r]) for d in dets if round_of[d] == r)

    first, middle, last = [], [], []
    for inst in dem:
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        dets, obs = set(), 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets ^= {t.val}
            elif t.is_logical_observable_id():
                obs ^= 1 << t.val
        rounds = {round_of[d] for d in dets}
        if rounds <= {0, 1}:
            # index layout: obs (2 bits), round-1 flips (12), round-0 flips (6)
            first.append((obs | bits(dets, 1) << 2 | bits(dets, 0) << 14, p))
        elif rounds == {1, 2}:
            middle.append((bits(dets, 1), bits(dets, 2), obs, p))
        elif rounds <= {2, 3}:
            # index layout: obs (2 bits), round-2 flips (12), round-3 flips (6)
            last.append((obs | bits(dets, 2) << 2 | bits(dets, 3) << 14, p))
        else:
            raise ValueError("unexpected error mechanism")

    def table(mechanisms):
        index = np.arange(1 << 20)
        dist = np.zeros(1 << 20)
        dist[0] = 1.0
        for mask, p in mechanisms:
            dist = (1 - p) * dist + p * dist[index ^ mask]
        return dist.reshape(64, 4096, 4).astype(np.float32)

    A = table(first)
    G = table(last)

    # Joint distribution of the mechanisms linking rounds 1 and 2.
    keys = np.zeros(1, dtype=np.int64)  # obs | b << 2 | a << 14
    q = np.ones(1)
    for a, b, obs, p in middle:
        mask = obs | b << 2 | a << 14
        all_keys = np.concatenate([keys, keys ^ mask])
        all_q = np.concatenate([q * (1 - p), q * p])
        keys, inverse = np.unique(all_keys, return_inverse=True)
        q = np.bincount(inverse, weights=all_q)
    mid_a = keys >> 14
    mid_b = (keys >> 2) & 4095
    mid_o = keys & 3
    q = q.astype(np.float32)

    A_flat = A.reshape(-1, 4)
    G_flat = G.reshape(-1, 4)
    # Apply any observable flip of the middle mechanisms to the first half.
    obs_perm = mid_o[:, None] ^ np.arange(4)[None, :]

    def decoder(detectors):
        det = np.asarray(detectors, dtype=np.int64)
        packed = det @ (np.int64(1) << np.arange(36, dtype=np.int64))
        unique, inverse = np.unique(packed, return_inverse=True)
        d0 = unique & 63
        d1 = (unique >> 6) & 4095
        d2 = (unique >> 18) & 4095
        d3 = (unique >> 30) & 63
        result = np.zeros(len(unique), dtype=np.int64)
        has_obs = bool(mid_o.any())
        batch = 32
        for s in range(0, len(unique), batch):
            e = slice(s, s + batch)
            ia = (d0[e, None] << 12) + (d1[e, None] ^ mid_a[None, :])
            ig = (d3[e, None] << 12) + (d2[e, None] ^ mid_b[None, :])
            if has_obs:
                left = A_flat[ia[:, :, None], obs_perm[None, :, :]]
            else:
                left = np.take(A_flat, ia, axis=0)
            left *= q[None, :, None]
            right = np.take(G_flat, ig, axis=0)
            joint = np.matmul(left.transpose(0, 2, 1), right)
            score = np.stack(
                [sum(joint[:, i, i ^ o] for i in range(4)) for o in range(4)],
                axis=1,
            )
            result[e] = np.argmax(score, axis=1)
        pred = result[inverse.ravel()]
        return np.stack([pred & 1, pred >> 1], axis=1).astype(bool)

    return decoder
