import numpy as np
import stim
from concurrent.futures import ThreadPoolExecutor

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
    dem = stim.Circuit(CIRCUIT).detector_error_model().flattened()

    # Detectors sensitive to X errors (Z-type checks); only these sectors
    # can flip the Z-basis observables.
    offsets = (0, 1, 4, 5, 8, 9)
    z_dets = set(range(6)) | {6 + o for o in offsets} | {18 + o for o in offsets} | set(range(30, 36))

    # Marginalise the error model onto the Z-type detectors and observables.
    mechanisms = {}
    for inst in dem:
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        dets, obs = set(), 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                if t.val in z_dets:
                    dets ^= {t.val}
            elif t.is_logical_observable_id():
                obs ^= 1 << t.val
        key = (tuple(sorted(dets)), obs)
        if key == ((), 0):
            continue
        q = mechanisms.get(key, 0.0)
        mechanisms[key] = q * (1 - p) + p * (1 - q)

    order = sorted(mechanisms, key=lambda k: (k[0][0] if k[0] else -1, k[0][-1] if k[0] else -1))
    last_use = {}
    for i, (dets, _) in enumerate(order):
        for d in dets:
            last_use[d] = i

    # Compile the elimination schedule. Bits 0 and 1 hold the observables.
    schedule = []
    active = [None, None]
    for i, key in enumerate(order):
        dets, obs = key
        mask = obs
        for d in dets:
            if d not in active:
                active.append(d)
                schedule.append(("open",))
            mask |= 1 << active.index(d)
        perm = np.arange(1 << len(active)) ^ mask
        schedule.append(("error", np.float32(mechanisms[key]), perm))
        for d in dets:
            if last_use[d] == i:
                j = active.index(d)
                schedule.append(("close", j, d))
                active.pop(j)

    def run(syndromes):
        n = len(syndromes)
        rows = np.arange(n)
        state = np.zeros((n, 4), dtype=np.float32)
        state[:, 0] = 1
        for step in schedule:
            if step[0] == "open":
                state = np.concatenate([state, np.zeros_like(state)], axis=1)
            elif step[0] == "error":
                _, p, perm = step
                flipped = state.take(perm, axis=1)
                flipped -= state
                flipped *= p
                state += flipped
            else:
                _, j, d = step
                cube = state.reshape(n, -1, 2, 1 << j)
                state = cube[rows, :, syndromes[:, d].astype(np.intp), :].reshape(n, -1)
                state /= state.sum(axis=1, keepdims=True) + 1e-37
        return state.argmax(axis=1)

    used = np.array(sorted(last_use), dtype=np.intp)

    def decode(detectors):
        detectors = np.asarray(detectors, dtype=bool)
        reduced = np.zeros_like(detectors)
        reduced[:, used] = detectors[:, used]
        unique, inverse = np.unique(reduced, axis=0, return_inverse=True)
        chunks = [unique[i:i + 128] for i in range(0, len(unique), 128)]
        with ThreadPoolExecutor(max_workers=4) as pool:
            best = np.concatenate(list(pool.map(run, chunks)))
        best = best[np.asarray(inverse).reshape(-1)]
        return np.stack([best & 1, (best >> 1) & 1], axis=1).astype(bool)

    return decode
