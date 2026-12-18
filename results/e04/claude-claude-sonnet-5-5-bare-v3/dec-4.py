import numpy as np
import stim
import pymatching

CIRCUIT = """
R 0 2 4 6 8 1 3 5 7
HERALDED_ERASE(0.08) 0 2 4 6 8
DETECTOR rec[-5]
DETECTOR rec[-4]
DETECTOR rec[-3]
DETECTOR rec[-2]
DETECTOR rec[-1]
X_ERROR(0.01) 0 2 4 6 8
TICK
CX 0 1 2 3 4 5 6 7 2 1 4 3 6 5 8 7
X_ERROR(0.01) 1 3 5 7
MR 1 3 5 7
DETECTOR rec[-4]
DETECTOR rec[-3]
DETECTOR rec[-2]
DETECTOR rec[-1]
HERALDED_ERASE(0.08) 0 2 4 6 8
DETECTOR rec[-5]
DETECTOR rec[-4]
DETECTOR rec[-3]
DETECTOR rec[-2]
DETECTOR rec[-1]
X_ERROR(0.01) 0 2 4 6 8
TICK
CX 0 1 2 3 4 5 6 7 2 1 4 3 6 5 8 7
X_ERROR(0.01) 1 3 5 7
MR 1 3 5 7
DETECTOR rec[-4] rec[-13]
DETECTOR rec[-3] rec[-12]
DETECTOR rec[-2] rec[-11]
DETECTOR rec[-1] rec[-10]
M 0 2 4 6 8
DETECTOR rec[-5] rec[-4] rec[-9]
DETECTOR rec[-4] rec[-3] rec[-8]
DETECTOR rec[-3] rec[-2] rec[-7]
DETECTOR rec[-2] rec[-1] rec[-6]
OBSERVABLE_INCLUDE(0) rec[-1]
"""

HERALDS = list(range(0, 5)) + list(range(9, 14))


def solve():
    circuit = stim.Circuit(CIRCUIT)
    dem = circuit.detector_error_model()
    ndet = circuit.num_detectors
    herald_set = set(HERALDS)

    errors = []  # (p, herald_dets, other_targets)
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        hs = []
        others = []
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                if t.val in herald_set:
                    hs.append(t.val)
                else:
                    others.append(("D", t.val))
            elif t.is_logical_observable_id():
                others.append(("L", t.val))
        errors.append((p, tuple(hs), others))

    cache = {}

    def build(pattern):
        flagged = {HERALDS[i] for i, b in enumerate(pattern) if b}
        d = stim.DetectorErrorModel()
        for p, hs, others in errors:
            if not hs:
                prob = p
            elif len(hs) == 1 and hs[0] in flagged:
                if not others:
                    continue
                prob = 0.5
            else:
                continue
            if not others:
                continue
            tg = []
            for k, v in others:
                tg.append(stim.target_relative_detector_id(v) if k == "D"
                          else stim.target_logical_observable_id(v))
            d.append("error", prob, tg)
        d.append("detector", [], [stim.target_relative_detector_id(ndet - 1)])
        return pymatching.Matching.from_detector_error_model(d)

    def decoder(dets):
        dets = np.asarray(dets, dtype=bool)
        n = dets.shape[0]
        out = np.zeros(n, dtype=bool)
        hcols = dets[:, HERALDS]
        synd = dets.copy()
        synd[:, HERALDS] = False
        keys, inverse = np.unique(hcols, axis=0, return_inverse=True)
        inverse = np.asarray(inverse).reshape(-1)
        for gi, key in enumerate(keys):
            idx = np.nonzero(inverse == gi)[0]
            kt = tuple(bool(x) for x in key)
            if kt not in cache:
                cache[kt] = build(kt)
            m = cache[kt]
            pred = m.decode_batch(synd[idx].astype(np.uint8))
            pred = np.asarray(pred)
            if pred.ndim > 1:
                pred = pred[:, 0]
            out[idx] = pred.astype(bool)
        return out

    return decoder
