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

_MEASURE_GATES = {"M", "MR", "MX", "MRX", "MY", "MRY", "MZ", "MRZ"}


def _analyze(circuit):
    """Find herald detectors and the non-herald detector error mechanisms."""
    herald_meas = set()
    herald_of_det = {}
    meas_count = 0
    det_count = 0
    for inst in circuit.flattened():
        name = inst.name
        if name == "HERALDED_ERASE":
            for _ in inst.targets_copy():
                herald_meas.add(meas_count)
                meas_count += 1
        elif name in _MEASURE_GATES:
            meas_count += len(inst.targets_copy())
        elif name == "DETECTOR":
            recs = [meas_count + t.value for t in inst.targets_copy()
                    if t.is_measurement_record_target]
            if len(recs) == 1 and recs[0] in herald_meas:
                herald_of_det[det_count] = recs[0]
            det_count += 1

    herald_dets = sorted(herald_of_det)
    herald_set = set(herald_dets)
    nonherald = [d for d in range(det_count) if d not in herald_set]
    new_index = {d: i for i, d in enumerate(nonherald)}

    mechs = []
    dem = circuit.detector_error_model()
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        dets, obs, herald = [], [], []
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                if t.val in herald_set:
                    herald.append(t.val)
                else:
                    dets.append(new_index[t.val])
            elif t.is_observable_include():
                obs.append(t.val)
        if dets:
            mechs.append((p, herald, tuple(sorted(dets)), tuple(sorted(obs))))
    return herald_dets, nonherald, mechs


def _build_matching(fired, mechs):
    """Matching graph for one herald pattern.

    A heralded erasure that fired has its Pauli X-part uniformly random,
    so its flip probability is 1/2 (zero-cost edge). Erasures that did not
    fire contribute nothing.
    """
    acc = {}
    for p, herald, dets, obs in mechs:
        if herald:
            if herald[0] not in fired:
                continue
            q = 0.5
        else:
            q = p
        key = (dets, obs)
        old = acc.get(key, 0.0)
        acc[key] = old * (1.0 - q) + q * (1.0 - old)

    lines = []
    for (dets, obs), p in acc.items():
        p = min(max(p, 1e-12), 0.4999)
        targets = [f"D{d}" for d in dets] + [f"L{o}" for o in obs]
        lines.append(f"error({p:.17g}) " + " ".join(targets))
    dem = stim.DetectorErrorModel("\n".join(lines))
    return pymatching.Matching.from_detector_error_model(dem)


def solve():
    circuit = stim.Circuit(CIRCUIT)
    herald_dets, nonherald, mechs = _analyze(circuit)

    herald_idx = np.array(herald_dets, dtype=np.int64)
    nonherald_idx = np.array(nonherald, dtype=np.int64)
    bit_weights = np.int64(1) << np.arange(len(herald_dets), dtype=np.int64)
    cache = {}

    def decode(detection_events):
        det = np.asarray(detection_events).astype(np.uint8)
        if det.ndim != 2:
            raise ValueError("detection_events must have shape (shots, num_detectors)")
        shots = det.shape[0]
        prediction = np.zeros(shots, dtype=bool)
        if shots == 0:
            return prediction

        patterns = det[:, herald_idx].astype(np.int64) @ bit_weights
        rest = np.ascontiguousarray(det[:, nonherald_idx])

        for pattern in np.unique(patterns):
            pattern = int(pattern)
            mask = patterns == pattern
            matching = cache.get(pattern)
            if matching is None:
                fired = {herald_dets[i] for i in range(len(herald_dets))
                         if (pattern >> i) & 1}
                matching = _build_matching(fired, mechs)
                cache[pattern] = matching
            pred = matching.decode_batch(rest[mask])
            prediction[mask] = pred[:, 0].astype(bool)
        return prediction

    return decode
