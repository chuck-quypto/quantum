import stim


def solve():
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.001,
        before_round_data_depolarization=0.001,
        before_measure_flip_probability=0.001,
        after_reset_flip_probability=0.001,
    )
    dem = c.detector_error_model()
    ndet = dem.num_detectors

    keys = []
    probs = []
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        key = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                key ^= 1 << t.val
            elif t.is_logical_observable_id():
                if t.val == 0:
                    key ^= 1 << ndet
        keys.append(key)
        probs.append(p)

    n = len(keys)
    index = {}
    for i, k in enumerate(keys):
        index.setdefault(k, []).append(i)

    goal = 1 << ndet
    count = 0
    total = 0.0
    for i in range(n):
        ki = keys[i]
        pi = probs[i]
        for j in range(i + 1, n):
            need = goal ^ ki ^ keys[j]
            lst = index.get(need)
            if not lst:
                continue
            pij = pi * probs[j]
            for k in lst:
                if k > j:
                    count += 1
                    total += pij * probs[k]
    return count, total
