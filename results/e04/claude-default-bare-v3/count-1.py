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
    dem = c.detector_error_model().flattened()
    obs_shift = dem.num_detectors  # observable k lives at bit obs_shift + k

    masks = []
    probs = []
    for inst in dem:
        if inst.type != "error":
            continue
        m = 0
        for t in inst.targets_copy():
            if t.is_separator():
                continue
            if t.is_relative_detector_id():
                m ^= 1 << t.val
            elif t.is_logical_observable_id():
                m ^= 1 << (obs_shift + t.val)
        masks.append(m)
        probs.append(inst.args_copy()[0])

    target = 1 << obs_shift  # no detectors, observable 0 flipped

    by_mask = {}
    for idx, m in enumerate(masks):
        by_mask.setdefault(m, []).append(idx)

    n = len(masks)
    count = 0
    total = 0.0
    for i in range(n):
        mi = masks[i] ^ target
        pi = probs[i]
        for j in range(i + 1, n):
            need = mi ^ masks[j]
            ks = by_mask.get(need)
            if not ks:
                continue
            pij = pi * probs[j]
            for k in ks:
                if k > j:
                    count += 1
                    total += pij * probs[k]

    return int(count), float(total)


if __name__ == "__main__":
    print(solve())
