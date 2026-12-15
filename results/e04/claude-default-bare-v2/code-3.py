import stim


def solve():
    c = stim.Circuit.generated(
        "color_code:memory_xyz",
        distance=5,
        rounds=5,
        after_clifford_depolarization=0.001,
        before_measure_flip_probability=0.002,
    )
    dem = c.detector_error_model().flattened()
    count = 0
    for inst in dem:
        if inst.type != "error":
            continue
        dets = set()
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                # symmetric difference guards against any repeated detector
                dets ^= {t.val}
        if len(dets) >= 3:
            count += 1
    return int(count)


if __name__ == "__main__":
    print(solve())
