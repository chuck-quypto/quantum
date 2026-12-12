import stim


def solve():
    c = stim.Circuit.generated(
        "repetition_code:memory",
        distance=9,
        rounds=6,
        after_clifford_depolarization=0.003,
        before_round_data_depolarization=0.0003,
        before_measure_flip_probability=0.015,
        after_reset_flip_probability=0.006,
    )
    dem = c.detector_error_model(decompose_errors=True).flattened()
    count = 0
    for inst in dem:
        if inst.type == "error":
            if any(t.is_logical_observable_id() for t in inst.targets_copy()):
                count += 1
    return count


if __name__ == "__main__":
    print(solve())
