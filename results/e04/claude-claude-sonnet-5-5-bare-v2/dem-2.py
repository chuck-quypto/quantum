import stim


def _count_errors(dem):
    total = 0
    for inst in dem:
        if isinstance(inst, stim.DemRepeatBlock):
            total += inst.repeat_count * _count_errors(inst.body_copy())
        elif inst.type == "error":
            total += 1
    return total


def solve():
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=15,
        rounds=15,
        after_clifford_depolarization=0.001,
        before_round_data_depolarization=0.001,
        before_measure_flip_probability=0.001,
        after_reset_flip_probability=0.001,
    )
    dem = c.detector_error_model(decompose_errors=False)
    return int(_count_errors(dem))


if __name__ == "__main__":
    print(solve())
