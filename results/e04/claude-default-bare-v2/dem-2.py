import stim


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
    dem = c.detector_error_model(decompose_errors=False).flattened()
    count = 0
    for inst in dem:
        if inst.type == "error":
            count += 1
    return int(count)


if __name__ == "__main__":
    print(solve())
