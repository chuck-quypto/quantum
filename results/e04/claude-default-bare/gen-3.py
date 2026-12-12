import stim


def solve() -> stim.Circuit:
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=5,
        rounds=10,
        after_clifford_depolarization=0.001,
        before_round_data_depolarization=0.0001,
        before_measure_flip_probability=0.005,
        after_reset_flip_probability=0.002,
    )
