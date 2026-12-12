import stim


def solve() -> stim.Circuit:
    return stim.Circuit.generated(
        "repetition_code:memory",
        distance=7,
        rounds=7,
        after_clifford_depolarization=0.004,
        before_round_data_depolarization=0.0004,
        before_measure_flip_probability=0.02,
        after_reset_flip_probability=0.008,
    )
