import stim


def solve():
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=5,
        rounds=5,
        after_clifford_depolarization=0.002,
        before_round_data_depolarization=0.0002,
        before_measure_flip_probability=0.01,
        after_reset_flip_probability=0.004,
    )
    err = c.shortest_graphlike_error(
        ignore_ungraphlike_errors=True,
        canonicalize_circuit_errors=True,
    )
    return len(err)
