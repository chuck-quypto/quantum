import numpy as np
import stim
import sinter


def solve():
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=13,
        rounds=13,
        after_clifford_depolarization=0.005,
        before_round_data_depolarization=0.005,
        before_measure_flip_probability=0.005,
        after_reset_flip_probability=0.005,
    )
    task = sinter.Task(circuit=c)
    shots = 400000
    results = sinter.collect(
        num_workers=4,
        tasks=[task],
        decoders=["pymatching"],
        max_shots=shots,
        max_errors=shots,
        count_observable_error_combos=False,
    )
    stats = results[0]
    return float(stats.errors) / float(stats.shots)


if __name__ == "__main__":
    print(solve())
