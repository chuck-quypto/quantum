import numpy as np
import sinter
import stim


def _per_round(E, rounds):
    x = 1 - 2 * E
    if x <= 0:
        return 0.5
    return (1 - x ** (1.0 / rounds)) / 2


def solve():
    p = 0.003
    tasks = []
    for d in (3, 5):
        c = stim.Circuit.generated(
            "surface_code:rotated_memory_z",
            distance=d,
            rounds=d,
            after_clifford_depolarization=p,
            after_reset_flip_probability=p,
            before_measure_flip_probability=p,
            before_round_data_depolarization=p,
        )
        tasks.append(sinter.Task(circuit=c, json_metadata={"d": d}))

    stats = sinter.collect(
        num_workers=4,
        tasks=tasks,
        decoders=["pymatching"],
        max_shots=3_000_000,
        max_errors=3000,
        print_progress=False,
    )

    e = {}
    for s in stats:
        d = s.json_metadata["d"]
        E = s.errors / s.shots
        e[d] = _per_round(E, d)
    return float(e[3] / e[5])


if __name__ == "__main__":
    print(solve())
