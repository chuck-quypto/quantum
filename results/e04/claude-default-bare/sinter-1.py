import stim
import sinter


def solve():
    distances = (3, 5)
    probabilities = (0.002, 0.004)
    min_shots = 100_000

    tasks = []
    for d in distances:
        for p in probabilities:
            circuit = stim.Circuit.generated(
                "surface_code:rotated_memory_z",
                distance=d,
                rounds=d,
                after_clifford_depolarization=p,
                before_round_data_depolarization=p / 10,
                before_measure_flip_probability=5 * p,
                after_reset_flip_probability=2 * p,
            )
            tasks.append(
                sinter.Task(
                    circuit=circuit,
                    json_metadata={"d": d, "p": p},
                )
            )

    stats = sinter.collect(
        num_workers=4,
        tasks=tasks,
        decoders=["pymatching"],
        max_shots=min_shots,
    )

    totals = {}
    for s in stats:
        d = int(s.json_metadata["d"])
        p_meta = float(s.json_metadata["p"])
        # Map back to the exact p value used as key
        p = min(probabilities, key=lambda q: abs(q - p_meta))
        shots, errors = totals.get((d, p), (0, 0))
        totals[(d, p)] = (shots + int(s.shots), errors + int(s.errors))

    return {
        (d, p): totals[(d, p)]
        for d in distances
        for p in probabilities
    }


if __name__ == "__main__":
    for key, val in solve().items():
        print(key, val)
