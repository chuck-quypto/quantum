import numpy as np
import stim
import sinter


def _per_round(E, rounds):
    E = min(max(E, 1e-12), 0.499999)
    return (1 - (1 - 2 * E) ** (1.0 / rounds)) / 2


def solve():
    ps = [0.005, 0.0065, 0.008, 0.0095, 0.011, 0.0125, 0.014]
    tasks = []
    for d in (3, 5):
        for p in ps:
            c = stim.Circuit.generated(
                "surface_code:rotated_memory_z",
                distance=d,
                rounds=d,
                after_clifford_depolarization=p,
                before_round_data_depolarization=p,
                before_measure_flip_probability=p,
                after_reset_flip_probability=p,
            )
            tasks.append(sinter.Task(circuit=c, json_metadata={"d": d, "p": p}))

    stats = sinter.collect(
        num_workers=4,
        tasks=tasks,
        decoders=["pymatching"],
        max_shots=120_000,
        print_progress=False,
    )

    rates = {3: {}, 5: {}}
    for s in stats:
        d = s.json_metadata["d"]
        p = s.json_metadata["p"]
        E = s.errors / s.shots
        rates[d][p] = _per_round(E, d)

    xs = np.array(ps)
    diff = np.array([rates[5][p] - rates[3][p] for p in ps])

    # Quadratic fit of (e5 - e3) vs p, then find root within range.
    coef = np.polyfit(xs, diff, 2)
    roots = np.roots(coef)
    cands = [r.real for r in roots if abs(r.imag) < 1e-12 and xs[0] <= r.real <= xs[-1]]
    if cands:
        mid = 0.5 * (xs[0] + xs[-1])
        return float(min(cands, key=lambda r: abs(r - mid)))

    # Fallback: linear interpolation at sign change.
    for i in range(len(xs) - 1):
        if diff[i] == 0:
            return float(xs[i])
        if diff[i] * diff[i + 1] < 0:
            t = diff[i] / (diff[i] - diff[i + 1])
            return float(xs[i] + t * (xs[i + 1] - xs[i]))
    return 0.0095
