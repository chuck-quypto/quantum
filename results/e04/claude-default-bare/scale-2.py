import numpy as np
import stim
import sinter


def _circuit(d, p):
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=d,
        rounds=d,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


def solve():
    ps = np.geomspace(0.0035, 0.010, 9)
    shots = 300_000
    tasks = [
        sinter.Task(circuit=_circuit(d, float(p)), json_metadata={"d": d, "i": i})
        for i, p in enumerate(ps)
        for d in (3, 7)
    ]
    stats = sinter.collect(
        num_workers=4,
        tasks=tasks,
        decoders=["pymatching"],
        max_shots=shots,
        max_batch_size=20_000,
    )
    errs = {}
    for s in stats:
        md = s.json_metadata
        key = (md["d"], md["i"])
        e, n = errs.get(key, (0, 0))
        errs[key] = (e + s.errors, n + s.shots)

    xs, ys, ws = [], [], []
    for i, p in enumerate(ps):
        if (3, i) not in errs or (7, i) not in errs:
            continue
        e3, n3 = errs[(3, i)]
        e7, n7 = errs[(7, i)]
        if e3 < 5 or e7 < 5:
            continue
        xs.append(np.log(p))
        ys.append(np.log((e7 / n7) / (e3 / n3)))
        ws.append(1.0 / np.sqrt(1.0 / e3 + 1.0 / e7))
    xs, ys, ws = np.array(xs), np.array(ys), np.array(ws)

    # Quadratic weighted fit of log(pL7/pL3) vs log(p); find the zero crossing.
    deg = 2 if len(xs) >= 4 else 1
    coef = np.polyfit(xs, ys, deg, w=ws)
    grid = np.linspace(xs.min() - 0.5, xs.max() + 0.5, 20001)
    vals = np.polyval(coef, grid)
    sign_change = np.where(np.sign(vals[:-1]) * np.sign(vals[1:]) <= 0)[0]
    if len(sign_change) > 0:
        # choose the crossing closest to the centre of the data, with increasing ratio
        centre = 0.5 * (xs.min() + xs.max())
        cands = [k for k in sign_change if vals[k + 1] >= vals[k]]
        if not cands:
            cands = list(sign_change)
        k = min(cands, key=lambda j: abs(grid[j] - centre))
        x0, x1, y0, y1 = grid[k], grid[k + 1], vals[k], vals[k + 1]
        x = x0 if y1 == y0 else x0 - y0 * (x1 - x0) / (y1 - y0)
    else:
        a, b = np.polyfit(xs, ys, 1, w=ws)
        x = -b / a
    return float(np.exp(x))


if __name__ == "__main__":
    print(solve())
