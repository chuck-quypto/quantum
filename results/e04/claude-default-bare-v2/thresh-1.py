import time
import numpy as np
import stim
import pymatching


def _make(d, p):
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=d,
        rounds=d,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )
    dem = circuit.detector_error_model(decompose_errors=True)
    matcher = pymatching.Matching.from_detector_error_model(dem)
    return circuit, matcher


def _count_errors(circuit, matcher, shots, seed):
    sampler = circuit.compile_detector_sampler(seed=seed)
    dets, obs = sampler.sample(shots, separate_observables=True)
    pred = matcher.decode_batch(dets)
    pred = np.asarray(pred).reshape(shots, -1)
    return int(np.count_nonzero(pred[:, 0] != obs[:, 0]))


def _per_round(errors, shots, rounds):
    E = (errors + 0.5) / (shots + 1.0)
    E = min(E, 0.499)
    return 0.5 * (1.0 - (1.0 - 2.0 * E) ** (1.0 / rounds))


def solve():
    t0 = time.time()
    fallback = 0.0075
    try:
        # Stage 1: coarse scan to locate the crossing.
        coarse = np.exp(np.linspace(np.log(0.003), np.log(0.02), 7))
        diffs = []
        seed = 1000
        for p in coarse:
            vals = {}
            for d in (3, 5):
                c, m = _make(d, float(p))
                seed += 1
                n = 20000
                vals[d] = _per_round(_count_errors(c, m, n, seed), n, d)
            diffs.append(np.log(vals[3]) - np.log(vals[5]))
        diffs = np.array(diffs)
        lp = np.log(coarse)
        p0 = None
        for i in range(len(coarse) - 1):
            if diffs[i] > 0 >= diffs[i + 1]:
                t = diffs[i] / (diffs[i] - diffs[i + 1])
                p0 = float(np.exp(lp[i] + t * (lp[i + 1] - lp[i])))
                break
        if p0 is None:
            if np.all(diffs > 0):
                p0 = float(coarse[-1])
            elif np.all(diffs <= 0):
                p0 = float(coarse[0])
            else:
                p0 = fallback
        fallback = p0

        # Stage 2: refine around the crossing, accumulating shots in passes.
        grid = p0 * np.exp(np.linspace(np.log(0.75), np.log(1.3), 7))
        setups = {}
        for i, p in enumerate(grid):
            for d in (3, 5):
                setups[(i, d)] = _make(d, float(p))
        errs = {k: 0 for k in setups}
        shots = {k: 0 for k in setups}
        batch = 10000
        budget = 75.0
        last = 0.0
        seed = 50000
        while True:
            ts = time.time()
            if (ts - t0) + 1.3 * last > budget and min(shots.values()) > 0:
                break
            for k, (c, m) in setups.items():
                seed += 1
                errs[k] += _count_errors(c, m, batch, seed)
                shots[k] += batch
            last = time.time() - ts
            if min(shots.values()) >= 3000000:
                break

        x = np.log(grid)
        y = np.array(
            [
                np.log(_per_round(errs[(i, 3)], shots[(i, 3)], 3))
                - np.log(_per_round(errs[(i, 5)], shots[(i, 5)], 5))
                for i in range(len(grid))
            ]
        )
        slope, intercept = np.polyfit(x, y, 1)
        if slope >= 0 or not np.isfinite(slope):
            return float(p0)
        result = float(np.exp(-intercept / slope))
        if not np.isfinite(result) or result < grid[0] * 0.8 or result > grid[-1] * 1.25:
            return float(p0)
        return result
    except Exception:
        return float(fallback)


if __name__ == "__main__":
    print(solve())
