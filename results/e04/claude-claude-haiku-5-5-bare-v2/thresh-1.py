import time

import numpy as np
import pymatching
import stim

TIME_BUDGET_S = 90.0  # stays under the 120 s limit with margin
GRID_SHOTS = 20000
REFINE_SHOTS = 80000
REFINE_STEPS = 6
_SEED_BASE = 12345


def _per_round_rate(d, p, shots, seed):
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
    sampler = circuit.compile_detector_sampler(seed=seed)

    errors = 0
    done = 0
    batch = 20000
    while done < shots:
        n = min(batch, shots - done)
        dets, obs = sampler.sample(n, separate_observables=True)
        preds = matcher.decode_batch(dets)
        errors += int(np.count_nonzero(np.any(preds != obs, axis=1)))
        done += n

    E = errors / done
    # 1 - 2E = (1 - 2e)^rounds, with rounds = d
    e = (1.0 - (1.0 - 2.0 * E) ** (1.0 / d)) / 2.0
    return e


def solve():
    start = time.monotonic()

    def out_of_time():
        return time.monotonic() - start > TIME_BUDGET_S

    counter = [0]

    def gap(p, shots):
        # Per-round logical error rate of d=5 minus d=3 at physical rate p.
        counter[0] += 2
        seed = _SEED_BASE + counter[0]
        e5 = _per_round_rate(5, p, shots, seed)
        e3 = _per_round_rate(3, p, shots, seed + 1)
        return e5 - e3

    # Coarse scan to bracket the crossing (below threshold d=5 < d=3, above d=5 > d=3).
    grid = np.linspace(0.004, 0.011, 8)
    values = []
    for p in grid:
        values.append(gap(float(p), GRID_SHOTS))
        if out_of_time() and len(values) >= 2:
            break

    ps = grid[: len(values)]
    vals = np.array(values)

    # Find the first sign change in the scanned gaps.
    bracket = None
    for i in range(len(vals) - 1):
        if vals[i] == 0.0:
            return float(ps[i])
        if np.sign(vals[i]) != np.sign(vals[i + 1]):
            bracket = (ps[i], vals[i], ps[i + 1], vals[i + 1])
            break

    if bracket is None:
        # No sign change found: return the grid point closest to a zero gap.
        return float(ps[int(np.argmin(np.abs(vals)))])

    lo, g_lo, hi, g_hi = bracket
    lo, hi = float(lo), float(hi)

    # Refine by regula falsi with bisection safeguard.
    estimate = lo - g_lo * (hi - lo) / (g_hi - g_lo)
    for _ in range(REFINE_STEPS):
        if out_of_time():
            break
        mid = float(np.clip(estimate, lo + 0.1 * (hi - lo), hi - 0.1 * (hi - lo)))
        g_mid = gap(mid, REFINE_SHOTS)
        if g_mid == 0.0:
            return mid
        if np.sign(g_mid) == np.sign(g_lo):
            lo, g_lo = mid, g_mid
        else:
            hi, g_hi = mid, g_mid
        if g_hi != g_lo:
            estimate = lo - g_lo * (hi - lo) / (g_hi - g_lo)
        else:
            estimate = 0.5 * (lo + hi)

    if g_hi != g_lo:
        result = lo - g_lo * (hi - lo) / (g_hi - g_lo)
    else:
        result = 0.5 * (lo + hi)
    return float(result)
