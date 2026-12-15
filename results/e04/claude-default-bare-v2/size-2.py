import numpy as np
import stim


def solve():
    dem = stim.DetectorErrorModel(DEM_TEXT).flattened()
    nd = max(dem.num_detectors, 1)
    errors = []
    for inst in dem:
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        mask = 0
        for t in inst.targets_copy():
            if t.is_separator():
                continue
            if t.is_relative_detector_id():
                mask ^= 1 << t.val
            elif t.is_logical_observable_id():
                if t.val == 0:
                    mask ^= 1 << nd
        errors.append((p, mask))

    # Exact joint distribution over (syndrome, L0): one bit per detector,
    # plus the top bit for the observable.
    n = 1 << (nd + 1)
    dist = np.zeros(n, dtype=np.float64)
    dist[0] = 1.0
    idx = np.arange(n)
    for p, mask in errors:
        if mask == 0:
            continue
        dist = (1.0 - p) * dist + p * dist[idx ^ mask]

    half = 1 << nd
    p0 = dist[:half]
    p1 = dist[half:]
    # The optimal decoder picks the likelier value per syndrome, so it is
    # wrong with the smaller of the two probabilities.
    return float(np.minimum(p0, p1).sum())
