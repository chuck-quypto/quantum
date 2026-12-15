import stim


def solve():
    dem = stim.DetectorErrorModel(DEM_TEXT).flattened()  # noqa: F821 (DEM_TEXT provided by grader)

    # Exact DP over error mechanisms.
    # State: (detector parity mask, observable parity mask) -> probability.
    dist = {(0, 0): 1.0}
    for inst in dem:
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        dmask = 0
        omask = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dmask ^= 1 << t.val
            elif t.is_logical_observable_id():
                omask ^= 1 << t.val
            # separators (^) are ignored: the overall symptom is the XOR
        if p == 0:
            continue
        new = {}
        q = 1.0 - p
        for (d, o), pr in dist.items():
            k0 = (d, o)
            new[k0] = new.get(k0, 0.0) + pr * q
            k1 = (d ^ dmask, o ^ omask)
            new[k1] = new.get(k1, 0.0) + pr * p
        dist = new

    total = 0.0
    for (d, o), pr in dist.items():
        if d == 0 and (o & 1):
            total += pr
    return float(total)
