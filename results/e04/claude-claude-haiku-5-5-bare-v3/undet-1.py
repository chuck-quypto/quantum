import stim


def _set_bits(m):
    out = []
    while m:
        low = m & -m
        out.append(low.bit_length() - 1)
        m ^= low
    return out


def solve():
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.004,
        before_round_data_depolarization=0.004,
        before_measure_flip_probability=0.004,
        after_reset_flip_probability=0.004,
    )
    dem = c.detector_error_model()

    # Collect independent mechanisms as (detector_mask, obs0_bit) -> probability.
    # Mechanisms with identical effect on (detectors, obs0) are merged exactly:
    # the XOR of two independent events has probability p1(1-p2) + p2(1-p1).
    merged = {}
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = float(inst.args_copy()[0])
        m = 0
        b = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                m ^= 1 << t.val
            elif t.is_logical_observable_id() and t.val == 0:
                b ^= 1
        if m == 0 and b == 0:
            continue
        q = merged.get((m, b), 0.0)
        merged[(m, b)] = q * (1.0 - p) + p * (1.0 - q)

    # Order mechanisms so detectors close as early as possible (small frontier).
    mechs = sorted(
        merged.items(),
        key=lambda kv: (kv[0][0].bit_length(), (kv[0][0] & -kv[0][0]).bit_length()),
    )

    # For each detector, find the last mechanism that touches it.
    last_use = {}
    for idx, ((m, _b), _p) in enumerate(mechs):
        for d in _set_bits(m):
            last_use[d] = idx
    closing = [0] * len(mechs)
    for d, idx in last_use.items():
        closing[idx] |= 1 << d

    # Frontier DP over states (open-detector syndrome bits, obs0 bit).
    # A detector is closed once no remaining mechanism touches it; at that
    # point its syndrome bit must be 0, so we keep only those states.
    states = {(0, 0): 1.0}
    for idx, ((m, b), p) in enumerate(mechs):
        new = {}
        q = 1.0 - p
        for (x, o), pr in states.items():
            k = (x, o)
            new[k] = new.get(k, 0.0) + pr * q
            k2 = (x ^ m, o ^ b)
            new[k2] = new.get(k2, 0.0) + pr * p
        mask = closing[idx]
        if mask:
            states = {k: v for k, v in new.items() if not (k[0] & mask)}
        else:
            states = new

    return float(states.get((0, 1), 0.0))
