import math
from bisect import bisect_right

import stim


def solve():
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.001,
        before_round_data_depolarization=0.001,
        before_measure_flip_probability=0.001,
        after_reset_flip_probability=0.001,
    )
    dem = c.detector_error_model()

    masks = []   # detector symptom as a bitmask
    obs = []     # observable 0 parity bit
    probs = []   # mechanism probability

    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = float(inst.args_copy()[0])
        m = 0
        o = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                m ^= 1 << t.val
            elif t.is_logical_observable_id() and t.val == 0:
                o ^= 1
        masks.append(m)
        obs.append(o)
        probs.append(p)

    n = len(masks)

    # Index mechanisms by detector symptom; index lists are sorted ascending.
    by_mask = {}
    for i, m in enumerate(masks):
        by_mask.setdefault(m, []).append(i)

    count = 0
    terms = []

    # Enumerate triples a < b < c. For each pair (a, b), the third mechanism
    # must have detector symptom equal to masks[a] ^ masks[b], and index c > b.
    for a in range(n):
        ma = masks[a]
        oa = obs[a]
        pa = probs[a]
        for b in range(a + 1, n):
            s = ma ^ masks[b]
            lst = by_mask.get(s)
            if not lst:
                continue
            ob = oa ^ obs[b]
            pab = pa * probs[b]
            start = bisect_right(lst, b)
            for k in range(start, len(lst)):
                c = lst[k]
                if ob ^ obs[c]:
                    count += 1
                    terms.append(pab * probs[c])

    total = math.fsum(terms)
    return (int(count), float(total))
