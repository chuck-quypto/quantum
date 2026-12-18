import bisect
from collections import defaultdict

import stim

CIRCUIT = """
QUBIT_COORDS(1, 1) 1
QUBIT_COORDS(2, 0) 2
QUBIT_COORDS(3, 1) 3
QUBIT_COORDS(5, 1) 5
QUBIT_COORDS(1, 3) 8
QUBIT_COORDS(2, 2) 9
QUBIT_COORDS(3, 3) 10
QUBIT_COORDS(4, 2) 11
QUBIT_COORDS(5, 3) 12
QUBIT_COORDS(6, 2) 13
QUBIT_COORDS(0, 4) 14
QUBIT_COORDS(1, 5) 15
QUBIT_COORDS(2, 4) 16
QUBIT_COORDS(3, 5) 17
QUBIT_COORDS(4, 4) 18
QUBIT_COORDS(5, 5) 19
QUBIT_COORDS(4, 6) 25
RX 1 3 5 8 10 12 15 17 19
Z_ERROR(0.004) 1 3 5 8 10 12 15 17 19
R 2 9 11 13 14 16 18 25
X_ERROR(0.004) 2 9 11 13 14 16 18 25
TICK
H 2 11 16 25
DEPOLARIZE1(0.0002) 2 11 16 25 1 3 5 8 9 10 12 13 14 15 17 18 19
TICK
H 3 17 12 14 9 18
DEPOLARIZE1(0.0002) 3 17 12 14 9 18 1 2 5 8 10 11 13 15 16 19 25
TICK
CZ 2 3 16 17 11 12 15 14 10 9 19 18
DEPOLARIZE2(0.002) 2 3 16 17 11 12 15 14 10 9 19 18
DEPOLARIZE1(0.0002) 1 5 8 13 25
TICK
H 3 17 12 14 9 18
DEPOLARIZE1(0.0002) 3 17 12 14 9 18 1 2 5 8 10 11 13 15 16 19 25
TICK
H 1 15 10 14 9 18
DEPOLARIZE1(0.0002) 1 15 10 14 9 18 2 3 5 8 11 12 13 16 17 19 25
TICK
CZ 2 1 16 15 11 10 8 14 3 9 12 18
DEPOLARIZE2(0.002) 2 1 16 15 11 10 8 14 3 9 12 18
DEPOLARIZE1(0.0002) 5 13 17 19 25
TICK
H 1 15 10 14 9 18
DEPOLARIZE1(0.0002) 1 15 10 14 9 18 2 3 5 8 11 12 13 16 17 19 25
TICK
H 10 5 19 9 18 13
DEPOLARIZE1(0.0002) 10 5 19 9 18 13 1 2 3 8 11 12 14 15 16 17 25
TICK
CZ 16 10 11 5 25 19 8 9 17 18 12 13
DEPOLARIZE2(0.002) 16 10 11 5 25 19 8 9 17 18 12 13
DEPOLARIZE1(0.0002) 1 2 3 14 15
TICK
H 10 5 19 9 18 13
DEPOLARIZE1(0.0002) 10 5 19 9 18 13 1 2 3 8 11 12 14 15 16 17 25
TICK
H 8 3 17 9 18 13
DEPOLARIZE1(0.0002) 8 3 17 9 18 13 1 2 5 10 11 12 14 15 16 19 25
TICK
CZ 16 8 11 3 25 17 1 9 10 18 5 13
DEPOLARIZE2(0.002) 16 8 11 3 25 17 1 9 10 18 5 13
DEPOLARIZE1(0.0002) 2 12 14 15 19
TICK
H 8 3 17 9 18 13
DEPOLARIZE1(0.0002) 8 3 17 9 18 13 1 2 5 10 11 12 14 15 16 19 25
TICK
H 2 11 16 25
DEPOLARIZE1(0.0002) 2 11 16 25 1 3 5 8 9 10 12 13 14 15 17 18 19
TICK
X_ERROR(0.01) 2 9 11 13 14 16 18 25
MR 2 9 11 13 14 16 18 25
X_ERROR(0.004) 2 9 11 13 14 16 18 25
DETECTOR(2, 0, 0) rec[-8]
DETECTOR(2, 4, 0) rec[-3]
DETECTOR(4, 2, 0) rec[-6]
DETECTOR(4, 6, 0) rec[-1]
DEPOLARIZE1(0.004) 1 3 5 8 10 12 15 17 19
TICK
H 2 11 16 25
DEPOLARIZE1(0.0002) 2 11 16 25 1 3 5 8 9 10 12 13 14 15 17 18 19
TICK
H 3 17 12 14 9 18
DEPOLARIZE1(0.0002) 3 17 12 14 9 18 1 2 5 8 10 11 13 15 16 19 25
TICK
CZ 2 3 16 17 11 12 15 14 10 9 19 18
DEPOLARIZE2(0.002) 2 3 16 17 11 12 15 14 10 9 19 18
DEPOLARIZE1(0.0002) 1 5 8 13 25
TICK
H 3 17 12 14 9 18
DEPOLARIZE1(0.0002) 3 17 12 14 9 18 1 2 5 8 10 11 13 15 16 19 25
TICK
H 1 15 10 14 9 18
DEPOLARIZE1(0.0002) 1 15 10 14 9 18 2 3 5 8 11 12 13 16 17 19 25
TICK
CZ 2 1 16 15 11 10 8 14 3 9 12 18
DEPOLARIZE2(0.002) 2 1 16 15 11 10 8 14 3 9 12 18
DEPOLARIZE1(0.0002) 5 13 17 19 25
TICK
H 1 15 10 14 9 18
DEPOLARIZE1(0.0002) 1 15 10 14 9 18 2 3 5 8 11 12 13 16 17 19 25
TICK
H 10 5 19 9 18 13
DEPOLARIZE1(0.0002) 10 5 19 9 18 13 1 2 3 8 11 12 14 15 16 17 25
TICK
CZ 16 10 11 5 25 19 8 9 17 18 12 13
DEPOLARIZE2(0.002) 16 10 11 5 25 19 8 9 17 18 12 13
DEPOLARIZE1(0.0002) 1 2 3 14 15
TICK
H 10 5 19 9 18 13
DEPOLARIZE1(0.0002) 10 5 19 9 18 13 1 2 3 8 11 12 14 15 16 17 25
TICK
H 8 3 17 9 18 13
DEPOLARIZE1(0.0002) 8 3 17 9 18 13 1 2 5 10 11 12 14 15 16 19 25
TICK
CZ 16 8 11 3 25 17 1 9 10 18 5 13
DEPOLARIZE2(0.002) 16 8 11 3 25 17 1 9 10 18 5 13
DEPOLARIZE1(0.0002) 2 12 14 15 19
TICK
H 8 3 17 9 18 13
DEPOLARIZE1(0.0002) 8 3 17 9 18 13 1 2 5 10 11 12 14 15 16 19 25
TICK
H 2 11 16 25
DEPOLARIZE1(0.0002) 2 11 16 25 1 3 5 8 9 10 12 13 14 15 17 18 19
TICK
X_ERROR(0.01) 2 9 11 13 14 16 18 25
MR 2 9 11 13 14 16 18 25
X_ERROR(0.004) 2 9 11 13 14 16 18 25
DETECTOR(2, 0, 1) rec[-8] rec[-16]
DETECTOR(2, 2, 1) rec[-7] rec[-15]
DETECTOR(4, 2, 1) rec[-6] rec[-14]
DETECTOR(6, 2, 1) rec[-5] rec[-13]
DETECTOR(0, 4, 1) rec[-4] rec[-12]
DETECTOR(2, 4, 1) rec[-3] rec[-11]
DETECTOR(4, 4, 1) rec[-2] rec[-10]
DETECTOR(4, 6, 1) rec[-1] rec[-9]
DEPOLARIZE1(0.004) 1 3 5 8 10 12 15 17 19
TICK
H 2 11 16 25
DEPOLARIZE1(0.0002) 2 11 16 25 1 3 5 8 9 10 12 13 14 15 17 18 19
TICK
H 3 17 12 14 9 18
DEPOLARIZE1(0.0002) 3 17 12 14 9 18 1 2 5 8 10 11 13 15 16 19 25
TICK
CZ 2 3 16 17 11 12 15 14 10 9 19 18
DEPOLARIZE2(0.002) 2 3 16 17 11 12 15 14 10 9 19 18
DEPOLARIZE1(0.0002) 1 5 8 13 25
TICK
H 3 17 12 14 9 18
DEPOLARIZE1(0.0002) 3 17 12 14 9 18 1 2 5 8 10 11 13 15 16 19 25
TICK
H 1 15 10 14 9 18
DEPOLARIZE1(0.0002) 1 15 10 14 9 18 2 3 5 8 11 12 13 16 17 19 25
TICK
CZ 2 1 16 15 11 10 8 14 3 9 12 18
DEPOLARIZE2(0.002) 2 1 16 15 11 10 8 14 3 9 12 18
DEPOLARIZE1(0.0002) 5 13 17 19 25
TICK
H 1 15 10 14 9 18
DEPOLARIZE1(0.0002) 1 15 10 14 9 18 2 3 5 8 11 12 13 16 17 19 25
TICK
H 10 5 19 9 18 13
DEPOLARIZE1(0.0002) 10 5 19 9 18 13 1 2 3 8 11 12 14 15 16 17 25
TICK
CZ 16 10 11 5 25 19 8 9 17 18 12 13
DEPOLARIZE2(0.002) 16 10 11 5 25 19 8 9 17 18 12 13
DEPOLARIZE1(0.0002) 1 2 3 14 15
TICK
H 10 5 19 9 18 13
DEPOLARIZE1(0.0002) 10 5 19 9 18 13 1 2 3 8 11 12 14 15 16 17 25
TICK
H 8 3 17 9 18 13
DEPOLARIZE1(0.0002) 8 3 17 9 18 13 1 2 5 10 11 12 14 15 16 19 25
TICK
CZ 16 8 11 3 25 17 1 9 10 18 5 13
DEPOLARIZE2(0.002) 16 8 11 3 25 17 1 9 10 18 5 13
DEPOLARIZE1(0.0002) 2 12 14 15 19
TICK
H 8 3 17 9 18 13
DEPOLARIZE1(0.0002) 8 3 17 9 18 13 1 2 5 10 11 12 14 15 16 19 25
TICK
H 2 11 16 25
DEPOLARIZE1(0.0002) 2 11 16 25 1 3 5 8 9 10 12 13 14 15 17 18 19
TICK
X_ERROR(0.01) 2 9 11 13 14 16 18 25
MR 2 9 11 13 14 16 18 25
X_ERROR(0.004) 2 9 11 13 14 16 18 25
DETECTOR(2, 0, 2) rec[-8] rec[-16]
DETECTOR(2, 2, 2) rec[-7] rec[-15]
DETECTOR(4, 2, 2) rec[-6] rec[-14]
DETECTOR(6, 2, 2) rec[-5] rec[-13]
DETECTOR(0, 4, 2) rec[-4] rec[-12]
DETECTOR(2, 4, 2) rec[-3] rec[-11]
DETECTOR(4, 4, 2) rec[-2] rec[-10]
DETECTOR(4, 6, 2) rec[-1] rec[-9]
Z_ERROR(0.01) 1 3 5 8 10 12 15 17 19
MX 1 3 5 8 10 12 15 17 19
DETECTOR(2, 0, 3) rec[-8] rec[-9] rec[-17]
DETECTOR(2, 4, 3) rec[-2] rec[-3] rec[-5] rec[-6] rec[-12]
DETECTOR(4, 2, 3) rec[-4] rec[-5] rec[-7] rec[-8] rec[-15]
DETECTOR(4, 6, 3) rec[-1] rec[-2] rec[-10]
OBSERVABLE_INCLUDE(0) rec[-3] rec[-6] rec[-9]
"""


def _mechanisms():
    """Return (detector_mask, observable0_bit, probability) per DEM error mechanism."""
    dem = stim.Circuit(CIRCUIT).detector_error_model()
    mechs = []
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = float(inst.args_copy()[0])
        det = 0
        obs = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                det ^= 1 << t.val
            elif t.is_observable_include() and t.val == 0:
                obs ^= 1
        mechs.append((det, obs, p))
    return mechs


def solve():
    mechs = _mechanisms()
    n = len(mechs)

    # Group mechanism indices by (detector mask, observable-0 bit).
    # Indices are appended in ascending order, so each list is sorted.
    groups = defaultdict(list)
    for i, (det, obs, _) in enumerate(mechs):
        groups[(det, obs)].append(i)

    # suffix[key][j] = sum of probabilities of groups[key][j:]
    suffix = {}
    for key, idxs in groups.items():
        s = [0.0] * (len(idxs) + 1)
        for j in range(len(idxs) - 1, -1, -1):
            s[j] = s[j + 1] + mechs[idxs[j]][2]
        suffix[key] = s

    count = 0
    total = 0.0
    # Count each triple a < b < c once: fix the pair (a, b), then look for
    # c > b whose detector mask equals da ^ db and whose observable bit makes
    # the XOR of the three observable bits equal 1.
    for a in range(n):
        da, oa, pa = mechs[a]
        for b in range(a + 1, n):
            db, ob, pb = mechs[b]
            key = (da ^ db, 1 ^ oa ^ ob)
            idxs = groups.get(key)
            if not idxs:
                continue
            start = bisect.bisect_right(idxs, b)
            k = len(idxs) - start
            if k <= 0:
                continue
            count += k
            total += pa * pb * suffix[key][start]

    return int(count), float(total)
