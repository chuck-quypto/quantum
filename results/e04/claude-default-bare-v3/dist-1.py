import itertools
from functools import lru_cache

import stim

_COORDS = """QUBIT_COORDS(1, 1) 1
QUBIT_COORDS(2, 0) 2
QUBIT_COORDS(3, 1) 3
QUBIT_COORDS(5, 1) 5
QUBIT_COORDS(6, 0) 6
QUBIT_COORDS(7, 1) 7
QUBIT_COORDS(9, 1) 9
QUBIT_COORDS(1, 3) 12
QUBIT_COORDS(2, 2) 13
QUBIT_COORDS(3, 3) 14
QUBIT_COORDS(4, 2) 15
QUBIT_COORDS(5, 3) 16
QUBIT_COORDS(6, 2) 17
QUBIT_COORDS(7, 3) 18
QUBIT_COORDS(8, 2) 19
QUBIT_COORDS(9, 3) 20
QUBIT_COORDS(10, 2) 21
QUBIT_COORDS(0, 4) 22
QUBIT_COORDS(1, 5) 23
QUBIT_COORDS(2, 4) 24
QUBIT_COORDS(3, 5) 25
QUBIT_COORDS(4, 4) 26
QUBIT_COORDS(5, 5) 27
QUBIT_COORDS(6, 4) 28
QUBIT_COORDS(7, 5) 29
QUBIT_COORDS(8, 4) 30
QUBIT_COORDS(9, 5) 31
QUBIT_COORDS(1, 7) 34
QUBIT_COORDS(2, 6) 35
QUBIT_COORDS(3, 7) 36
QUBIT_COORDS(4, 6) 37
QUBIT_COORDS(5, 7) 38
QUBIT_COORDS(6, 6) 39
QUBIT_COORDS(7, 7) 40
QUBIT_COORDS(8, 6) 41
QUBIT_COORDS(9, 7) 42
QUBIT_COORDS(10, 6) 43
QUBIT_COORDS(0, 8) 44
QUBIT_COORDS(1, 9) 45
QUBIT_COORDS(2, 8) 46
QUBIT_COORDS(3, 9) 47
QUBIT_COORDS(4, 8) 48
QUBIT_COORDS(5, 9) 49
QUBIT_COORDS(6, 8) 50
QUBIT_COORDS(7, 9) 51
QUBIT_COORDS(8, 8) 52
QUBIT_COORDS(9, 9) 53
QUBIT_COORDS(4, 10) 59
QUBIT_COORDS(8, 10) 63
"""

_DATA = "1 3 5 7 9 12 14 16 18 20 23 25 27 29 31 34 36 38 40 42 45 47 49 51 53"
_ANC = "2 6 13 15 17 19 21 22 24 26 28 30 35 37 39 41 43 44 46 48 50 52 59 63"
_XA = "2 6 15 19 24 28 37 41 46 50 59 63"
_C1 = "2 3 24 25 46 47 15 16 37 38 6 7 28 29 50 51 19 20 41 42 23 22 45 44 14 13 36 35 27 26 49 48 18 17 40 39 31 30 53 52"
_C2 = "2 1 24 23 46 45 15 14 37 36 6 5 28 27 50 49 19 18 41 40 12 22 34 44 3 13 25 35 16 26 38 48 7 17 29 39 20 30 42 52"
_C3 = "24 14 46 36 15 5 37 27 59 49 28 18 50 40 19 9 41 31 63 53 12 13 34 35 25 26 47 48 16 17 38 39 29 30 51 52 20 21 42 43"
_C4 = "24 12 46 34 15 3 37 25 59 47 28 16 50 38 19 7 41 29 63 51 1 13 23 35 14 26 36 48 5 17 27 39 18 30 40 52 9 21 31 43"

_ANC_XY = [(2, 0), (6, 0), (2, 2), (4, 2), (6, 2), (8, 2), (10, 2), (0, 4),
           (2, 4), (4, 4), (6, 4), (8, 4), (2, 6), (4, 6), (6, 6), (8, 6),
           (10, 6), (0, 8), (2, 8), (4, 8), (6, 8), (8, 8), (4, 10), (8, 10)]

_DET0 = """DETECTOR(0, 4, 0) rec[-17]
DETECTOR(0, 8, 0) rec[-7]
DETECTOR(2, 2, 0) rec[-22]
DETECTOR(2, 6, 0) rec[-12]
DETECTOR(4, 4, 0) rec[-15]
DETECTOR(4, 8, 0) rec[-5]
DETECTOR(6, 2, 0) rec[-20]
DETECTOR(6, 6, 0) rec[-10]
DETECTOR(8, 4, 0) rec[-13]
DETECTOR(8, 8, 0) rec[-3]
DETECTOR(10, 2, 0) rec[-18]
DETECTOR(10, 6, 0) rec[-8]
"""

_FINAL = """DETECTOR(0, 4, 5) rec[-15] rec[-20] rec[-42]
DETECTOR(0, 8, 5) rec[-5] rec[-10] rec[-32]
DETECTOR(2, 2, 5) rec[-19] rec[-20] rec[-24] rec[-25] rec[-47]
DETECTOR(2, 6, 5) rec[-9] rec[-10] rec[-14] rec[-15] rec[-37]
DETECTOR(4, 4, 5) rec[-13] rec[-14] rec[-18] rec[-19] rec[-40]
DETECTOR(4, 8, 5) rec[-3] rec[-4] rec[-8] rec[-9] rec[-30]
DETECTOR(6, 2, 5) rec[-17] rec[-18] rec[-22] rec[-23] rec[-45]
DETECTOR(6, 6, 5) rec[-7] rec[-8] rec[-12] rec[-13] rec[-35]
DETECTOR(8, 4, 5) rec[-11] rec[-12] rec[-16] rec[-17] rec[-38]
DETECTOR(8, 8, 5) rec[-1] rec[-2] rec[-6] rec[-7] rec[-28]
DETECTOR(10, 2, 5) rec[-16] rec[-21] rec[-43]
DETECTOR(10, 6, 5) rec[-6] rec[-11] rec[-33]
OBSERVABLE_INCLUDE(0) rec[-21] rec[-22] rec[-23] rec[-24] rec[-25]
"""


def _round(t, pre0="", pre2="", pre3="", pre5="", pre6=""):
    s = pre0
    s += "DEPOLARIZE1(0.001) " + _DATA + "\n"
    s += "H " + _XA + "\nDEPOLARIZE1(0.001) " + _XA + "\nTICK\n"
    s += "CX " + _C1 + "\nDEPOLARIZE2(0.001) " + _C1 + "\nTICK\n"
    s += pre2
    s += "CX " + _C2 + "\nDEPOLARIZE2(0.001) " + _C2 + "\nTICK\n"
    s += pre3
    s += "CX " + _C3 + "\nDEPOLARIZE2(0.001) " + _C3 + "\nTICK\n"
    s += "CX " + _C4 + "\nDEPOLARIZE2(0.001) " + _C4 + "\nTICK\n"
    s += pre5
    s += "H " + _XA + "\nDEPOLARIZE1(0.001) " + _XA + "\nTICK\n"
    s += pre6
    s += "X_ERROR(0.001) " + _ANC + "\nMR " + _ANC + "\nX_ERROR(0.001) " + _ANC + "\n"
    if t == 0:
        s += _DET0
    else:
        for i, (x, y) in enumerate(_ANC_XY):
            s += "DETECTOR(%d, %d, %d) rec[%d] rec[%d]\n" % (x, y, t, -24 + i, -48 + i)
    return s


CIRCUIT = (
    _COORDS
    + "R " + _DATA + "\nX_ERROR(0.001) " + _DATA + "\n"
    + "R " + _ANC + "\nX_ERROR(0.001) " + _ANC + "\nTICK\n"
    + _round(0) + "TICK\n"
    + _round(1) + "TICK\n"
    + _round(2, pre3="E(0.0002) X27 X29 X36\n", pre6="E(0.0002) Z36 Z18 Z3 Z1\n") + "TICK\n"
    + _round(3, pre0="E(0.0002) Z29 Z45 Z27\n", pre5="E(0.0002) X18 X42 X14\n") + "TICK\n"
    + _round(4, pre2="E(0.0002) X5 X25\n")
    + "X_ERROR(0.001) " + _DATA + "\nM " + _DATA + "\n"
    + _FINAL
)

INF = 10 ** 9


def solve():
    circuit = stim.Circuit(CIRCUIT)
    dem = circuit.detector_error_model().flattened()
    coords = dem.get_detector_coordinates()

    # Detectors of the same basis as the observable: those whose ancilla
    # position already has a detector in the first round.
    zpos = set()
    for d, c in coords.items():
        if len(c) >= 3 and c[2] == 0:
            zpos.add((c[0], c[1]))
    zdet = set(d for d, c in coords.items() if (c[0], c[1]) in zpos)

    # Project every mechanism onto those detectors + observable 0.
    sigs = set()
    for inst in dem:
        if inst.type != "error":
            continue
        dets = set()
        obs = 0
        for tg in inst.targets_copy():
            if tg.is_relative_detector_id():
                if tg.val in zdet:
                    dets ^= {tg.val}
            elif tg.is_logical_observable_id():
                if tg.val == 0:
                    obs ^= 1
        if not dets and not obs:
            continue
        sigs.add((frozenset(dets), obs))

    ids = sorted(zdet)
    idx = {d: i for i, d in enumerate(ids)}
    B = len(ids)
    n = B + 1

    adj = [[] for _ in range(n)]
    hyper = []
    for dets, obs in sigs:
        dl = sorted(dets)
        if len(dl) == 0:
            adj[B].append((B, obs))
        elif len(dl) == 1:
            u = idx[dl[0]]
            adj[u].append((B, obs))
            adj[B].append((u, obs))
        elif len(dl) == 2:
            u, v = idx[dl[0]], idx[dl[1]]
            adj[u].append((v, obs))
            adj[v].append((u, obs))
        else:
            hyper.append((frozenset(idx[d] for d in dl), obs))

    # D[r][u][v]: shortest walk u->v with observable parity r.
    D = [[[INF] * n for _ in range(n)] for _ in range(2)]
    for s in range(n):
        dist = {(s, 0): 0}
        frontier = [(s, 0)]
        while frontier:
            nxt = []
            for (u, p) in frontier:
                du = dist[(u, p)]
                for (v, q) in adj[u]:
                    key = (v, p ^ q)
                    if key not in dist:
                        dist[key] = du + 1
                        nxt.append(key)
            frontier = nxt
        for (v, p), dv in dist.items():
            D[p][s][v] = dv
    odd = min(D[1][v][v] for v in range(n))

    def join_cost(T):
        T = list(T)
        m = len(T)

        @lru_cache(maxsize=None)
        def f(mask, q):
            if mask == 0:
                return 0 if q == 0 else INF
            i = (mask & -mask).bit_length() - 1
            rest = mask & (mask - 1)
            u = T[i]
            best = INF
            for r in (0, 1):
                c = D[r][u][B]
                if c < INF:
                    v = f(rest, q ^ r)
                    if c + v < best:
                        best = c + v
            j = 0
            mm = rest
            while mm:
                if mm & 1:
                    w = T[j]
                    for r in (0, 1):
                        c = D[r][u][w]
                        if c < INF:
                            v = f(rest ^ (1 << j), q ^ r)
                            if c + v < best:
                                best = c + v
                mm >>= 1
                j += 1
            return best

        full = (1 << m) - 1
        return f(full, 0), f(full, 1)

    best = odd  # no hyperedges used
    for k in range(1, len(hyper) + 1):
        if k >= best:
            break
        for comb in itertools.combinations(hyper, k):
            T = set()
            b = 0
            for dets, obs in comb:
                T ^= dets
                b ^= obs
            if k + (len(T) + 1) // 2 >= best:
                continue
            p = 1 ^ b
            c0, c1 = join_cost(sorted(T))
            cp = c0 if p == 0 else c1
            cn = c1 if p == 0 else c0
            cand = k + min(cp, cn + odd)
            if cand < best:
                best = cand
    return int(best)


if __name__ == "__main__":
    print(solve())
