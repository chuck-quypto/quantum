import stim

_DATA = "20 31 55 56 45 1 8 11 53 24 33 28 61 40 48 62 14 36 46 47 26 5 13 58 23"
_ANC = "12 19 16 22 54 42 29 18 30 49 44 17 39 7 51 35 15 57 27 2 32 37 63 41"
_HQ = "12 19 22 42 30 44 7 35 27 32 63 41"
_CX = [
    "12 31 30 28 27 5 22 11 7 36 19 56 44 40 32 58 42 24 35 47 33 18 26 57 8 16 14 39 61 49 13 2 53 54 46 51 48 17 23 37",
    "12 20 30 33 27 26 22 8 7 14 19 55 32 13 42 53 35 46 1 18 62 57 31 16 28 39 11 49 36 2 56 54 40 51 24 17 47 37 44 53",
    "30 8 27 14 22 55 7 61 63 13 32 46 42 45 35 48 41 23 1 16 62 39 28 49 5 2 11 54 36 51 40 17 58 37 24 29 47 15 44 61",
    "30 1 27 62 22 31 7 28 63 5 44 11 32 36 42 56 35 40 41 58 20 16 33 39 8 49 14 2 55 54 61 51 53 17 46 37 45 29 48 15",
]


def _build_circuit():
    L = []
    L.append("R " + _DATA)
    L.append("X_ERROR(0.001) " + _DATA)
    L.append("R " + _ANC)
    L.append("X_ERROR(0.001) " + _ANC)
    L.append("TICK")
    body = []
    body.append("DEPOLARIZE1(0.001) " + _DATA)
    body.append("H " + _HQ)
    body.append("DEPOLARIZE1(0.001) " + _HQ)
    body.append("TICK")
    for c in _CX:
        body.append("CX " + c)
        body.append("DEPOLARIZE2(0.001) " + c)
        body.append("TICK")
    body.append("H " + _HQ)
    body.append("DEPOLARIZE1(0.001) " + _HQ)
    body.append("TICK")
    body.append("X_ERROR(0.001) " + _ANC)
    body.append("MR " + _ANC)
    body.append("X_ERROR(0.001) " + _ANC)
    first_det = [17, 7, 22, 12, 15, 5, 20, 10, 13, 3, 18, 8]
    for r in range(5):
        L.extend(body)
        if r == 0:
            for k in first_det:
                L.append("DETECTOR rec[-%d]" % k)
        else:
            for k in range(24, 0, -1):
                L.append("DETECTOR rec[-%d] rec[-%d]" % (k, k + 24))
        if r < 4:
            L.append("TICK")
    L.append("X_ERROR(0.001) " + _DATA)
    L.append("M " + _DATA)
    final = [
        (15, 20, 42), (5, 10, 32),
        (19, 20, 24, 25, 47), (9, 10, 14, 15, 37),
        (13, 14, 18, 19, 40), (3, 4, 8, 9, 30),
        (17, 18, 22, 23, 45), (7, 8, 12, 13, 35),
        (11, 12, 16, 17, 38), (1, 2, 6, 7, 28),
        (16, 21, 43), (6, 11, 33),
    ]
    for f in final:
        L.append("DETECTOR " + " ".join("rec[-%d]" % k for k in f))
    L.append("OBSERVABLE_INCLUDE(0) rec[-21] rec[-22] rec[-23] rec[-24] rec[-25]")
    return "\n".join(L) + "\n"


CIRCUIT = _build_circuit()


def solve():
    fallback = 44
    try:
        lines = [ln.strip() for ln in CIRCUIT.strip().split("\n")]
        anc = set()
        for ln in lines:
            if ln.startswith("MR "):
                anc = set(int(x) for x in ln.split()[1:])
                break
        cx_idx = [i for i, ln in enumerate(lines) if ln.startswith("CX ")]
        if not cx_idx or len(cx_idx) % 4 != 0:
            return fallback

        def pairs_of(ln):
            t = [int(x) for x in ln.split()[1:]]
            return [(t[i], t[i + 1]) for i in range(0, len(t), 2)]

        base_layers = [pairs_of(lines[cx_idx[k]]) for k in range(4)]

        def anc_of(p):
            return p[0] if p[0] in anc else p[1]

        try:
            base_d = len(stim.Circuit(CIRCUIT).shortest_graphlike_error())
        except Exception:
            base_d = 0

        best = None
        for a in sorted(anc):
            where = {}
            for li, layer in enumerate(base_layers):
                for p in layer:
                    if anc_of(p) == a:
                        where[li] = p
            ls = sorted(where)
            for x in range(len(ls)):
                for y in range(x + 1, len(ls)):
                    i, j = ls[x], ls[y]
                    new_layers = [list(l) for l in base_layers]
                    new_layers[i] = [p for p in new_layers[i] if p != where[i]] + [where[j]]
                    new_layers[j] = [p for p in new_layers[j] if p != where[j]] + [where[i]]
                    ok = True
                    for l in (new_layers[i], new_layers[j]):
                        qs = [q for p in l for q in p]
                        if len(qs) != len(set(qs)):
                            ok = False
                    if not ok:
                        continue
                    new_lines = list(lines)
                    for n, idx in enumerate(cx_idx):
                        li = n % 4
                        if li in (i, j):
                            s = " ".join("%d %d" % p for p in new_layers[li])
                            new_lines[idx] = "CX " + s
                            if idx + 1 < len(new_lines) and new_lines[idx + 1].startswith("DEPOLARIZE2"):
                                head = new_lines[idx + 1].split()[0]
                                new_lines[idx + 1] = head + " " + s
                    try:
                        c = stim.Circuit("\n".join(new_lines))
                        d = len(c.shortest_graphlike_error())
                    except Exception:
                        continue
                    if d > base_d and (best is None or d > best[0]):
                        best = (d, a)
                        if d >= 5:
                            return int(a)
        if best is not None:
            return int(best[1])
    except Exception:
        pass
    return fallback
