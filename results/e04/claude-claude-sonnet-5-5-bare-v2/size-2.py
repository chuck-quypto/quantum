import numpy as np


def solve():
    errors = []
    nd = 0
    for line in DEM_TEXT.splitlines():
        line = line.strip()
        if not line.startswith("error"):
            continue
        head, rest = line.split(")", 1)
        p = float(head.split("(")[1])
        dets = []
        obs = False
        for tok in rest.split():
            if tok.startswith("D"):
                d = int(tok[1:])
                dets.append(d)
                nd = max(nd, d + 1)
            elif tok.startswith("L"):
                obs = True
        errors.append((p, dets, obs))

    size = 1 << (nd + 1)
    idx = np.arange(size)
    dist = np.zeros(size)
    dist[0] = 1.0
    for p, dets, obs in errors:
        mask = 0
        for d in dets:
            mask ^= 1 << d
        if obs:
            mask ^= 1 << nd
        dist = (1 - p) * dist + p * dist[idx ^ mask]

    # bit nd is the observable; syndrome s has entries s and s | (1<<nd)
    half = 1 << nd
    a = dist[:half]
    b = dist[half:]
    return float(np.minimum(a, b).sum())
