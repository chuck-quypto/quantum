import stim

CIRCUIT = """
R 0 1 2 3 4 5 6 7 8 9 10 11 12 13
DEPOLARIZE1(0.01) 0 1 2 3 4 5 6 7 8 9 10 11 12 13
MPP(0.005) Z0*Z1*Z2*Z3 Z1*Z2*Z4*Z5 Z2*Z3*Z5*Z6 X0*X1*X2*X3 X1*X2*X4*X5 X2*X3*X5*X6 Z7*Z8*Z9*Z10 Z8*Z9*Z11*Z12 Z9*Z10*Z12*Z13 X7*X8*X9*X10 X8*X9*X11*X12 X9*X10*X12*X13
DETECTOR rec[-12]
DETECTOR rec[-6]
DETECTOR rec[-11]
DETECTOR rec[-5]
DETECTOR rec[-10]
DETECTOR rec[-4]
CX 0 7 1 8 2 9 3 10 4 11 5 12 6 13
DEPOLARIZE2(0.01) 0 7 1 8 2 9 3 10 4 11 5 12 6 13
DEPOLARIZE1(0.01) 0 1 2 3 4 5 6 7 8 9 10 11 12 13
MPP(0.005) Z0*Z1*Z2*Z3 Z1*Z2*Z4*Z5 Z2*Z3*Z5*Z6 X0*X1*X2*X3 X1*X2*X4*X5 X2*X3*X5*X6 Z7*Z8*Z9*Z10 Z8*Z9*Z11*Z12 Z9*Z10*Z12*Z13 X7*X8*X9*X10 X8*X9*X11*X12 X9*X10*X12*X13
DETECTOR rec[-12] rec[-24]
DETECTOR rec[-6] rec[-18] rec[-24]
DETECTOR rec[-9] rec[-21] rec[-15]
DETECTOR rec[-3] rec[-15]
DETECTOR rec[-11] rec[-23]
DETECTOR rec[-5] rec[-17] rec[-23]
DETECTOR rec[-8] rec[-20] rec[-14]
DETECTOR rec[-2] rec[-14]
DETECTOR rec[-10] rec[-22]
DETECTOR rec[-4] rec[-16] rec[-22]
DETECTOR rec[-7] rec[-19] rec[-13]
DETECTOR rec[-1] rec[-13]
CX 0 7 1 8 2 9 3 10 4 11 5 12 6 13
DEPOLARIZE2(0.01) 0 7 1 8 2 9 3 10 4 11 5 12 6 13
DEPOLARIZE1(0.01) 0 1 2 3 4 5 6 7 8 9 10 11 12 13
MPP(0.005) Z0*Z1*Z2*Z3 Z1*Z2*Z4*Z5 Z2*Z3*Z5*Z6 X0*X1*X2*X3 X1*X2*X4*X5 X2*X3*X5*X6 Z7*Z8*Z9*Z10 Z8*Z9*Z11*Z12 Z9*Z10*Z12*Z13 X7*X8*X9*X10 X8*X9*X11*X12 X9*X10*X12*X13
DETECTOR rec[-12] rec[-24]
DETECTOR rec[-6] rec[-18] rec[-24]
DETECTOR rec[-9] rec[-21] rec[-15]
DETECTOR rec[-3] rec[-15]
DETECTOR rec[-11] rec[-23]
DETECTOR rec[-5] rec[-17] rec[-23]
DETECTOR rec[-8] rec[-20] rec[-14]
DETECTOR rec[-2] rec[-14]
DETECTOR rec[-10] rec[-22]
DETECTOR rec[-4] rec[-16] rec[-22]
DETECTOR rec[-7] rec[-19] rec[-13]
DETECTOR rec[-1] rec[-13]
M 0 1 2 3 4 5 6 7 8 9 10 11 12 13
DETECTOR rec[-14] rec[-13] rec[-12] rec[-11] rec[-26]
DETECTOR rec[-13] rec[-12] rec[-10] rec[-9] rec[-25]
DETECTOR rec[-12] rec[-11] rec[-9] rec[-8] rec[-24]
DETECTOR rec[-7] rec[-6] rec[-5] rec[-4] rec[-20]
DETECTOR rec[-6] rec[-5] rec[-3] rec[-2] rec[-19]
DETECTOR rec[-5] rec[-4] rec[-2] rec[-1] rec[-18]
OBSERVABLE_INCLUDE(0) rec[-14] rec[-13] rec[-12] rec[-11] rec[-10] rec[-9] rec[-8]
OBSERVABLE_INCLUDE(1) rec[-7] rec[-6] rec[-5] rec[-4] rec[-3] rec[-2] rec[-1]
"""


def _obs_effect(lines, idx, targets, paulis):
    out = []
    for j, ln in enumerate(lines):
        if j == idx:
            for p, q in zip(paulis, targets):
                if p != "I":
                    out.append(f"{p}_ERROR(1) {q}")
        else:
            out.append(ln)
    c = stim.Circuit("\n".join(out))
    _, obs = c.compile_detector_sampler().sample(1, separate_observables=True)
    o = obs[0]
    return int(o[0]) * 2 + int(o[1])


def solve():
    raw = [l.strip() for l in CIRCUIT.strip().splitlines() if l.strip()]
    clean = []
    channels = []  # (line index, targets, p, n_targets_per_group)
    for i, ln in enumerate(raw):
        head = ln.split()[0]
        if head.startswith("DEPOLARIZE"):
            name, rest = head.split("(")
            p = float(rest.rstrip(")"))
            tg = [int(t) for t in ln.split()[1:]]
            k = 1 if name == "DEPOLARIZE1" else 2
            for s in range(0, len(tg), k):
                channels.append((i, tg[s:s + k], p))
            clean.append("")
        elif head.startswith("MPP"):
            clean.append("MPP " + " ".join(ln.split()[1:]))
        else:
            clean.append(ln)
    lines = [l for l in clean]

    dist = [1.0, 0.0, 0.0, 0.0]
    for idx, tg, p in channels:
        k = len(tg)
        combos = []
        if k == 1:
            for a in "XYZ":
                combos.append(a)
        else:
            for a in "IXYZ":
                for b in "IXYZ":
                    if a == "I" and b == "I":
                        continue
                    combos.append(a + b)
        n = len(combos)
        new = [(1 - p) * d for d in dist]
        for pa in combos:
            e = _obs_effect(lines, idx, tg, pa)
            for s in range(4):
                new[s ^ e] += (p / n) * dist[s]
        dist = new
    return (dist[3], dist[1] + dist[2])


if __name__ == "__main__":
    print(solve())
