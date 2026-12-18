import itertools


def solve():
    n = 5
    gens = ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]
    bits = {"I": (0, 0), "X": (1, 0), "Y": (1, 1), "Z": (0, 1)}

    def to_xz(s):
        x = z = 0
        for i, c in enumerate(s):
            a, b = bits[c]
            x |= a << i
            z |= b << i
        return x, z

    g = [to_xz(s) for s in gens]

    def syndrome(p):
        x, z = p
        s = 0
        for k, (gx, gz) in enumerate(g):
            if (bin(gx & z).count("1") + bin(gz & x).count("1")) & 1:
                s |= 1 << k
        return s

    # Stabilizer group (16 elements)
    stab = set()
    for combo in itertools.product([0, 1], repeat=len(g)):
        x = z = 0
        for c, (gx, gz) in zip(combo, g):
            if c:
                x ^= gx
                z ^= gz
        stab.add((x, z))

    probs = {"I": 1 - 0.02 - 0.01 - 0.05, "X": 0.02, "Y": 0.01, "Z": 0.05}

    errors = []
    for combo in itertools.product("IXYZ", repeat=n):
        x = z = 0
        w = 0
        pr = 1.0
        for i, c in enumerate(combo):
            a, b = bits[c]
            x |= a << i
            z |= b << i
            if c != "I":
                w += 1
            pr *= probs[c]
        errors.append(((x, z), w, pr))

    # Minimum-weight correction per syndrome (perfect code: unique)
    best = {}
    for p, w, _ in errors:
        s = syndrome(p)
        if s not in best or w < best[s][1]:
            best[s] = (p, w)

    total = 0.0
    for (x, z), w, pr in errors:
        cx, cz = best[syndrome((x, z))][0]
        if (x ^ cx, z ^ cz) not in stab:
            total += pr
    return float(total)


if __name__ == "__main__":
    print(solve())
