import itertools

# [[5,1,3]] code. Each Pauli is a length-10 binary vector (x bits | z bits).
N = 5
STABILIZERS = ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]

# PAULI_CHANNEL_1(pX=0.02, pY=0.01, pZ=0.05); identity gets the remainder.
PROB = {"I": 1 - 0.02 - 0.01 - 0.05, "X": 0.02, "Y": 0.01, "Z": 0.05}

_BITS = {"I": (0, 0), "X": (1, 0), "Z": (0, 1), "Y": (1, 1)}


def _to_vec(s):
    x = [_BITS[c][0] for c in s]
    z = [_BITS[c][1] for c in s]
    return tuple(x + z)


def _add(a, b):
    return tuple((i + j) % 2 for i, j in zip(a, b))


def _symplectic(a, b):
    ax, az = a[:N], a[N:]
    bx, bz = b[:N], b[N:]
    return sum(ax[i] * bz[i] + az[i] * bx[i] for i in range(N)) % 2


def _pauli_str(v):
    return "".join(
        {(0, 0): "I", (1, 0): "X", (0, 1): "Z", (1, 1): "Y"}[(v[i], v[N + i])]
        for i in range(N)
    )


def _stabilizer_group():
    gens = [_to_vec(s) for s in STABILIZERS]
    group = set()
    for bits in itertools.product((0, 1), repeat=len(gens)):
        v = tuple([0] * 2 * N)
        for b, g in zip(bits, gens):
            if b:
                v = _add(v, g)
        group.add(v)
    return group


def solve():
    stabs = [_to_vec(s) for s in STABILIZERS]
    group = _stabilizer_group()
    paulis = [
        "".join(p) for p in itertools.product("IXYZ", repeat=N)
    ]

    def syndrome(v):
        return tuple(_symplectic(v, g) for g in stabs)

    def weight(s):
        return sum(1 for c in s if c != "I")

    # Minimum-weight correction set for every syndrome.
    best = {}
    for s in paulis:
        v = _to_vec(s)
        syn = syndrome(v)
        w = weight(s)
        if syn not in best or w < best[syn][0]:
            best[syn] = (w, [v])
        elif w == best[syn][0]:
            best[syn][1].append(v)

    # Ties among minimum-weight corrections are broken uniformly at random.
    # A deterministic tie-break would change the answer, so this is the
    # averaged (tie-break-independent) value.
    total = 0.0
    for e_str in paulis:
        e = _to_vec(e_str)
        p = 1.0
        for c in e_str:
            p *= PROB[c]
        corrections = best[syndrome(e)][1]
        fails = 0
        for c in corrections:
            residual = _add(e, c)  # syndrome is zero by construction
            if residual not in group:
                fails += 1
        total += p * fails / len(corrections)

    return float(total)


if __name__ == "__main__":
    print(solve())
