"""Lookup via ANF split: address = (xh: low a bits, xl: high b bits).
T_k(x) = XOR over xl-monomials S of  m_S(xl) * g_{k,S}(xh).
All xh monomials are materialised once (2^a - a - 1 ANDs, kept in ancillas), so every g_{k,S}
is a free CNOT-combination of them. xl monomials are walked depth-first (2^b - b - 1 ANDs,
b - 1 ancillas), and each non-constant one costs at most one Toffoli per output bit.
The split b is chosen per n by minimising Toffolis * qubits."""
from qwb.referees.reversible import ReversibleCircuit


def _anf(n, table):
    res = []
    for k in range(8):
        arr = [(table[x] >> k) & 1 for x in range(1 << n)]
        for i in range(n):
            bit = 1 << i
            for x in range(1 << n):
                if x & bit:
                    arr[x] ^= arr[x ^ bit]
        res.append(arr)
    return res


def _gen(n, b, anf):
    a = n - b
    ops = []
    tof = [0]
    xl = list(range(a, n))
    out = list(range(n, n + 8))
    nxt = n + 8

    # all monomials of xh
    mono = {}
    for i in range(a):
        mono[1 << i] = i
    computes = []
    for mask in range(1, 1 << a):
        if mask & (mask - 1) == 0:
            continue
        low = mask & -mask
        rest = mask ^ low
        q = nxt
        nxt += 1
        mono[mask] = q
        ops.append(("and", mono[rest], mono[low], q))
        tof[0] += 1
        computes.append((mono[rest], mono[low], q))

    anc = list(range(nxt, nxt + max(0, b - 1)))
    nq = nxt + max(0, b - 1)

    def leaf(ctrl, sl):
        base = sl << a
        for k in range(8):
            row = anf[k]
            const = row[base]
            nonconst = [sh for sh in range(1, 1 << a) if row[base | sh]]
            if ctrl is None:
                for sh in nonconst:
                    ops.append(("cx", mono[sh], out[k]))
                if const:
                    ops.append(("x", out[k]))
            else:
                if const:
                    ops.append(("cx", ctrl, out[k]))
                if nonconst:
                    p = mono[nonconst[0]]
                    others = [mono[sh] for sh in nonconst[1:]]
                    for o in others:
                        ops.append(("cx", o, p))
                    ops.append(("ccx", ctrl, p, out[k]))
                    tof[0] += 1
                    for o in reversed(others):
                        ops.append(("cx", o, p))

    def walk(ctrl, level, sl, depth):
        if level == 0:
            leaf(ctrl, sl)
            return
        bit = xl[level - 1]
        walk(ctrl, level - 1, sl, depth)
        sl2 = sl | (1 << (level - 1))
        if ctrl is None:
            walk(bit, level - 1, sl2, depth)
        else:
            t = anc[depth]
            ops.append(("and", ctrl, bit, t))
            tof[0] += 1
            walk(t, level - 1, sl2, depth + 1)
            ops.append(("unand", ctrl, bit, t))

    walk(None, b, 0, 0)

    for (r, l, q) in reversed(computes):
        ops.append(("unand", r, l, q))

    return ops, nq, tof[0]


def build(n: int) -> ReversibleCircuit:
    table = [((x * 0x9E3779B1 + n * 0x7F4A7C15) % (1 << 32)) >> 24 for x in range(1 << n)]
    anf = _anf(n, table)
    best = None
    for b in range(0, n + 1):
        ops, nq, tof = _gen(n, b, anf)
        key = (tof * nq, nq, tof)
        if best is None or key < best[0]:
            best = (key, ops, nq)
    _, ops, nq = best
    c = ReversibleCircuit(nq)
    for op in ops:
        kind = op[0]
        if kind == "x":
            c.x(op[1])
        elif kind == "cx":
            c.cx(op[1], op[2])
        elif kind == "ccx":
            c.ccx(op[1], op[2], op[3])
        elif kind == "and":
            c.and_compute(op[1], op[2], op[3])
        else:
            c.and_uncompute(op[1], op[2], op[3])
    return c
