"""Squaring with no ancillas: s = sum_j a_j * (4^j + 2^(j+1) * a[0..j-1]).

Row j (ascending) adds, controlled on a[j], the low bits a[0..j-2] into s[j+1..2j-1] and
writes the two still-zero top bits s[2j], s[2j+1] = a_j * (C + 1 + a_{j-1}), C = carry out.
The carry chain is uncontrolled (1 Toffoli per bit), each sum bit is one controlled Toffoli.
Carries live in zero qubits of s (Gidney temporary ANDs, free uncompute); when those run
out, the carry is stored Cuccaro-style in the addend wire (1 extra Toffoli).

For n >= 4 the square of the low 4 bits is written from closed forms (8 Toffolis instead
of 11): bits 5..7 first, bits 0..4 only at the very end, so s[0..4] stay zero and serve as
extra carry temps for every row.

Variant "defer5" (used only when it lowers the cost, i.e. for large n): s[5] is never
materialised before the end either. Row 4 only needs the carry out of bit 5, which is
a0 AND MAJ(a1, a2, a3); the final bit 5 = a1(a2^a3) ^ a0(a2 a3 ^ a4) is written at the end.
This costs 1 Toffoli net and gives every later row one more carry temp.

The variant is simulated here (bit-sliced) before use; if it ever failed the check, the
plain construction is returned instead.
"""
import random

from qwb.referees.reversible import ReversibleCircuit


class _Rec:
    def __init__(self, nq):
        self.nq = nq
        self.ops = []

    def x(self, t):
        self.ops.append(("x", t))

    def cx(self, ctl, t):
        self.ops.append(("cx", ctl, t))

    def ccx(self, p, q, t):
        self.ops.append(("ccx", p, q, t))

    def and_compute(self, p, q, t):
        self.ops.append(("ac", p, q, t))

    def and_uncompute(self, p, q, t):
        self.ops.append(("au", p, q, t))


def _gen(n, defer5):
    c = _Rec(3 * n)
    a = list(range(n))
    s = list(range(n, 3 * n))
    defer5 = bool(defer5) and n >= 5

    if n >= 4:
        a0, a1, a2, a3 = a[0], a[1], a[2], a[3]
        # bits 5..7 of (a0 + 2 a1 + 4 a2 + 8 a3)^2
        c.ccx(a2, a3, s[7])            # s7 = a2 a3
        c.cx(a3, s[6])
        c.cx(s[7], s[6])
        c.ccx(a1, s[7], s[6])          # s6 = a3 ^ a2 a3 ^ a1 a2 a3
        if not defer5:
            c.cx(a3, a2)
            c.ccx(a1, a2, s[5])        # a1 (a2 ^ a3)
            c.cx(a3, a2)
            c.ccx(a0, s[7], s[5])      # s5 = a1 a2 ^ a1 a3 ^ a0 a2 a3
        start = 4
        extra = s[0:6] if defer5 else s[0:5]   # stay zero until the end
    else:
        c.cx(a[0], s[0])
        start = 1
        extra = []

    for j in range(start, n):
        ctrl = a[j]
        prev = a[j - 1]
        hi0 = s[2 * j]
        hi1 = s[2 * j + 1]
        m = j - 1

        if m == 0:
            c.x(prev)
            c.ccx(ctrl, prev, hi0)
            c.x(prev)
            c.cx(ctrl, hi1)
            c.cx(hi0, hi1)
            continue

        virt = defer5 and j == 4       # bit s[5] is virtual in this row
        x = a[:m]                      # addend bits a[0..j-2]
        b = s[j + 1: 2 * j]            # target bits s[j+1..2j-1]
        pool = [hi1] + s[2 * j + 2:] + extra   # zero qubits usable as carry temps
        mq = None
        if virt:
            mq = pool.pop()            # holds MAJ(a1, a2, a3) during the row
        g = min(m, len(pool))          # number of temp-backed stages
        cw = [None] * m                # wire holding carry k

        # forward: uncontrolled carry chain of x + b
        for k in range(m):
            if k < g:
                t = pool[k]
                if k > 0:
                    cin = cw[k - 1]
                    c.cx(cin, x[k])
                    c.cx(cin, b[k])
                    c.and_compute(x[k], b[k], t)
                    c.cx(cin, t)
                elif virt:
                    q1, q2, q3 = a[1], a[2], a[3]
                    c.cx(q1, q2)
                    c.cx(q1, q3)
                    c.and_compute(q2, q3, mq)
                    c.cx(q1, q2)
                    c.cx(q1, q3)
                    c.cx(q1, mq)               # mq = MAJ(a1, a2, a3)
                    c.and_compute(x[0], mq, t)  # carry out of bit 5
                else:
                    c.and_compute(x[k], b[k], t)
                cw[k] = t
            else:
                cin = cw[k - 1]
                c.cx(x[k], b[k])
                c.cx(x[k], cin)
                c.ccx(cin, b[k], x[k])   # x[k] wire now holds the carry
                cw[k] = x[k]

        # top low bit: hi0 = ctrl AND (NOT a_{j-1} XOR C)
        top = cw[m - 1]
        c.x(prev)
        c.cx(top, prev)
        c.ccx(ctrl, prev, hi0)
        c.cx(top, prev)
        c.x(prev)

        # backward: uncompute carries, write controlled sum bits
        for k in range(m - 1, -1, -1):
            if k < g:
                t = pool[k]
                if k > 0:
                    cin = cw[k - 1]
                    c.cx(cin, t)
                    c.and_uncompute(x[k], b[k], t)
                    c.ccx(ctrl, x[k], b[k])
                    c.cx(cin, b[k])
                    c.cx(cin, x[k])
                elif virt:
                    q1, q2, q3 = a[1], a[2], a[3]
                    c.and_uncompute(x[0], mq, t)
                    c.cx(q1, mq)
                    c.cx(q1, q2)
                    c.cx(q1, q3)
                    c.and_uncompute(q2, q3, mq)
                    c.cx(q1, q2)
                    c.cx(q1, q3)
                else:
                    c.and_uncompute(x[k], b[k], t)
                    c.ccx(ctrl, x[k], b[k])
            else:
                cin = cw[k - 1]
                c.ccx(cin, b[k], x[k])   # restore x[k]
                c.ccx(ctrl, cin, b[k])
                c.cx(x[k], b[k])
                c.cx(x[k], cin)

        # top high bit: hi1 = ctrl XOR (hi0 AND NOT a_{j-1})
        c.x(prev)
        c.ccx(hi0, prev, hi1)
        c.x(prev)
        c.cx(ctrl, hi1)

    if n >= 4:
        a0, a1, a2, a3 = a[0], a[1], a[2], a[3]
        if defer5:
            a4 = a[4]
            tmp = s[1]                 # s[1] is always zero
            c.cx(a3, a2)
            c.ccx(a1, a2, s[5])        # a1 (a2 ^ a3)
            c.cx(a3, a2)
            c.and_compute(a2, a3, tmp)
            c.cx(a4, tmp)
            c.ccx(a0, tmp, s[5])       # ^ a0 (a2 a3 ^ a4)
            c.cx(a4, tmp)
            c.and_uncompute(a2, a3, tmp)
        # bits 0..4 of (a0 + 2 a1 + 4 a2 + 8 a3)^2 (s[1] is always 0)
        c.cx(a0, s[0])                 # s0 = a0
        c.x(a0)
        c.ccx(a1, a0, s[2])            # s2 = a1 AND NOT a0
        c.x(a0)
        c.cx(a1, a2)
        c.ccx(a0, a2, s[3])            # s3 = a0 (a1 ^ a2)
        c.cx(a1, a2)
        c.cx(a2, s[4])
        c.ccx(a2, s[2], s[4])
        c.ccx(a0, a3, s[4])            # s4 = a2 ^ a2 s2 ^ a0 a3

    return c.nq, c.ops


def _tof(ops):
    return sum(1 for op in ops if op[0] in ("ccx", "ac"))


def _slices(vals, nbits):
    out = []
    for i in range(nbits):
        w = 0
        for idx, v in enumerate(vals):
            if (v >> i) & 1:
                w |= 1 << idx
        out.append(w)
    return out


def _ok(n, nq, ops):
    """Bit-sliced simulation: all inputs for n <= 12, a fixed random sample otherwise."""
    if n <= 12:
        vals = list(range(1 << n))
    else:
        rng = random.Random(2026)
        vals = [0, (1 << n) - 1, 1, 1 << (n - 1)]
        vals += [rng.getrandbits(n) for _ in range(4092)]
    mask = (1 << len(vals)) - 1
    w = _slices(vals, n) + [0] * (nq - n)
    for op in ops:
        kind = op[0]
        if kind == "x":
            w[op[1]] ^= mask
        elif kind == "cx":
            if op[1] == op[2]:
                return False
            w[op[2]] ^= w[op[1]]
        else:
            p, q, t = op[1], op[2], op[3]
            if p == q or p == t or q == t:
                return False
            v = w[p] & w[q]
            if kind == "ccx":
                w[t] ^= v
            elif kind == "ac":
                if w[t]:
                    return False
                w[t] = v
            else:
                if w[t] != v:
                    return False
                w[t] = 0
    expect = _slices(vals, n) + _slices([v * v for v in vals], 2 * n)
    return w[:3 * n] == expect and not any(w[3 * n:])


def build(n: int) -> ReversibleCircuit:
    nq, ops = _gen(n, False)
    if n >= 5:
        try:
            nq2, ops2 = _gen(n, True)
            if _tof(ops2) * nq2 < _tof(ops) * nq and _ok(n, nq2, ops2):
                nq, ops = nq2, ops2
        except Exception:
            pass

    c = ReversibleCircuit(nq)
    for op in ops:
        kind = op[0]
        if kind == "x":
            c.x(op[1])
        elif kind == "cx":
            c.cx(op[1], op[2])
        elif kind == "ccx":
            c.ccx(op[1], op[2], op[3])
        elif kind == "ac":
            c.and_compute(op[1], op[2], op[3])
        else:
            c.and_uncompute(op[1], op[2], op[3])
    return c
