"""Squaring with no ancillas: s = sum_j a_j * (4^j + 2^(j+1) * a[0..j-1]).

Row j (ascending) adds, controlled on a[j], the low bits a[0..j-2] into s[j+1..2j-1] and
writes the two still-zero top bits s[2j], s[2j+1] = a_j * (C + 1 + a_{j-1}), C = carry out.
The carry chain is uncontrolled (1 Toffoli per bit), each sum bit is one controlled Toffoli.
Carries live in zero qubits of s (Gidney temporary ANDs, free uncompute); when those run
out, the carry is stored Cuccaro-style in the addend wire (1 extra Toffoli).

For n >= 4 the square of the low 4 bits is written from closed forms (8 Toffolis instead
of 11): bits 5..7 first, bits 0..4 only at the very end. Rows j >= 4 never touch
s[0..4], so those five qubits stay zero and serve as extra carry temps for every row.
Toffolis (n >= 4): n(n-1) - 4 + sum_j max(0, 3j - 2n - 5); qubits: 3n.
"""
from qwb.referees.reversible import ReversibleCircuit


def build(n: int) -> ReversibleCircuit:
    c = ReversibleCircuit(3 * n)
    a = list(range(n))
    s = list(range(n, 3 * n))

    if n >= 4:
        a0, a1, a2, a3 = a[0], a[1], a[2], a[3]
        # bits 5..7 of (a0 + 2 a1 + 4 a2 + 8 a3)^2
        c.ccx(a2, a3, s[7])            # s7 = a2 a3
        c.cx(a3, s[6])
        c.cx(s[7], s[6])
        c.ccx(a1, s[7], s[6])          # s6 = a3 ^ a2 a3 ^ a1 a2 a3
        c.cx(a3, a2)
        c.ccx(a1, a2, s[5])            # a1 (a2 ^ a3)
        c.cx(a3, a2)
        c.ccx(a0, s[7], s[5])          # s5 = a1 a2 ^ a1 a3 ^ a0 a2 a3
        start = 4
        extra = s[0:5]                 # stay zero until the end
    else:
        # row 0: a_0 * 4^0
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
            # s[2] = a1 AND NOT a0, s[3] = a1 AND a0
            c.x(prev)
            c.ccx(ctrl, prev, hi0)
            c.x(prev)
            c.cx(ctrl, hi1)
            c.cx(hi0, hi1)
            continue

        x = a[:m]                      # addend bits a[0..j-2]
        b = s[j + 1: 2 * j]            # target bits s[j+1..2j-1]
        pool = [hi1] + s[2 * j + 2:] + extra   # zero qubits usable as carry temps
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
                if k > 0:
                    c.cx(cin, t)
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
                if k > 0:
                    c.cx(cin, b[k])
                    c.cx(cin, x[k])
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

    return c
