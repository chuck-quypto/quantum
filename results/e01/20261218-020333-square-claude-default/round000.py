"""Squaring with no ancillas: s = sum_j a_j * (4^j + 2^(j+1) * a[0..j-1]).

Row j (ascending) adds, controlled on a[j], the low bits a[0..j-2] into s[j+1..2j-1] and
writes the two still-zero top bits s[2j], s[2j+1] = a_j * (C + 1 + a_{j-1}), C = carry out.
The carry chain is uncontrolled (1 Toffoli per bit), each sum bit is one controlled Toffoli.
Carries live in the still-zero high bits of s (Gidney temporary ANDs, free uncompute); when
those run out, the carry is stored Cuccaro-style in the addend wire (1 extra Toffoli).
Toffolis: n(n-1) - 1 + sum_j max(0, 3j - 2n); qubits: 3n.
"""
from qwb.referees.reversible import ReversibleCircuit


def build(n: int) -> ReversibleCircuit:
    c = ReversibleCircuit(3 * n)
    a = list(range(n))
    s = list(range(n, 3 * n))

    # row 0: a_0 * 4^0
    c.cx(a[0], s[0])

    for j in range(1, n):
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
        pool = [hi1] + s[2 * j + 2:]   # zero qubits usable as carry temps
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

    return c
