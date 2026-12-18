"""Schoolbook multiplier built from controlled add-subtract rows (about n^2 + 3n Toffolis).

Identity (s_i = 2*a_i - 1):
    a*b = -(not a_0)*b + sum_{i=1}^{n-1} s_i * 2^(i-1) * b + 2^(n-1) * b

  * T0 = -(not a_0)*b is written as an (n+1)-bit two's complement number (n ANDs, then negate).
  * Row i adds or subtracts b at shift i-1. Subtracting is complement / add / complement,
    so every row is an uncontrolled adder: n carries plus 1 Toffoli for the new sign bit.
    The accumulator is a two's complement number that grows by one bit per row.
  * A final uncontrolled add of b at shift n-1 fixes the constant.

Carries live in temporary-AND ancillas (erased for free). The still-zero high bits of p are
borrowed as ancillas; when a row runs short, its top carries are kept in place in the b
register (CDKM MAJ / un-MAJ) for one extra Toffoli per bit. The number of appended ancillas
is chosen to minimise Toffolis * qubits.
"""
from qwb.referees.reversible import ReversibleCircuit


def _toffolis(n: int, extra: int) -> int:
    t = 2 * n - 1
    for i in range(1, n):
        g = min(n, extra + n - i - 1)
        t += n + (n - g) + 1
    g = min(n - 1, extra)
    t += (n - 1) + (n - 1 - g) + 1
    return t


def _choose_extra(n: int) -> int:
    best_e, best_score = None, None
    for extra in range(1, n + 1):
        score = _toffolis(n, extra) * (4 * n + extra)
        if best_score is None or score < best_score:
            best_e, best_score = extra, score
    return best_e


def _carries(c, B, Q, pool):
    """Compute the carries of Q + B. loc[j] holds the carry into bit j (j = 1..len(B))."""
    m = len(B)
    g = min(m, len(pool))
    loc = [None] * (m + 1)
    for j in range(m):
        loc[j + 1] = pool[j] if j < g else B[j]
    c.and_compute(B[0], Q[0], loc[1])
    for j in range(1, m):
        cin = loc[j]
        if j < g:
            k = loc[j + 1]
            c.cx(cin, B[j])
            c.cx(cin, Q[j])
            c.and_compute(B[j], Q[j], k)
            c.cx(cin, k)
        else:
            c.cx(B[j], Q[j])
            c.cx(B[j], cin)
            c.ccx(cin, Q[j], B[j])
    return loc, g


def _sums(c, B, Q, loc, g):
    """Erase the carries and leave Q = Q + B (mod 2^len(B)); B is restored."""
    m = len(B)
    for j in range(m - 1, 0, -1):
        cin = loc[j]
        if j < g:
            k = loc[j + 1]
            c.cx(cin, k)
            c.and_uncompute(B[j], Q[j], k)
            c.cx(cin, B[j])
            c.cx(B[j], Q[j])
        else:
            c.ccx(cin, Q[j], B[j])
            c.cx(B[j], cin)
            c.cx(cin, Q[j])
    c.and_uncompute(B[0], Q[0], loc[1])
    c.cx(B[0], Q[0])


def build(n: int) -> ReversibleCircuit:
    if n == 1:
        c = ReversibleCircuit(4)
        c.ccx(0, 1, 2)
        return c

    n_extra = _choose_extra(n)
    c = ReversibleCircuit(4 * n + n_extra)
    a = list(range(n))
    b = list(range(n, 2 * n))
    p = list(range(2 * n, 4 * n))
    extra = list(range(4 * n, 4 * n + n_extra))

    # T0 = -(not a_0) * b as an (n+1)-bit two's complement number in p[0..n].
    c.x(a[0])
    for j in range(n):
        c.ccx(a[0], b[j], p[j])
    c.x(a[0])
    for j in range(n + 1):
        c.x(p[j])
    # increment p[0..n]; z[j] = AND of p[0..j-1]
    z = [None, p[0]] + p[n + 1:2 * n]
    for j in range(1, n):
        c.and_compute(z[j], p[j], z[j + 1])
    for j in range(n, 0, -1):
        c.cx(z[j], p[j])
        if j >= 2:
            c.and_uncompute(z[j - 1], p[j - 1], z[j])
    c.x(p[0])

    # Rows 1..n-1: add b (a_i = 1) or subtract b (a_i = 0) at shift i-1.
    for i in range(1, n):
        Q = p[i - 1:i - 1 + n]
        hb = p[n + i - 1]          # current sign bit
        top = p[n + i]             # new sign bit (zero)
        pool = extra + p[n + i + 1:2 * n]
        ctrl = a[i]

        c.x(ctrl)                  # ctrl now 1 means "subtract"
        for w in Q + [hb]:
            c.cx(ctrl, w)

        loc, g = _carries(c, b, Q, pool)
        cn = loc[n]
        # new sign bit = hb AND NOT c_n ; hb ^= c_n
        c.x(cn)
        c.ccx(hb, cn, top)
        c.x(cn)
        c.cx(cn, hb)
        _sums(c, b, Q, loc, g)

        for w in Q + [hb, top]:
            c.cx(ctrl, w)
        c.x(ctrl)

    # Final constant: add b at shift n-1 (mod 2^(2n)).
    Q = p[n - 1:2 * n - 1]
    top = p[2 * n - 1]
    loc, g = _carries(c, b[:n - 1], Q[:n - 1], extra)
    cin = loc[n - 1]
    bn = b[n - 1]
    qn = Q[n - 1]
    c.cx(cin, bn)
    c.cx(cin, qn)
    c.ccx(bn, qn, top)
    c.cx(cin, top)
    c.cx(cin, bn)
    c.cx(bn, qn)
    _sums(c, b[:n - 1], Q[:n - 1], loc, g)

    return c
