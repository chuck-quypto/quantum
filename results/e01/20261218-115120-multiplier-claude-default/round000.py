"""Schoolbook multiplier from add-subtract rows with an implicit sign (n^2 + 2n - 1 Toffolis).

Work with R = 2 * accumulator, where p[k] holds bit k+1 of R and bit 0 of R is never stored.
With d_i = not a_i and A_i = a mod 2^(i+1), the invariant after row i is

    R_i = (A_i - 2^i) * (2b + 1) - (a mod 2^i) = 2 * (A_i - 2^i) * b - d_i * 2^i

The multiplicand 2b + 1 is never zero, so the sign of R_i is exactly d_i. The sign is
therefore never stored: the new top bit of each row is (d_{i-1} xor carry-out), a CNOT.

  * Row 0: p[j] = d_0 AND (not b_j)                     (R_0 = -d_0 * (2b + 1), n Toffolis)
  * Row i (1 <= i <= n-1) adds (2 a_i - 1) * 2^(i-1) * (2b + 1) - a_{i-1} * 2^(i-1).
    Subtracting is complement / add / complement. In both modes the lowest window bit
    becomes x0 xor d_{i-1} and the carry into the n-bit adder is
    ctrl xor (x0 AND d_{i-1}): 1 Toffoli (free in row 1, where it is a_0 xor a_1).
    The adder costs n Toffolis and writes its carry-out straight into the new top bit.
  * Row n is the same step in add mode (the constant 2^(n-1) * (2b + 1) - a_{n-1} * 2^(n-1)),
    after which R = 2ab.

Carries live in temporary-AND ancillas (erased for free). The still-zero high bits of p
are borrowed as ancillas; when a row runs short, its upper carries are kept in place in
the b register (CDKM MAJ / un-MAJ) for one extra Toffoli per bit. The number of appended
ancillas is chosen to minimise Toffolis * qubits.
"""
from qwb.referees.reversible import ReversibleCircuit


def _toffolis(n: int, extra: int) -> int:
    t = 2 * n
    for i in range(2, n + 1):
        avail = extra + (n - i) - 1
        g = min(n - 1, avail)
        t += 1 + (2 * n - 1 - g)
    return t


def _choose_extra(n: int) -> int:
    best_e, best_score = None, None
    for extra in range(1, n + 1):
        score = _toffolis(n, extra) * (4 * n + extra)
        if best_score is None or score < best_score:
            best_e, best_score = extra, score
    return best_e


def _add(c, B, Q, cin, top, anc):
    """Q += B + cin (mod 2^len(B)); top ^= carry-out. B, cin and anc are restored."""
    m = len(B)
    g = min(m - 1, len(anc))
    loc = [cin]                      # loc[j] = qubit holding the carry into bit j
    for j in range(m - 1):
        cj = loc[j]
        if j < g:
            k = anc[j]
            c.cx(cj, B[j])
            c.cx(cj, Q[j])
            c.and_compute(B[j], Q[j], k)
            c.cx(cj, k)
            loc.append(k)
        else:
            c.cx(B[j], Q[j])
            c.cx(B[j], cj)
            c.ccx(cj, Q[j], B[j])
            loc.append(B[j])

    # Top bit: carry-out goes directly into `top`, sum bit is finished.
    j = m - 1
    cj = loc[j]
    c.cx(cj, B[j])
    c.cx(cj, Q[j])
    c.ccx(B[j], Q[j], top)
    c.cx(cj, top)
    c.cx(cj, B[j])
    c.cx(B[j], Q[j])

    for j in range(m - 2, -1, -1):
        cj = loc[j]
        if j < g:
            k = anc[j]
            c.cx(cj, k)
            c.and_uncompute(B[j], Q[j], k)
            c.cx(cj, B[j])
            c.cx(B[j], Q[j])
        else:
            c.ccx(cj, Q[j], B[j])
            c.cx(B[j], cj)
            c.cx(cj, Q[j])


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

    # Row 0: p[j] = (not a_0) AND (not b_j).
    c.x(a[0])
    for j in range(n):
        c.x(b[j])
        c.ccx(a[0], b[j], p[j])
        c.x(b[j])
    c.x(a[0])

    # Row 1: carry-in is a_0 xor a_1 (held in the a_0 qubit), control is not a_1.
    Q = p[0:n]
    top = p[n]
    pool = extra + p[n + 1:2 * n]
    c.cx(a[1], a[0])
    c.x(a[1])
    for w in Q:
        c.cx(a[1], w)
    _add(c, b, Q, a[0], top, pool)
    for w in Q:
        c.cx(a[1], w)
    c.x(a[1])
    c.cx(a[1], a[0])
    c.x(a[0])
    c.cx(a[0], top)
    c.x(a[0])

    # Rows 2..n (row n is the final constant, always in add mode).
    for i in range(2, n + 1):
        lo = p[i - 2]
        Q = p[i - 1:i - 1 + n]
        top = p[n + i - 1]
        pool = extra + p[n + i:2 * n]
        K = pool[0]
        anc = pool[1:]
        prev = a[i - 1]
        ctrl = a[i] if i < n else None

        c.x(prev)                          # prev now holds d_{i-1}
        c.and_compute(lo, prev, K)
        if ctrl is not None:
            c.x(ctrl)                      # ctrl now 1 means "subtract"
            c.cx(ctrl, K)
            for w in Q:
                c.cx(ctrl, w)

        _add(c, b, Q, K, top, anc)

        if ctrl is not None:
            for w in Q:
                c.cx(ctrl, w)
            c.cx(ctrl, K)
            c.x(ctrl)
        c.and_uncompute(lo, prev, K)
        c.cx(prev, lo)
        c.cx(prev, top)
        c.x(prev)

    return c
