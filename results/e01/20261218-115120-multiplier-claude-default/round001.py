"""Schoolbook multiplier from add-subtract rows with an implicit sign (n^2 + 2n - 1 Toffolis),
plus borrowing of the lowest finished product bits as carry ancillas.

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
  * Row n is the same step in add mode, after which R = 2ab.

Carries live in temporary-AND ancillas (erased for free). The still-zero high bits of p
are borrowed as ancillas; when a row runs short, its upper carries are kept in place in
the b register (CDKM MAJ / un-MAJ) for one extra Toffoli per bit.

New here: the late rows are the ones short of space, and by then the lowest product bits
are final and never touched again. p[0] = a_0 AND b_0 is erased for free after row 2 and
recomputed at the very end (1 Toffoli); p[1] = a_0 b_1 xor a_1 b_0 is erased after row 3
(1 Toffoli + free erase) and recomputed at the end (2 Toffolis). Both serve as clean
ancillas for every later row, replacing appended qubits. The number of appended ancillas
and borrowed bits is chosen to minimise Toffolis * qubits.
"""
from qwb.referees.reversible import ReversibleCircuit

_BORROW_COST = {0: 0, 1: 1, 2: 4}


def _toffolis(n: int, extra: int, m: int) -> int:
    t = 2 * n
    for i in range(2, n + 1):
        avail = extra + (n - i) + min(m, i - 2) - 1
        g = min(n - 1, avail)
        t += 1 + (2 * n - 1 - g)
    return t + _BORROW_COST[m]


def _choose(n: int):
    best, best_score = None, None
    for m in range(0, min(2, n - 2) + 1):
        for extra in range(1, n + 1):
            score = _toffolis(n, extra, m) * (4 * n + extra)
            if best_score is None or score < best_score:
                best, best_score = (extra, m), score
    return best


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

    n_extra, n_borrow = _choose(n)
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
    borrowed = []
    for i in range(2, n + 1):
        if n_borrow >= 1 and i == 3:
            # p[0] is final (= a_0 AND b_0): erase it for free and borrow it.
            c.and_uncompute(a[0], b[0], p[0])
            borrowed.append(p[0])
        if n_borrow >= 2 and i == 4:
            # p[1] is final (= a_0 b_1 xor a_1 b_0): erase it and borrow it.
            c.ccx(a[0], b[1], p[1])
            c.and_uncompute(a[1], b[0], p[1])
            borrowed.append(p[1])

        lo = p[i - 2]
        Q = p[i - 1:i - 1 + n]
        top = p[n + i - 1]
        pool = borrowed + extra + p[n + i:2 * n]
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

    # Restore the borrowed low product bits.
    if len(borrowed) >= 2:
        c.and_compute(a[1], b[0], p[1])
        c.ccx(a[0], b[1], p[1])
    if len(borrowed) >= 1:
        c.and_compute(a[0], b[0], p[0])

    return c
