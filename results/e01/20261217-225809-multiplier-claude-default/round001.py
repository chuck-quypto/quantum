"""Schoolbook multiplier with unconditional carries and controlled sum bits.

Row 0 writes a[0] AND b[j] straight into p[j] (n Toffolis).
Row i >= 1 adds a[i] * b into p[i : i + n + 1]:
  * compute the carries of p[i : i + n] + b without the control (1 Toffoli per bit),
  * carry-out: p[i + n] ^= a[i] AND c_n (1 Toffoli),
  * walking back down, erase each carry and apply p[i + j] ^= a[i] AND (b[j] xor c_j)
    (1 Toffoli per bit).
Carries live in temporary-AND ancillas (erased for free). The still-zero high bits of p
are borrowed as carry ancillas, so only A < n extra qubits are appended. Rows that run short
of ancillas keep their top carries in place in the b register (CDKM MAJ / un-MAJ), which
costs one extra Toffoli per such bit. A is chosen to minimise Toffolis * qubits.
"""
from qwb.referees.reversible import ReversibleCircuit


def _choose_extra(n: int) -> int:
    best_a, best_score = None, None
    for extra in range(1, n + 1):
        m = n - extra
        toffolis = 2 * n * n - 1 + m * (m + 1) // 2
        qubits = 4 * n + extra
        score = toffolis * qubits
        if best_score is None or score < best_score:
            best_a, best_score = extra, score
    return best_a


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

    # Row 0: p is zero, so the partial product is written directly.
    for j in range(n):
        c.ccx(a[0], b[j], p[j])

    for i in range(1, n):
        q = p[i:i + n]
        top = p[i + n]
        pool = extra + p[i + n + 1:2 * n]   # zero qubits usable as carry ancillas
        g = min(n, len(pool))               # bits 0..g-1 use ancilla carries; g..n-1 in-place
        ctrl = a[i]

        # loc[j] is the qubit holding carry c_j (carry into bit j), for j = 1..n
        loc = [None] * (n + 1)
        for j in range(n):
            loc[j + 1] = pool[j] if j < g else b[j]

        # Forward sweep: compute carries.
        c.and_compute(b[0], q[0], loc[1])
        for j in range(1, n):
            cin = loc[j]
            if j < g:
                k = loc[j + 1]
                c.cx(cin, b[j])
                c.cx(cin, q[j])
                c.and_compute(b[j], q[j], k)
                c.cx(cin, k)
            else:
                c.cx(b[j], q[j])
                c.cx(b[j], cin)
                c.ccx(cin, q[j], b[j])

        # Carry-out into the (zero) top bit, controlled on a[i].
        c.ccx(ctrl, loc[n], top)

        # Backward sweep: erase carries, apply controlled sum bits.
        for j in range(n - 1, 0, -1):
            cin = loc[j]
            if j < g:
                k = loc[j + 1]
                c.cx(cin, k)
                c.and_uncompute(b[j], q[j], k)
                c.ccx(ctrl, b[j], q[j])
                c.cx(cin, b[j])
                c.cx(cin, q[j])
            else:
                c.ccx(cin, q[j], b[j])
                c.cx(b[j], cin)
                c.cx(b[j], q[j])
                c.cx(cin, b[j])
                c.ccx(ctrl, b[j], q[j])
                c.cx(cin, b[j])
        c.and_uncompute(b[0], q[0], loc[1])
        c.ccx(ctrl, b[0], q[0])

    return c
