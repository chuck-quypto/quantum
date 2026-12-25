"""Low-ancilla schoolbook multiplier using Gidney's controlled adder hybridized with
Cuccaro's in-place MAJ/UMA, reusing unwritten high bits of p as clean ancillas."""
from qwb.referees.reversible import ReversibleCircuit


def ctrl_add_into(c, ctrl, b, y, carry, z):
    """If ctrl == 1: (y, carry) += b, where carry starts at 0.
    z: list of clean zero ancillas with len(z) >= 1; all return to 0.
    Uses Gidney's temporary-AND carries for the first g = min(n, len(z)) bits
    and Cuccaro's in-place MAJ/UMA carries for the remaining n - g bits.
    Cost: 3*n + 1 - g Toffolis (2*n + 1 when g == n)."""
    n = len(b)
    g = min(n, len(z))

    # Forward sweep: Gidney temporary-AND carries (z[j] = c_{j+1})
    c.and_compute(b[0], y[0], z[0])
    for j in range(1, g):
        c.cx(z[j - 1], b[j])
        c.cx(z[j - 1], y[j])
        c.and_compute(b[j], y[j], z[j])
        c.cx(z[j - 1], z[j])

    # Forward sweep: Cuccaro in-place MAJ carries (y[j] = c_{j+1})
    for j in range(g, n):
        prev = z[g - 1] if j == g else y[j - 1]
        c.cx(y[j], b[j])
        c.cx(y[j], prev)
        c.ccx(prev, b[j], y[j])

    # Conditional carry-out
    top_carry = z[n - 1] if g == n else y[n - 1]
    c.ccx(ctrl, top_carry, carry)

    # Backward sweep: Cuccaro controlled UMA
    for j in range(n - 1, g - 1, -1):
        prev = z[g - 1] if j == g else y[j - 1]
        c.ccx(prev, b[j], y[j])
        c.cx(prev, b[j])
        c.cx(y[j], prev)
        c.ccx(ctrl, b[j], y[j])
        c.cx(prev, b[j])

    # Backward sweep: Gidney uncompute carries + controlled sum
    for j in range(g - 1, 0, -1):
        c.cx(z[j - 1], z[j])
        c.and_uncompute(b[j], y[j], z[j])
        c.cx(z[j - 1], y[j])
        c.ccx(ctrl, b[j], y[j])
        c.cx(z[j - 1], b[j])

    c.and_uncompute(b[0], y[0], z[0])
    c.ccx(ctrl, b[0], y[0])


def _best_ancillas(n: int) -> int:
    best_k = 1
    best_cost = None
    for k in range(1, n + 1):
        r = n - k
        extra = r * (r + 1) // 2
        toffolis = n + (n - 1) * (2 * n + 1) + extra
        cost = (4 * n + k) * toffolis
        if best_cost is None or cost < best_cost:
            best_cost = cost
            best_k = k
    return best_k


def build(n: int) -> ReversibleCircuit:
    if n == 1:
        c = ReversibleCircuit(4)
        c.ccx(0, 1, 2)
        return c

    k = _best_ancillas(n)
    c = ReversibleCircuit(4 * n + k)
    a = list(range(n))
    b = list(range(n, 2 * n))
    p = list(range(2 * n, 4 * n))
    anc = list(range(4 * n, 4 * n + k))

    # i = 0: p[0..n-1] starts at zero, so write a[0] & b directly.
    for j in range(n):
        c.ccx(a[0], b[j], p[j])

    # i = 1..n-1: controlled-add b into p[i..i+n-1] with carry into p[i+n],
    # reusing the still-zero upper bits p[i+n+1..2n-1] together with anc.
    for i in range(1, n):
        zeros = p[i + n + 1 :] + anc
        ctrl_add_into(c, a[i], b, p[i : i + n], p[i + n], zeros)

    return c
