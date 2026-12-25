"""Bipolar {-1, +1} schoolbook multiplier using unconditional Gidney/Cuccaro adders.

Using the identity:
    a = (a_0 - 1) + sum_{i=1}^{n-1} 2^(i-1) * (2*a_i - 1) + 2^(n-1)

each bit a_i (i = 1..n-1) selects +b or -b rather than +b or 0. Subtraction is
performed via one's-complement flipping controlled by ~a_i (0 Toffolis) around an
unconditional Gidney/Cuccaro addition (n + 1 Toffolis instead of 2n + 1), halving
the asymptotic Toffoli count from ~2n^2 to ~n^2 while reusing unwritten high bits
of p as clean ancillas.
"""
from qwb.referees.reversible import ReversibleCircuit


def negate_unsigned(c, x, sign_bit, z):
    """Set (x, sign_bit) = (-x) mod 2^(n+1), where sign_bit starts at 0.
    x: n >= 2 qubits; z: >= n - 1 clean zero ancillas (all return to 0).
    Cost: n - 1 Toffolis."""
    n = len(x)
    for q in x:
        c.x(q)
    c.x(sign_bit)

    c.and_compute(x[0], x[1], z[0])
    for j in range(2, n):
        c.and_compute(z[j - 2], x[j], z[j - 1])

    c.cx(z[n - 2], sign_bit)

    for j in range(n - 1, 1, -1):
        c.and_uncompute(z[j - 2], x[j], z[j - 1])
        c.cx(z[j - 2], x[j])

    c.and_uncompute(x[0], x[1], z[0])
    c.cx(x[0], x[1])
    c.x(x[0])


def add_into_ext(c, b, y, top, top2, z):
    """Unconditionally compute (y, top, top2) += b mod 2^(n+2).
    b: n >= 2 qubits (unchanged); z: >= 1 clean zero ancillas (all return to 0).
    Uses Gidney temporary-AND carries for the first g = min(n, len(z)) bits
    and Cuccaro in-place MAJ/UMA for the remaining n - g bits.
    Cost: 2*n + 1 - g Toffolis (n + 1 when g == n)."""
    n = len(b)
    g = min(n, len(z))

    # Forward sweep: Gidney carries (z[j] = c_{j+1})
    c.and_compute(b[0], y[0], z[0])
    for j in range(1, g):
        c.cx(z[j - 1], b[j])
        c.cx(z[j - 1], y[j])
        c.and_compute(b[j], y[j], z[j])
        c.cx(z[j - 1], z[j])

    # Forward sweep: Cuccaro MAJ carries (y[j] = c_{j+1})
    for j in range(g, n):
        prev = z[g - 1] if j == g else y[j - 1]
        c.cx(y[j], b[j])
        c.cx(y[j], prev)
        c.ccx(prev, b[j], y[j])

    # Propagate carry-out c_n into (top, top2) mod 4
    top_carry = z[n - 1] if g == n else y[n - 1]
    c.ccx(top_carry, top, top2)
    c.cx(top_carry, top)

    # Backward sweep: Cuccaro UMA
    for j in range(n - 1, g - 1, -1):
        prev = z[g - 1] if j == g else y[j - 1]
        c.ccx(prev, b[j], y[j])
        c.cx(y[j], prev)
        c.cx(y[j], b[j])
        c.cx(b[j], y[j])
        c.cx(prev, y[j])

    # Backward sweep: Gidney uncompute carries + sum
    for j in range(g - 1, 0, -1):
        c.cx(z[j - 1], z[j])
        c.and_uncompute(b[j], y[j], z[j])
        c.cx(z[j - 1], b[j])
        c.cx(b[j], y[j])

    c.and_uncompute(b[0], y[0], z[0])
    c.cx(b[0], y[0])


def add_into_mod(c, b, y, top, z):
    """Unconditionally compute (y, top) += b mod 2^(n+1).
    b: n >= 2 qubits (unchanged); z: >= 1 clean zero ancillas (all return to 0).
    Uses Gidney carries for g = min(n - 1, len(z)) bits, Cuccaro MAJ/UMA for
    bits g..n-2, and folds bit n-1's carry directly into top.
    Cost: 2*n - 1 - g Toffolis (n when g == n - 1)."""
    n = len(b)
    g = min(n - 1, len(z))

    # Forward sweep: Gidney carries (z[j] = c_{j+1})
    c.and_compute(b[0], y[0], z[0])
    for j in range(1, g):
        c.cx(z[j - 1], b[j])
        c.cx(z[j - 1], y[j])
        c.and_compute(b[j], y[j], z[j])
        c.cx(z[j - 1], z[j])

    # Forward sweep: Cuccaro MAJ carries (y[j] = c_{j+1}) for j = g..n-2
    for j in range(g, n - 1):
        prev = z[g - 1] if j == g else y[j - 1]
        c.cx(y[j], b[j])
        c.cx(y[j], prev)
        c.ccx(prev, b[j], y[j])

    # Bit n-1 and carry-out XORed directly into top
    prev = z[n - 2] if g == n - 1 else y[n - 2]
    c.cx(prev, b[n - 1])
    c.cx(prev, y[n - 1])
    c.ccx(b[n - 1], y[n - 1], top)
    c.cx(prev, top)
    c.cx(prev, b[n - 1])
    c.cx(b[n - 1], y[n - 1])

    # Backward sweep: Cuccaro UMA for j = n-2..g
    for j in range(n - 2, g - 1, -1):
        prev = z[g - 1] if j == g else y[j - 1]
        c.ccx(prev, b[j], y[j])
        c.cx(y[j], prev)
        c.cx(y[j], b[j])
        c.cx(b[j], y[j])
        c.cx(prev, y[j])

    # Backward sweep: Gidney uncompute carries + sum
    for j in range(g - 1, 0, -1):
        c.cx(z[j - 1], z[j])
        c.and_uncompute(b[j], y[j], z[j])
        c.cx(z[j - 1], b[j])
        c.cx(b[j], y[j])

    c.and_uncompute(b[0], y[0], z[0])
    c.cx(b[0], y[0])


def _best_ancillas(n: int) -> int:
    best_k = 1
    best_cost = None
    for k in range(1, n + 1):
        toffolis = 2 * n - 1
        for i in range(1, n):
            g = min(n, (n - 1 - i) + k)
            toffolis += 2 * n + 1 - g
        toffolis += 2 * n - 1 - min(n - 1, k)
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

    # Step 0: p[0..n] = (a[0] - 1) * b in (n+1)-bit signed two's complement.
    c.x(a[0])
    for j in range(n):
        c.ccx(a[0], b[j], p[j])
    c.x(a[0])
    negate_unsigned(c, p[:n], p[n], p[n + 1 :])

    # Steps i = 1..n-1: add 2^(i-1) * (2*a[i] - 1) * b into p[0..n+i].
    for i in range(1, n):
        c.cx(p[n + i - 1], p[n + i])
        target = p[i - 1 : n + i + 1]
        c.x(a[i])
        for q in target:
            c.cx(a[i], q)

        zeros = p[n + i + 1 :] + anc
        add_into_ext(c, b, target[:n], target[n], target[n + 1], zeros)

        for q in target:
            c.cx(a[i], q)
        c.x(a[i])

    # Final step: unconditionally add 2^(n-1) * b into p[0..2n-1] mod 2^(2n).
    add_into_mod(c, b, p[n - 1 : 2 * n - 1], p[2 * n - 1], anc)

    return c
