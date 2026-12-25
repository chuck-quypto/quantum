"""LSB-peeled bipolar {-1, +1} schoolbook multiplier with delayed p[0] ancilla reuse.

Splitting b = b_0 + 2 * b_hi (where b_hi = b[1..n-1] has width m = n - 1) gives:
    a * b = a_0 * b_0 + 2 * (b_0 * a[1..n-1] + a * b_hi)

Applying the bipolar identity to a * b_hi:
    a * b_hi = (a_0 - 1) * b_hi + sum_{i=1}^{n-1} 2^(i-1) * (2*a_i - 1) * b_hi + 2^(n-1) * b_hi

reduces every adder width from n to n - 1 while keeping p[0] at zero throughout
the entire multiplication so p[0] serves as an extra free clean ancilla on every
step, setting p[0] = a_0 & b_0 as the final gate.
"""
from qwb.referees.reversible import ReversibleCircuit


def add_into_ext(c, b, y, top, top2, z):
    """Unconditionally compute (y, top, top2) += b mod 2^(m+2).
    b: m >= 2 qubits (unchanged); z: >= 1 clean zero ancillas (all return to 0).
    Uses Gidney temporary-AND carries for the first g = min(m, len(z)) bits
    and Cuccaro in-place MAJ/UMA for the remaining m - g bits.
    Cost: 2*m + 1 - g Toffolis (m + 1 when g == m)."""
    m = len(b)
    g = min(m, len(z))

    # Forward sweep: Gidney carries (z[j] = c_{j+1})
    c.and_compute(b[0], y[0], z[0])
    for j in range(1, g):
        c.cx(z[j - 1], b[j])
        c.cx(z[j - 1], y[j])
        c.and_compute(b[j], y[j], z[j])
        c.cx(z[j - 1], z[j])

    # Forward sweep: Cuccaro MAJ carries (y[j] = c_{j+1})
    for j in range(g, m):
        prev = z[g - 1] if j == g else y[j - 1]
        c.cx(y[j], b[j])
        c.cx(y[j], prev)
        c.ccx(prev, b[j], y[j])

    # Propagate carry-out c_m into (top, top2) mod 4
    top_carry = z[m - 1] if g == m else y[m - 1]
    c.ccx(top_carry, top, top2)
    c.cx(top_carry, top)

    # Backward sweep: Cuccaro UMA
    for j in range(m - 1, g - 1, -1):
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
    """Unconditionally compute (y, top) += b mod 2^(m+1).
    b: m >= 2 qubits (unchanged); z: >= 1 clean zero ancillas (all return to 0).
    Uses Gidney carries for g = min(m - 1, len(z)) bits, Cuccaro MAJ/UMA for
    bits g..m-2, and folds bit m-1's carry directly into top.
    Cost: 2*m - 1 - g Toffolis (m when g == m - 1)."""
    m = len(b)
    g = min(m - 1, len(z))

    # Forward sweep: Gidney carries (z[j] = c_{j+1})
    c.and_compute(b[0], y[0], z[0])
    for j in range(1, g):
        c.cx(z[j - 1], b[j])
        c.cx(z[j - 1], y[j])
        c.and_compute(b[j], y[j], z[j])
        c.cx(z[j - 1], z[j])

    # Forward sweep: Cuccaro MAJ carries (y[j] = c_{j+1}) for j = g..m-2
    for j in range(g, m - 1):
        prev = z[g - 1] if j == g else y[j - 1]
        c.cx(y[j], b[j])
        c.cx(y[j], prev)
        c.ccx(prev, b[j], y[j])

    # Bit m-1 and carry-out XORed directly into top
    prev = z[m - 2] if g == m - 1 else y[m - 2]
    c.cx(prev, b[m - 1])
    c.cx(prev, y[m - 1])
    c.ccx(b[m - 1], y[m - 1], top)
    c.cx(prev, top)
    c.cx(prev, b[m - 1])
    c.cx(b[m - 1], y[m - 1])

    # Backward sweep: Cuccaro UMA for j = m-2..g
    for j in range(m - 2, g - 1, -1):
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
    m = n - 1
    best_k = 0
    best_cost = None
    for k in range(0, n):
        pool_len = k + 1
        # Step A (m) + Step 0 (m + sub_into_mod) + Final (add_into_mod) + p[0] (1)
        g_mod = min(m - 1, pool_len)
        toffolis = m + m + 2 * (2 * m - 1 - g_mod) + 1
        for i in range(1, n):
            g = min(m, (n - 1 - i) + pool_len)
            toffolis += 2 * m + 1 - g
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

    if n == 2:
        c = ReversibleCircuit(8)
        c.ccx(0, 2, 4)
        c.ccx(1, 3, 6)
        c.ccx(4, 6, 7)
        c.cx(7, 6)
        c.cx(0, 1)
        c.cx(2, 3)
        c.ccx(1, 3, 5)
        c.cx(0, 1)
        c.cx(2, 3)
        c.cx(4, 5)
        c.cx(6, 5)
        c.cx(7, 5)
        return c

    k = _best_ancillas(n)
    c = ReversibleCircuit(4 * n + k)
    a = list(range(n))
    b = list(range(n, 2 * n))
    p = list(range(2 * n, 4 * n))
    anc = list(range(4 * n, 4 * n + k))

    m = n - 1
    b_hi = b[1:]
    pool = [p[0]] + anc

    # Step A: p[1..n-1] = b[0] * a[1..n-1] (keeping p[0] == 0 as a clean ancilla).
    for j in range(1, n):
        c.ccx(b[0], a[j], p[j])

    # Step 0: p[1..n] = b[0] * a[1..n-1] + (a[0] - 1) * b_hi in n-bit two's complement.
    t = p[n + 1 :]
    c.x(a[0])
    for j in range(m):
        c.and_compute(a[0], b_hi[j], t[j])
    c.x(a[0])

    for q in p[1 : n + 1]:
        c.x(q)
    add_into_mod(c, t, p[1 : n], p[n], pool)
    for q in p[1 : n + 1]:
        c.x(q)

    c.x(a[0])
    for j in range(m):
        c.and_uncompute(a[0], b_hi[j], t[j])
    c.x(a[0])

    # Steps i = 1..n-1: add 2^(i-1) * (2*a[i] - 1) * b_hi into p[1..n+i].
    for i in range(1, n):
        c.cx(p[n + i - 1], p[n + i])
        target = p[i : n + i + 1]
        c.x(a[i])
        for q in target:
            c.cx(a[i], q)

        zeros = p[n + i + 1 :] + pool
        add_into_ext(c, b_hi, target[:m], target[m], target[m + 1], zeros)

        for q in target:
            c.cx(a[i], q)
        c.x(a[i])

    # Final step: unconditionally add 2^(n-1) * b_hi into p[1..2n-1] mod 2^(2n-1).
    add_into_mod(c, b_hi, p[n : 2 * n - 1], p[2 * n - 1], pool)

    # Set p[0] = a[0] & b[0] after freeing it from the ancilla pool.
    c.ccx(a[0], b[0], p[0])

    return c
