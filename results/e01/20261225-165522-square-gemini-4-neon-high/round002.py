"""Zero-ancilla shifted-binary LSB-first squaring via X_j = A_j - 2^{j-1}.

Uses the recurrence X_{j+1} = X_j + 2^{j-1} * (2*a_j - 1) whose digit
s_j = 2*a_j - 1 in {-1, +1} is never zero, replacing controlled additions with
uncontrolled 2's-complement additions at j Toffolis per step (all Gidney):
- n <= 4: specialized zero-ancilla circuits.
- 5 <= n <= 9: zero-ancilla (3n qubits) shifted-binary squaring with 4 delayed
  low bits, optimal 4-Toffoli X_4^2[4..6] bootstrap, and _add_final conversion
  (37 Toffolis on 24 qubits at n = 8).
- n >= 10: zero-ancilla (3n qubits) shifted-binary squaring with 6 delayed low
  bits, zero-overhead 13-Toffoli pebbled bootstrap of X_6^2[6..10], _add_final
  conversion, and optimal 5-Toffoli low-6 reconstruction
  (155 Toffolis on 48 qubits at n = 16).
"""

from qwb.referees.reversible import ReversibleCircuit


def _step_x(
    c: ReversibleCircuit, a: list[int], s: list[int], j: int, z: list[int]
) -> None:
    """Update s[j..2j] from (A_j - 2^{j-1})^2 to (A_{j+1} - 2^j)^2 for j >= 3."""
    b = s[j : 2 * j - 2]
    L = j - 2
    K = min(len(z), L)
    S = L - K

    neg = a[j]
    c.x(neg)

    for qb in b:
        c.cx(neg, qb)

    c.and_compute(a[0], b[0], z[0])
    c_prev = z[0]

    for i in range(1, S + 1):
        c.cx(a[i], b[i])
        c.cx(a[i], c_prev)
        c.ccx(c_prev, b[i], a[i])
        c_prev = a[i]

    for i in range(S + 1, L):
        zi = z[i - S]
        c.cx(c_prev, a[i])
        c.cx(c_prev, b[i])
        c.and_compute(a[i], b[i], zi)
        c.cx(c_prev, zi)
        c_prev = zi

    # Turnaround on top 3 bits s[2j-2..2j] in 2 Toffolis
    u = s[2 * j - 2]
    p = a[j - 2]
    q = a[j - 1]

    c.and_compute(u, neg, s[2 * j])

    c.cx(neg, u)
    c.cx(u, p)
    c.cx(u, c_prev)
    c.and_compute(p, c_prev, s[2 * j - 1])
    c.cx(u, c_prev)
    c.cx(u, p)
    c.cx(neg, u)
    c.cx(q, s[2 * j - 1])
    c.x(s[2 * j - 1])
    c.cx(neg, s[2 * j - 1])
    c.cx(p, s[2 * j - 1])
    c.cx(c_prev, s[2 * j - 1])

    c.cx(p, u)
    c.cx(c_prev, u)
    c.x(u)

    for i in range(L - 1, S, -1):
        zi = z[i - S]
        prev_c = z[i - S - 1] if i > S + 1 else (a[S] if S > 0 else z[0])
        c.cx(prev_c, zi)
        c.and_uncompute(a[i], b[i], zi)
        c.cx(prev_c, a[i])
        c.cx(a[i], b[i])

    for i in range(S, 0, -1):
        prev_c = a[i - 1] if i > 1 else z[0]
        c.ccx(prev_c, b[i], a[i])
        c.cx(a[i], prev_c)
        c.cx(prev_c, b[i])

    c.and_uncompute(a[0], b[0], z[0])
    c.cx(a[0], b[0])

    for qb in b:
        c.cx(neg, qb)
    c.x(neg)


def _init_x4_hi(c: ReversibleCircuit, a: list[int], s: list[int]) -> None:
    """Compute s[4..6] of (A_4 - 8)^2 directly in 4 Toffolis, leaving s[0..3] zero."""
    g1 = s[0]

    # g1 = a[0] & a[2]
    c.and_compute(a[0], a[2], g1)

    # s[5] = (g1 ^ a[0] ^ a[1]) & (1 ^ a[2] ^ a[3])
    c.cx(g1, a[0])
    c.cx(a[1], a[0])
    c.cx(a[3], a[2])
    c.x(a[2])
    c.and_compute(a[0], a[2], s[5])
    c.x(a[2])
    c.cx(a[3], a[2])
    c.cx(a[1], a[0])
    c.cx(g1, a[0])

    # s[4] = ((g1 ^ a[1]) & (a[1] ^ a[3])) ^ s[5] ^ g1 ^ a[2]
    c.cx(a[1], g1)
    c.cx(a[1], a[3])
    c.and_compute(g1, a[3], s[4])
    c.cx(a[1], a[3])
    c.cx(a[1], g1)
    c.cx(s[5], s[4])
    c.cx(g1, s[4])
    c.cx(a[2], s[4])

    # s[6] = ((1 ^ s[4]) & (1 ^ a[1] ^ a[3])) ^ s[4] ^ s[5] ^ a[1] ^ a[2]
    c.x(s[4])
    c.cx(a[1], a[3])
    c.x(a[3])
    c.and_compute(s[4], a[3], s[6])
    c.x(a[3])
    c.cx(a[1], a[3])
    c.x(s[4])
    c.cx(s[4], s[6])
    c.cx(s[5], s[6])
    c.cx(a[1], s[6])
    c.cx(a[2], s[6])

    # Uncompute g1 back to 0
    c.and_uncompute(a[0], a[2], g1)


def _init_x6_hi(c: ReversibleCircuit, a: list[int], s: list[int]) -> None:
    """Compute s[6..10] of (A_6 - 32)^2 in 13 Toffolis, leaving s[0..5] zero."""
    g1 = s[0]
    z5 = s[1]
    t4 = s[2]

    # Phase A (4 Toffolis): compute g1, z5 = bit 5 of X_4^2, s[6] = bit 6 of X_4^2
    c.and_compute(a[0], a[2], g1)

    c.cx(g1, a[0])
    c.cx(a[1], a[0])
    c.cx(a[3], a[2])
    c.x(a[2])
    c.and_compute(a[0], a[2], z5)
    c.x(a[2])
    c.cx(a[3], a[2])
    c.cx(a[1], a[0])
    c.cx(g1, a[0])

    c.cx(a[1], g1)
    c.cx(a[1], a[3])
    c.and_compute(g1, a[3], t4)
    c.cx(a[1], a[3])
    c.cx(a[1], g1)

    c.cx(z5, t4)
    c.cx(g1, t4)
    c.cx(a[2], t4)
    c.x(t4)
    c.cx(a[1], a[3])
    c.x(a[3])
    c.and_compute(t4, a[3], s[6])
    c.x(a[3])
    c.cx(a[1], a[3])
    c.x(t4)
    c.cx(t4, s[6])
    c.cx(z5, s[6])
    c.cx(a[1], s[6])
    c.cx(a[2], s[6])
    c.cx(a[2], t4)
    c.cx(g1, t4)
    c.cx(z5, t4)

    c.cx(a[1], g1)
    c.cx(a[1], a[3])
    c.and_uncompute(g1, a[3], t4)
    c.cx(a[1], a[3])
    c.cx(a[1], g1)

    # Phase B (4 Toffolis): step j = 4 using c0_4 = a[0] & (a[2] ^ a[3] ^ a[4])
    # Updates z5 to bit 5 of X_5^2 and s[6..8] to bits 6..8 of X_5^2; keeps c0_4 alive.
    c0_4 = s[2]
    c1_4 = s[3]
    c.cx(a[2], a[4])
    c.cx(a[3], a[4])
    c.and_compute(a[0], a[4], c0_4)
    c.cx(a[3], a[4])
    c.cx(a[2], a[4])

    neg4 = a[4]
    c.x(neg4)
    c.cx(neg4, z5)

    c.cx(c0_4, a[1])
    c.cx(c0_4, z5)
    c.and_compute(a[1], z5, c1_4)
    c.cx(c0_4, c1_4)

    u = s[6]
    p = a[2]
    q = a[3]
    c.and_compute(u, neg4, s[8])
    c.cx(neg4, u)
    c.cx(u, p)
    c.cx(u, c1_4)
    c.and_compute(p, c1_4, s[7])
    c.cx(u, c1_4)
    c.cx(u, p)
    c.cx(neg4, u)
    c.cx(q, s[7])
    c.x(s[7])
    c.cx(neg4, s[7])
    c.cx(p, s[7])
    c.cx(c1_4, s[7])
    c.cx(p, u)
    c.cx(c1_4, u)
    c.x(u)

    c.cx(c0_4, c1_4)
    c.and_uncompute(a[1], z5, c1_4)
    c.cx(c0_4, a[1])
    c.cx(a[1], z5)
    c.cx(neg4, z5)
    c.x(neg4)

    # Phase C (5 Toffolis): step j = 5 with b = [z5, s[6], s[7]] and z = [s[3], s[4], s[5]],
    # skipping the final update to z5 so z5 remains bit 5 of X_5^2.
    neg5 = a[5]
    c.x(neg5)
    b5 = [z5, s[6], s[7]]
    for qb in b5:
        c.cx(neg5, qb)

    c.and_compute(a[0], b5[0], s[3])
    c_prev = s[3]
    for i in range(1, 3):
        zi = s[3 + i]
        c.cx(c_prev, a[i])
        c.cx(c_prev, b5[i])
        c.and_compute(a[i], b5[i], zi)
        c.cx(c_prev, zi)
        c_prev = zi

    u = s[8]
    p = a[3]
    q = a[4]
    c.and_compute(u, neg5, s[10])
    c.cx(neg5, u)
    c.cx(u, p)
    c.cx(u, c_prev)
    c.and_compute(p, c_prev, s[9])
    c.cx(u, c_prev)
    c.cx(u, p)
    c.cx(neg5, u)
    c.cx(q, s[9])
    c.x(s[9])
    c.cx(neg5, s[9])
    c.cx(p, s[9])
    c.cx(c_prev, s[9])
    c.cx(p, u)
    c.cx(c_prev, u)
    c.x(u)

    for i in range(2, 0, -1):
        zi = s[3 + i]
        prev_c = s[3 + i - 1]
        c.cx(prev_c, zi)
        c.and_uncompute(a[i], b5[i], zi)
        c.cx(prev_c, a[i])
        c.cx(a[i], b5[i])

    c.and_uncompute(a[0], b5[0], s[3])

    for qb in b5:
        c.cx(neg5, qb)
    c.x(neg5)

    # Phase D (0 Toffolis): uncompute c0_4, z5, and g1 back to 0
    c.cx(a[1], z5)
    c.cx(c0_4, z5)

    c.cx(a[2], a[4])
    c.cx(a[3], a[4])
    c.and_uncompute(a[0], a[4], c0_4)
    c.cx(a[3], a[4])
    c.cx(a[2], a[4])

    c.cx(g1, a[0])
    c.cx(a[1], a[0])
    c.cx(a[3], a[2])
    c.x(a[2])
    c.and_uncompute(a[0], a[2], z5)
    c.x(a[2])
    c.cx(a[3], a[2])
    c.cx(a[1], a[0])
    c.cx(g1, a[0])

    c.and_uncompute(a[0], a[2], g1)


def _write_low_4(c: ReversibleCircuit, a: list[int], s: list[int]) -> None:
    """Compute final s[0..3] (all starting at 0) in 2 Toffolis."""
    c.x(a[0])
    c.and_compute(a[0], a[1], s[2])
    c.x(a[0])
    c.cx(a[2], a[1])
    c.and_compute(a[0], a[1], s[3])
    c.cx(a[2], a[1])
    c.cx(a[0], s[0])


def _write_low_6(c: ReversibleCircuit, a: list[int], s: list[int]) -> None:
    """Compute final s[0..5] (all starting at 0) in 5 Toffolis."""
    c.x(a[0])
    c.and_compute(a[0], a[1], s[2])
    c.x(a[0])
    c.cx(a[2], a[1])
    c.and_compute(a[0], a[1], s[3])
    c.cx(a[2], a[1])

    # s[3] temporarily holds q = s[2] ^ s[3] = a[1] ^ (a[0] & a[2])
    c.cx(s[2], s[3])
    c.cx(a[0], s[3])
    c.cx(a[3], a[2])
    c.x(a[2])
    c.and_compute(s[3], a[2], s[5])
    c.x(a[2])
    c.cx(a[3], a[2])
    c.cx(a[0], s[3])

    c.cx(a[1], a[3])
    c.and_compute(s[3], a[3], s[4])
    c.cx(a[1], a[3])
    c.cx(s[5], s[4])
    c.cx(s[3], s[4])
    c.cx(a[0], s[4])
    c.cx(a[1], s[4])
    c.cx(a[2], s[4])
    c.cx(s[2], s[3])

    c.cx(a[2], a[4])
    c.cx(a[3], a[4])
    c.ccx(a[0], a[4], s[5])
    c.cx(a[3], a[4])
    c.cx(a[2], a[4])
    c.cx(a[1], s[5])
    c.cx(a[0], s[5])

    c.cx(a[0], s[0])


def _add_final(
    c: ReversibleCircuit, a: list[int], target: list[int], z: list[int]
) -> None:
    """Compute target = (target + a - 2^{n-2}) mod 2^n where target[n-1] == 0 initially."""
    n = len(a)
    L = n - 2
    K = min(len(z), L)
    S = L - K

    c.and_compute(a[0], target[0], z[0])
    c_prev = z[0]

    for i in range(1, S + 1):
        c.cx(a[i], target[i])
        c.cx(a[i], c_prev)
        c.ccx(c_prev, target[i], a[i])
        c_prev = a[i]

    for i in range(S + 1, L):
        zi = z[i - S]
        c.cx(c_prev, a[i])
        c.cx(c_prev, target[i])
        c.and_compute(a[i], target[i], zi)
        c.cx(c_prev, zi)
        c_prev = zi

    c.cx(c_prev, a[L])
    c.cx(c_prev, target[L])
    c.and_compute(a[L], target[L], target[n - 1])
    c.cx(c_prev, target[n - 1])
    c.cx(c_prev, a[L])
    c.cx(a[L], target[L])
    c.cx(a[n - 1], target[n - 1])

    for i in range(L - 1, S, -1):
        zi = z[i - S]
        prev_c = z[i - S - 1] if i > S + 1 else (a[S] if S > 0 else z[0])
        c.cx(prev_c, zi)
        c.and_uncompute(a[i], target[i], zi)
        c.cx(prev_c, a[i])
        c.cx(a[i], target[i])

    for i in range(S, 0, -1):
        prev_c = a[i - 1] if i > 1 else z[0]
        c.ccx(prev_c, target[i], a[i])
        c.cx(a[i], prev_c)
        c.cx(prev_c, target[i])

    c.and_uncompute(a[0], target[0], z[0])
    c.cx(a[0], target[0])

    c.x(target[n - 2])
    c.cx(target[n - 2], target[n - 1])


def build(n: int) -> ReversibleCircuit:
    if n == 1:
        c = ReversibleCircuit(3)
        c.cx(0, 1)
        return c

    if n == 2:
        c = ReversibleCircuit(6)
        a = [0, 1]
        s = [2, 3, 4, 5]
        c.and_compute(a[0], a[1], s[3])
        c.cx(a[1], s[2])
        c.cx(s[3], s[2])
        c.cx(a[0], s[0])
        return c

    if n == 3:
        c = ReversibleCircuit(9)
        a = [0, 1, 2]
        s = list(range(3, 9))
        c.and_compute(a[2], a[1], s[5])
        c.cx(a[2], s[4])
        c.cx(s[5], s[4])
        c.ccx(s[5], a[0], s[4])
        c.cx(a[1], a[2])
        c.and_compute(a[0], a[2], s[3])
        c.cx(a[1], a[2])
        c.x(a[0])
        c.and_compute(a[0], a[1], s[2])
        c.x(a[0])
        c.cx(a[0], s[0])
        return c

    if n == 4:
        c = ReversibleCircuit(12)
        a = list(range(4))
        s = list(range(4, 12))
        c.x(a[0])
        c.and_compute(a[0], a[1], s[2])
        c.x(a[0])
        c.cx(a[2], a[1])
        c.and_compute(a[0], a[1], s[3])
        c.cx(a[2], a[1])
        t = s[1]
        c.and_compute(a[1], a[2], t)
        c.cx(a[3], t)
        c.and_compute(a[0], t, s[4])
        c.cx(a[3], t)
        c.cx(a[2], s[4])
        c.cx(t, s[4])
        c.cx(s[2], s[3])
        c.and_compute(a[3], s[3], s[5])
        c.cx(s[2], s[3])
        c.cx(t, s[5])
        c.cx(t, a[2])
        c.and_compute(a[3], a[2], s[6])
        c.cx(t, a[2])
        c.cx(a[3], s[6])
        c.and_compute(a[2], a[3], s[7])
        c.and_uncompute(a[1], a[2], t)
        c.cx(a[0], s[0])
        return c

    if n <= 9:
        c = ReversibleCircuit(3 * n)
        a = list(range(n))
        s = list(range(n, 3 * n))

        _init_x4_hi(c, a, s)

        for j in range(4, n):
            _step_x(c, a, s, j, s[:4] + s[2 * j + 1 :])

        _add_final(c, a, s[n:], s[:4])
        _write_low_4(c, a, s)
        return c

    # n >= 10: zero-ancilla shifted-binary squaring with 6 delayed low bits
    c = ReversibleCircuit(3 * n)
    a = list(range(n))
    s = list(range(n, 3 * n))

    _init_x6_hi(c, a, s)

    for j in range(6, n):
        _step_x(c, a, s, j, s[:6] + s[2 * j + 1 :])

    _add_final(c, a, s[n:], s[:6])
    _write_low_6(c, a, s)
    return c
