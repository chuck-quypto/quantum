"""Zero-ancilla LSB-first squaring with fused A_5^2 base, shared-term low-bit
reconstruction, and hybrid Gidney/Cuccaro controlled addition.

Uses 3n qubits (0 extra ancillas):
1. Computes a^2 incrementally via A_{j+1}^2 = A_j^2 + a_j * 2^{j+1} * (A_j + 2^{j-1}).
2. For 5 <= n <= 8, computes s[5..9] of A_5^2 directly in 11 Toffolis by merging
   a[0] & s[7] and a[0] & a[4] into s[5] and uncomputing c0 = a[0] & maj(a[1],a[2],a[3])
   from the final s[5] ^ a[4], keeping s[0..4] clean zero throughout the loop.
3. For n >= 9, keeps s[0..5] clean zero through the loop and reconstructs s[0..5]
   at the end in 6 Toffolis by sharing t = a[1] & a[2] (in s[1]) and s[2] ^ s[3].
4. Reuses still-zero upper output bits s[2j+1..2n-1] as carry ancillas and falls
   back to in-place Cuccaro MAJ/UMA only for the exact shortfall bits.
"""

from qwb.referees.reversible import ReversibleCircuit


def _step_j(c: ReversibleCircuit, a: list[int], s: list[int], j: int, z: list[int]) -> None:
    """Update s[j+1..2j+1] from A_j^2 to A_{j+1}^2 using clean zero ancillas z.

    Preconditions:
      - s[2j] == 0 and s[2j+1] == 0
      - z contains clean zero qubits disjoint from a[0..j] and s[j+1..2j]
        (s[2j+1] may be in z; it is uncomputed back to 0 before being written).
    """
    b = s[j + 1 : 2 * j]
    L = j - 1
    K = min(len(z), L)
    S = L - K  # number of Cuccaro in-place bits: i = 1..S

    # Forward pass: bit 0 (Gidney)
    c.and_compute(a[0], b[0], z[0])
    c_prev = z[0]

    # Forward pass: bits 1..S (Cuccaro MAJ, in-place carries in a[1..S])
    for i in range(1, S + 1):
        c.cx(a[i], b[i])
        c.cx(a[i], c_prev)
        c.ccx(c_prev, b[i], a[i])
        c_prev = a[i]

    # Forward pass: bits S+1..L-1 (Gidney temporary-AND carries in z[1..K-1])
    for i in range(S + 1, L):
        zi = z[i - S]
        c.cx(c_prev, a[i])
        c.cx(c_prev, b[i])
        c.and_compute(a[i], b[i], zi)
        c.cx(c_prev, zi)
        c_prev = zi

    # Turnaround: s[2j] = a[j] & ~(a[j-1] ^ c_{j-2})
    c.cx(a[j - 1], c_prev)
    c.x(c_prev)
    c.and_compute(a[j], c_prev, s[2 * j])
    c.x(c_prev)
    c.cx(a[j - 1], c_prev)

    # Backward pass: bits L-1 down to S+1 (Gidney uncompute + controlled XOR)
    for i in range(L - 1, S, -1):
        zi = z[i - S]
        prev_c = z[i - S - 1] if i > S + 1 else (a[S] if S > 0 else z[0])
        c.cx(prev_c, zi)
        c.and_uncompute(a[i], b[i], zi)
        c.cx(prev_c, b[i])
        c.ccx(a[j], a[i], b[i])
        c.cx(prev_c, a[i])

    # Backward pass: bits S down to 1 (Cuccaro uncompute + controlled XOR)
    for i in range(S, 0, -1):
        prev_c = a[i - 1] if i > 1 else z[0]
        c.ccx(prev_c, b[i], a[i])
        c.cx(a[i], b[i])
        c.ccx(a[j], prev_c, b[i])
        c.cx(a[i], prev_c)

    # Backward pass: bit 0
    c.and_uncompute(a[0], b[0], z[0])
    c.ccx(a[j], a[0], b[0])

    # Now all of z (including s[2j+1]) is back at 0.
    # Compute s[2j+1] = a[j] ^ (s[2j] & ~a[j-1]).
    c.cx(a[j], s[2 * j + 1])
    c.x(a[j - 1])
    c.ccx(s[2 * j], a[j - 1], s[2 * j + 1])
    c.x(a[j - 1])


def _write_low_5(c: ReversibleCircuit, a: list[int], s: list[int]) -> None:
    """Compute final s[0..4] (all starting at 0) in 4 Toffolis."""
    # s[2] = a[1] & ~a[0]
    c.x(a[0])
    c.and_compute(a[0], a[1], s[2])
    c.x(a[0])
    # s[3] = a[0] & (a[1] ^ a[2])
    c.cx(a[2], a[1])
    c.and_compute(a[0], a[1], s[3])
    c.cx(a[2], a[1])
    # s[4] = (a[2] & ~s[2]) ^ (a[0] & a[3])
    c.x(s[2])
    c.and_compute(a[2], s[2], s[4])
    c.x(s[2])
    c.ccx(a[0], a[3], s[4])
    # s[0] = a[0], s[1] = 0
    c.cx(a[0], s[0])


def _write_low_6(c: ReversibleCircuit, a: list[int], s: list[int]) -> None:
    """Compute final s[0..5] (all starting at 0) in 6 Toffolis."""
    # s[2] = a[1] & ~a[0]
    c.x(a[0])
    c.and_compute(a[0], a[1], s[2])
    c.x(a[0])
    # s[3] = a[0] & (a[1] ^ a[2])
    c.cx(a[2], a[1])
    c.and_compute(a[0], a[1], s[3])
    c.cx(a[2], a[1])
    # t = a[1] & a[2] in s[1]
    t = s[1]
    c.and_compute(a[1], a[2], t)
    # s[4] = a[2] ^ t ^ (a[0] & (t ^ a[3]))
    c.cx(a[3], t)
    c.and_compute(a[0], t, s[4])
    c.cx(a[3], t)
    c.cx(a[2], s[4])
    c.cx(t, s[4])
    # s[5] = t ^ (a[3] & (s[2] ^ s[3])) ^ (a[0] & a[4])
    c.cx(s[2], s[3])
    c.and_compute(a[3], s[3], s[5])
    c.cx(s[2], s[3])
    c.cx(t, s[5])
    c.ccx(a[0], a[4], s[5])
    # Uncompute t = a[1] & a[2] back to 0 in s[1]
    c.and_uncompute(a[1], a[2], t)
    # s[0] = a[0], s[1] = 0
    c.cx(a[0], s[0])


def build(n: int) -> ReversibleCircuit:
    c = ReversibleCircuit(3 * n)
    a = list(range(n))
    s = list(range(n, 3 * n))

    if n == 1:
        c.cx(a[0], s[0])
        return c

    if n == 2:
        c.and_compute(a[0], a[1], s[3])
        c.cx(a[1], s[2])
        c.cx(s[3], s[2])
        c.cx(a[0], s[0])
        return c

    if n == 3:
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

    if n <= 8:
        # Compute bits s[5..9] of A_5^2 directly (11 Toffolis), keeping s[0..4] clean zero.
        c0, c1, c2 = s[0], s[1], s[2]

        # s[7] and s[6] of A_4^2
        c.and_compute(a[3], a[2], s[7])
        c.cx(a[3], s[6])
        c.cx(s[7], s[6])
        c.ccx(s[7], a[1], s[6])

        # s[5] = a[1] & (a[2] ^ a[3]); c0 = a[0] & maj(a[1], a[2], a[3])
        c.cx(a[3], a[2])
        c.and_compute(a[1], a[2], s[5])
        c.cx(a[3], a[2])
        c.cx(s[7], s[5])
        c.and_compute(a[0], s[5], c0)
        c.cx(s[7], s[5])

        # Finalize s[5] of A_5^2: s[5] ^= a[0] & (s[7] ^ a[4])
        c.cx(a[4], s[7])
        c.ccx(a[0], s[7], s[5])
        c.cx(a[4], s[7])

        # Forward bit 6
        c.cx(c0, a[1])
        c.cx(c0, s[6])
        c.and_compute(a[1], s[6], c1)
        c.cx(c0, c1)

        # Forward bit 7
        c.cx(c1, a[2])
        c.cx(c1, s[7])
        c.and_compute(a[2], s[7], c2)
        c.cx(c1, c2)

        # Turnaround bits 8 and 9
        c.cx(a[3], c2)
        c.x(c2)
        c.and_compute(a[4], c2, s[8])
        c.x(c2)
        c.cx(a[3], c2)
        c.cx(a[4], s[9])
        c.x(a[3])
        c.ccx(s[8], a[3], s[9])
        c.x(a[3])

        # Backward bit 7
        c.cx(c1, c2)
        c.and_uncompute(a[2], s[7], c2)
        c.cx(c1, s[7])
        c.ccx(a[4], a[2], s[7])
        c.cx(c1, a[2])

        # Backward bit 6
        c.cx(c0, c1)
        c.and_uncompute(a[1], s[6], c1)
        c.cx(c0, s[6])
        c.ccx(a[4], a[1], s[6])
        c.cx(c0, a[1])

        # Uncompute c0 using a[0] & (s[5] ^ a[4]) == a[0] & maj(a[1], a[2], a[3]) == c0
        c.cx(a[4], s[5])
        c.and_uncompute(a[0], s[5], c0)
        c.cx(a[4], s[5])

        for j in range(5, n):
            z = s[:5] + s[2 * j + 1 :]
            _step_j(c, a, s, j, z)

        _write_low_5(c, a, s)
        return c

    # n >= 9: compute bits s[6..9] of A_5^2 (10 Toffolis), keeping s[0..5] clean zero.
    c.and_compute(a[3], a[2], s[7])
    c.cx(a[3], s[6])
    c.cx(s[7], s[6])
    c.ccx(s[7], a[1], s[6])

    m, c0, c1, c2 = s[0], s[1], s[2], s[3]
    # m = maj(a[1], a[2], a[3])
    c.cx(a[1], a[2])
    c.cx(a[1], a[3])
    c.and_compute(a[2], a[3], m)
    c.cx(a[1], m)
    c.cx(a[1], a[3])
    c.cx(a[1], a[2])

    # c0 = a[0] & m = carry out of bit 5 at j = 4
    c.and_compute(a[0], m, c0)

    # Forward bit 6
    c.cx(c0, a[1])
    c.cx(c0, s[6])
    c.and_compute(a[1], s[6], c1)
    c.cx(c0, c1)

    # Forward bit 7
    c.cx(c1, a[2])
    c.cx(c1, s[7])
    c.and_compute(a[2], s[7], c2)
    c.cx(c1, c2)

    # Turnaround bits 8 and 9
    c.cx(a[3], c2)
    c.x(c2)
    c.and_compute(a[4], c2, s[8])
    c.x(c2)
    c.cx(a[3], c2)
    c.cx(a[4], s[9])
    c.x(a[3])
    c.ccx(s[8], a[3], s[9])
    c.x(a[3])

    # Backward bit 7
    c.cx(c1, c2)
    c.and_uncompute(a[2], s[7], c2)
    c.cx(c1, s[7])
    c.ccx(a[4], a[2], s[7])
    c.cx(c1, a[2])

    # Backward bit 6
    c.cx(c0, c1)
    c.and_uncompute(a[1], s[6], c1)
    c.cx(c0, s[6])
    c.ccx(a[4], a[1], s[6])
    c.cx(c0, a[1])

    # Uncompute c0 and m
    c.and_uncompute(a[0], m, c0)
    c.cx(a[1], a[2])
    c.cx(a[1], a[3])
    c.cx(a[1], m)
    c.and_uncompute(a[2], a[3], m)
    c.cx(a[1], a[3])
    c.cx(a[1], a[2])

    for j in range(5, n):
        z = s[:6] + s[2 * j + 1 :]
        _step_j(c, a, s, j, z)

    _write_low_6(c, a, s)
    return c
