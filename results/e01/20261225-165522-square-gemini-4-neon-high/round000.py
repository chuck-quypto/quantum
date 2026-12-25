"""Hybrid radix-4 Booth and LSB-first radix-2 squaring with 6/7-Toffoli
turnaround, t5/t6-free k=2 step, precomputed adjacent products through k=5,
and hybrid Gidney/Cuccaro arithmetic.

- n <= 7 and odd n >= 9: zero-ancilla LSB-first radix-2 squaring.
- n = 8: zero-ancilla (24-qubit) radix-4 Booth squaring with 6 delayed low bits,
  precomputed p[1..3], and 6/7-Toffoli turnaround (48 Toffolis on 24 qubits).
- Even n >= 10: computes b_{n-2}^2 where b_{n-2} = A_{n-2} - 2^{n-3} via
  radix-4 Booth squaring with 1 extra ancilla (3n + 1 qubits; 212 Toffolis on
  49 qubits at n = 16), converts to A_{n-2}^2 with all-Gidney _add_final,
  finishes the top two bits via LSB-first radix-2 steps j = n - 2 and j = n - 1,
  and reconstructs delayed low bits s[0..6] in 10 Toffolis.
"""

from qwb.referees.reversible import ReversibleCircuit


def _step_j(c: ReversibleCircuit, a: list[int], s: list[int], j: int, z: list[int]) -> None:
    """Update s[j+1..2j+1] from A_j^2 to A_{j+1}^2 using clean zero ancillas z."""
    b = s[j + 1 : 2 * j]
    L = j - 1
    K = min(len(z), L)
    S = L - K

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

    c.cx(a[j - 1], c_prev)
    c.x(c_prev)
    c.and_compute(a[j], c_prev, s[2 * j])
    c.x(c_prev)
    c.cx(a[j - 1], c_prev)

    for i in range(L - 1, S, -1):
        zi = z[i - S]
        prev_c = z[i - S - 1] if i > S + 1 else (a[S] if S > 0 else z[0])
        c.cx(prev_c, zi)
        c.and_uncompute(a[i], b[i], zi)
        c.cx(prev_c, b[i])
        c.ccx(a[j], a[i], b[i])
        c.cx(prev_c, a[i])

    for i in range(S, 0, -1):
        prev_c = a[i - 1] if i > 1 else z[0]
        c.ccx(prev_c, b[i], a[i])
        c.cx(a[i], b[i])
        c.ccx(a[j], prev_c, b[i])
        c.cx(a[i], prev_c)

    c.and_uncompute(a[0], b[0], z[0])
    c.ccx(a[j], a[0], b[0])

    c.cx(a[j], s[2 * j + 1])
    c.x(a[j - 1])
    c.ccx(s[2 * j], a[j - 1], s[2 * j + 1])
    c.x(a[j - 1])


def _write_low_5(c: ReversibleCircuit, a: list[int], s: list[int]) -> None:
    """Compute final s[0..4] (all starting at 0) in 4 Toffolis."""
    c.x(a[0])
    c.and_compute(a[0], a[1], s[2])
    c.x(a[0])
    c.cx(a[2], a[1])
    c.and_compute(a[0], a[1], s[3])
    c.cx(a[2], a[1])
    c.x(s[2])
    c.and_compute(a[2], s[2], s[4])
    c.x(s[2])
    c.ccx(a[0], a[3], s[4])
    c.cx(a[0], s[0])


def _write_low_6(c: ReversibleCircuit, a: list[int], s: list[int]) -> None:
    """Compute final s[0..5] (all starting at 0) in 6 Toffolis."""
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
    c.ccx(a[0], a[4], s[5])
    c.and_uncompute(a[1], a[2], t)
    c.cx(a[0], s[0])


def _write_low_7(c: ReversibleCircuit, a: list[int], s: list[int]) -> None:
    """Compute final s[0..6] (all starting at 0) in 10 Toffolis."""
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
    c0 = s[0]
    c.and_compute(a[0], s[5], c0)
    c.ccx(a[0], a[4], s[5])
    c.cx(c0, a[1])
    c.and_compute(a[4], a[1], s[6])
    c.cx(c0, a[1])
    c.cx(a[4], s[5])
    c.and_uncompute(a[0], s[5], c0)
    c.cx(a[4], s[5])
    c.cx(t, a[2])
    c.ccx(a[3], a[2], s[6])
    c.cx(t, a[2])
    c.cx(a[3], s[6])
    c.ccx(a[0], a[5], s[6])
    c.and_uncompute(a[1], a[2], t)
    c.cx(a[0], s[0])


def _booth_step_k2_low7(
    c: ReversibleCircuit,
    a: list[int],
    s: list[int],
    p: dict[int, int],
    z: list[int],
) -> None:
    """Compute s[7..10] of B_3^2 directly in 10 Toffolis using p[1..5] (no t5/t6).

    Preconditions:
      - p[1..5] hold a[i-1] & a[i]
      - s[7..10] are all 0
      - len(z) >= 6 clean zeros disjoint from a, p[1..5], s[7..9]; z[0] != s[10].
    """
    am, a0, ap = a[3], a[4], a[5]
    c2_q, x0_q, c0_q, x1_q, c1_out, h_q = z[0], z[1], z[2], z[3], z[4], z[5]

    # c2_q = (a[3] ^ a[5]) & (a[4] ^ a[5])
    c.cx(ap, am)
    c.cx(ap, a0)
    c.and_compute(am, a0, c2_q)
    c.cx(ap, a0)
    c.cx(ap, am)

    # c1_q = a0 <- a[3] ^ a[4]
    c.cx(am, a0)
    c1_q = a0

    # x0_q = c1 & a[0]
    c.and_compute(c1_q, a[0], x0_q)

    # c0_q = x0_q & (p[2] ^ p[3] ^ p[5])
    c.cx(p[3], p[2])
    c.cx(p[5], p[2])
    c.and_compute(x0_q, p[2], c0_q)
    c.cx(p[5], p[2])
    c.cx(p[3], p[2])

    # x1_q = ((c1 ^ a[0]) & (c2 ^ a[1])) ^ p[1]
    c.cx(a[0], c1_q)
    c.cx(a[1], c2_q)
    c.and_compute(c1_q, c2_q, x1_q)
    c.cx(a[1], c2_q)
    c.cx(a[0], c1_q)
    c.cx(p[1], x1_q)

    # c1_out = maj(c0_q, x1_q, ap) = ap ^ ((c0_q ^ ap) & (x1_q ^ ap))
    c.cx(ap, c0_q)
    c.cx(ap, x1_q)
    c.and_compute(c0_q, x1_q, c1_out)
    c.cx(ap, c1_out)

    # Turnaround for k = 2: write s[7], s[8], s[9] using p[2] and c_last = c1_out
    u0, u1, u2 = s[7], s[8], s[9]
    c.cx(a[1], c1_q)
    c.cx(a[2], c2_q)
    c.and_compute(c1_q, c2_q, u0)
    c.cx(a[2], c2_q)
    c.cx(a[1], c1_q)
    c.cx(p[2], u0)

    c.cx(ap, a[2])
    c.and_compute(c2_q, a[2], u1)
    c.cx(ap, a[2])
    c.cx(c1_q, u1)
    c.cx(am, u1)
    c.cx(ap, u1)
    c.cx(c2_q, u1)

    c.cx(ap, u0)
    c.x(c1_out)
    c.cx(c1_q, c1_out)
    c.cx(c2_q, c1_out)
    c.cx(ap, c1_out)
    c.and_compute(u0, c1_out, h_q)
    c.and_compute(u1, h_q, u2)
    c.cx(c2_q, u2)
    c.cx(h_q, u1)
    c.and_uncompute(u0, c1_out, h_q)
    c.cx(ap, c1_out)
    c.cx(c2_q, c1_out)
    c.cx(c1_q, c1_out)
    c.x(c1_out)
    c.cx(ap, u0)
    c.cx(c1_out, u0)

    # Uncompute c1_out, x1_q, c0_q, x0_q
    c.cx(ap, c1_out)
    c.and_uncompute(c0_q, x1_q, c1_out)
    c.cx(ap, x1_q)
    c.cx(ap, c0_q)

    c.cx(p[1], x1_q)
    c.cx(a[0], c1_q)
    c.cx(a[1], c2_q)
    c.and_uncompute(c1_q, c2_q, x1_q)
    c.cx(a[1], c2_q)
    c.cx(a[0], c1_q)

    c.cx(p[3], p[2])
    c.cx(p[5], p[2])
    c.and_uncompute(x0_q, p[2], c0_q)
    c.cx(p[5], p[2])
    c.cx(p[3], p[2])

    c.and_uncompute(c1_q, a[0], x0_q)

    # Restore a0 from c1_q
    c.cx(am, a0)

    # Write s[10] = c2 & ~s[9] (all of z[1:] is back at 0)
    c.x(u2)
    c.and_compute(c2_q, u2, s[10])
    c.x(u2)

    # Uncompute c2_q
    c.cx(ap, am)
    c.cx(ap, a0)
    c.and_uncompute(am, a0, c2_q)
    c.cx(ap, a0)
    c.cx(ap, am)


def _booth_step_p(
    c: ReversibleCircuit,
    a: list[int],
    s: list[int],
    p: dict[int, int],
    k: int,
    z: list[int],
    S_lo_override: list[int] | None = None,
    skip_bit0: bool = False,
) -> None:
    """Radix-4 Booth step k using precomputed p[1..2k-3] (and optional p[2k-2]).

    Updates S_lo = s[2k+1..4k-2] (or S_lo_override) and writes s[4k-1..4k+2].
    Preconditions:
      - s[4k-1..4k+2] are all 0
      - len(z) >= 4 clean zeros disjoint from a, p[1..2k-2], S_lo, s[4k-1..4k+1]
      - z[0] != s[4k+2] (s[4k+2] may appear in z[1:]).
    """
    S = S_lo_override if S_lo_override is not None else s[2 * k + 1 : 4 * k - 1]
    am = a[2 * k - 1]
    a0 = a[2 * k]
    ap = a[2 * k + 1]
    c2_q, x0_q, c0_q, h_q = z[0], z[1], z[2], z[3]
    mid_pool = z[4:]
    L = 2 * k - 2
    M_mid = L - 1  # middle bits i = 1 .. 2k - 3

    # Compute c2_q = (am ^ ap) & (a0 ^ ap)
    c.cx(ap, am)
    c.cx(ap, a0)
    c.and_compute(am, a0, c2_q)
    c.cx(ap, a0)
    c.cx(ap, am)

    # 2's-complement negate S controlled on ap
    for q in S:
        c.cx(ap, q)

    # Set c1_q = a0 <- am ^ a0
    c.cx(am, a0)
    c1_q = a0

    R_mid = len(mid_pool)
    n1 = min(M_mid, R_mid)
    n2 = min(M_mid, R_mid - n1)
    n0 = M_mid - n1
    mode1_end = M_mid - n2

    cv: dict[int, int] = {}
    xv: dict[int, int] = {}
    idx = 0
    for i in range(n0 + 1, mode1_end + 1):
        cv[i] = mid_pool[idx]
        idx += 1
    for i in range(mode1_end + 1, M_mid + 1):
        xv[i] = mid_pool[idx]
        cv[i] = mid_pool[idx + 1]
        idx += 2

    carry_out: dict[int, int] = {}

    # Forward bit 0
    c.and_compute(c1_q, a[0], x0_q)
    c.and_compute(x0_q, S[0], c0_q)
    carry_out[0] = c0_q

    # Forward middle bits: Mode 0 (in-place in p[i] + Cuccaro carry)
    for i in range(1, n0 + 1):
        prev_c = carry_out[i - 1]
        c.cx(a[i - 1], c1_q)
        c.cx(a[i], c2_q)
        c.ccx(c1_q, c2_q, p[i])
        c.cx(a[i], c2_q)
        c.cx(a[i - 1], c1_q)
        c.cx(p[i], S[i])
        c.cx(p[i], prev_c)
        c.ccx(prev_c, S[i], p[i])
        carry_out[i] = p[i]

    # Forward middle bits: Mode 1 (in-place in p[i] + Gidney carry)
    for i in range(n0 + 1, mode1_end + 1):
        prev_c = carry_out[i - 1]
        ci = cv[i]
        c.cx(a[i - 1], c1_q)
        c.cx(a[i], c2_q)
        c.ccx(c1_q, c2_q, p[i])
        c.cx(a[i], c2_q)
        c.cx(a[i - 1], c1_q)
        c.cx(prev_c, p[i])
        c.cx(prev_c, S[i])
        c.and_compute(p[i], S[i], ci)
        c.cx(prev_c, ci)
        carry_out[i] = ci

    # Forward middle bits: Mode 2 (Gidney x_i + Gidney carry)
    for i in range(mode1_end + 1, M_mid + 1):
        prev_c = carry_out[i - 1]
        xi = xv[i]
        ci = cv[i]
        c.cx(a[i - 1], c1_q)
        c.cx(a[i], c2_q)
        c.and_compute(c1_q, c2_q, xi)
        c.cx(a[i], c2_q)
        c.cx(a[i - 1], c1_q)
        c.cx(p[i], xi)
        c.cx(prev_c, xi)
        c.cx(prev_c, S[i])
        c.and_compute(xi, S[i], ci)
        c.cx(prev_c, ci)
        carry_out[i] = ci

    # Turnaround: write s[4k-1], s[4k], s[4k+1]
    c_last = carry_out[M_mid]
    u0, u1, u2 = s[4 * k - 1], s[4 * k], s[4 * k + 1]
    if (2 * k - 2) in p:
        c.cx(a[2 * k - 3], c1_q)
        c.cx(a[2 * k - 2], c2_q)
        c.and_compute(c1_q, c2_q, u0)
        c.cx(a[2 * k - 2], c2_q)
        c.cx(a[2 * k - 3], c1_q)
        c.cx(p[2 * k - 2], u0)
    else:
        c.and_compute(c1_q, a[2 * k - 2], u0)
        c.ccx(c2_q, a[2 * k - 3], u0)

    c.cx(ap, a[2 * k - 2])
    c.and_compute(c2_q, a[2 * k - 2], u1)
    c.cx(ap, a[2 * k - 2])
    c.cx(c1_q, u1)
    c.cx(am, u1)
    c.cx(ap, u1)
    c.cx(c2_q, u1)

    c.cx(ap, u0)
    c.x(c_last)
    c.cx(c1_q, c_last)
    c.cx(c2_q, c_last)
    c.cx(ap, c_last)
    c.and_compute(u0, c_last, h_q)
    c.and_compute(u1, h_q, u2)
    c.cx(c2_q, u2)
    c.cx(h_q, u1)
    c.and_uncompute(u0, c_last, h_q)
    c.cx(ap, c_last)
    c.cx(c2_q, c_last)
    c.cx(c1_q, c_last)
    c.x(c_last)
    c.cx(ap, u0)
    c.cx(c_last, u0)

    # Backward middle bits: Mode 2
    for i in range(M_mid, mode1_end, -1):
        prev_c = carry_out[i - 1]
        xi = xv[i]
        ci = cv[i]
        c.cx(prev_c, ci)
        c.and_uncompute(xi, S[i], ci)
        c.cx(prev_c, xi)
        c.cx(xi, S[i])
        c.cx(p[i], xi)
        c.cx(a[i - 1], c1_q)
        c.cx(a[i], c2_q)
        c.and_uncompute(c1_q, c2_q, xi)
        c.cx(a[i], c2_q)
        c.cx(a[i - 1], c1_q)

    # Backward middle bits: Mode 1
    for i in range(mode1_end, n0, -1):
        prev_c = carry_out[i - 1]
        ci = cv[i]
        c.cx(prev_c, ci)
        c.and_uncompute(p[i], S[i], ci)
        c.cx(prev_c, p[i])
        c.cx(p[i], S[i])
        c.cx(a[i - 1], c1_q)
        c.cx(a[i], c2_q)
        c.ccx(c1_q, c2_q, p[i])
        c.cx(a[i], c2_q)
        c.cx(a[i - 1], c1_q)

    # Backward middle bits: Mode 0
    for i in range(n0, 0, -1):
        prev_c = carry_out[i - 1]
        c.ccx(prev_c, S[i], p[i])
        c.cx(p[i], prev_c)
        c.cx(prev_c, S[i])
        c.cx(a[i - 1], c1_q)
        c.cx(a[i], c2_q)
        c.ccx(c1_q, c2_q, p[i])
        c.cx(a[i], c2_q)
        c.cx(a[i - 1], c1_q)

    # Backward bit 0
    c.and_uncompute(x0_q, S[0], c0_q)
    if not skip_bit0:
        c.cx(x0_q, S[0])
    c.and_uncompute(c1_q, a[0], x0_q)

    # Restore a0 from c1_q
    c.cx(am, a0)

    # Undo 2's-complement negation of S
    for q in S:
        c.cx(ap, q)

    # All of z[1:] (including s[4k+2]) is now back at 0; write s[4k+2] = c2 & ~s[4k+1]
    c.x(u2)
    c.and_compute(c2_q, u2, s[4 * k + 2])
    c.x(u2)

    # Uncompute c2_q
    c.cx(ap, am)
    c.cx(ap, a0)
    c.and_uncompute(am, a0, c2_q)
    c.cx(ap, a0)
    c.cx(ap, am)


def _booth_step_nop(
    c: ReversibleCircuit, a: list[int], s: list[int], k: int, z: list[int]
) -> None:
    """Radix-4 Booth step k >= 5 without precomputed p_i.

    Updates s[2k+1..4k+2] from B_k^2 to B_{k+1}^2.
    Preconditions:
      - s[4k-1..4k+2] are all 0
      - z has len >= 10 clean zeros disjoint from a and s[2k+1..4k+1]
      - s[4k+2] may be in z[3:] (uncomputed back to 0 before being written).
    """
    am = a[2 * k - 1]
    a0 = a[2 * k]
    ap = a[2 * k + 1]
    b = s[2 * k + 1 : 4 * k - 1]
    L = 2 * k - 2

    c2_q, c0_q, cc1_q = z[0], z[1], z[2]
    pool = z[3:]
    P = len(pool)

    # Compute c2_q = (am ^ ap) & (a0 ^ ap) and set a0 <- c1 = am ^ a0
    c.cx(ap, am)
    c.cx(ap, a0)
    c.and_compute(am, a0, c2_q)
    c.cx(ap, a0)
    c.cx(ap, am)
    c.cx(am, a0)

    if P >= L:
        # Regime 1: no cswap needed; bit 0 uses x0 = c1 & a[0] (2 Toffolis)
        x0_q = pool[0]
        t_q = {i: pool[i] for i in range(1, L)}
        extra_g = pool[L:]
        G = min(L - 1, len(extra_g))
        S_cuc = (L - 1) - G
        g_q = {S_cuc + 1 + idx: extra_g[idx] for idx in range(G)}

        # Forward bit 0
        c.and_compute(a0, a[0], x0_q)
        c.cx(ap, b[0])
        c.and_compute(x0_q, b[0], c0_q)
        c.cx(ap, c0_q)
        c.cx(ap, b[0])

        # Prepare t_q[1..L-1] = w_i and flip a[1..2k-2] by neg = ap
        for i in range(1, L):
            c.cx(a[i - 1], a[i])
            c.and_compute(c2_q, a[i], t_q[i])
            c.cx(a[i - 1], a[i])
        for i in range(1, 2 * k - 1):
            c.cx(ap, a[i])
        for i in range(1, L):
            c.cx(a[i], t_q[i])

        carry_out: dict[int, int] = {0: c0_q}

        # Forward Cuccaro bits 1..S_cuc
        for i in range(1, S_cuc + 1):
            prev_c = carry_out[i - 1]
            ti = t_q[i]
            c.cx(ti, b[i])
            c.cx(ti, prev_c)
            c.ccx(prev_c, b[i], ti)
            carry_out[i] = ti

        # Forward Gidney bits S_cuc+1..L-1
        for i in range(S_cuc + 1, L):
            prev_c = carry_out[i - 1]
            ti = t_q[i]
            gi = g_q[i]
            c.cx(prev_c, ti)
            c.cx(prev_c, b[i])
            c.and_compute(ti, b[i], gi)
            c.cx(prev_c, gi)
            carry_out[i] = gi

        # Turnaround (s[4k-1], s[4k], s[4k+1]); switches a0 from c1 to nz
        c_last = carry_out[L - 1]
        c.and_compute(a0, a[2 * k - 2], s[4 * k - 1])
        c.ccx(c2_q, a[2 * k - 3], s[4 * k - 1])
        c.and_compute(c2_q, a[2 * k - 2], s[4 * k])
        c.cx(a0, s[4 * k])
        c.cx(am, s[4 * k])
        c.cx(ap, s[4 * k])
        c.cx(c2_q, s[4 * k])
        c.and_compute(s[4 * k - 1], c_last, cc1_q)
        c.cx(c2_q, s[4 * k + 1])
        c.ccx(s[4 * k], cc1_q, s[4 * k + 1])
        c.cx(cc1_q, s[4 * k])
        c.and_uncompute(s[4 * k - 1], c_last, cc1_q)
        c.cx(c2_q, a0)  # a0 now holds nz = c1 ^ c2
        c.ccx(a0, c_last, s[4 * k - 1])

        # Backward Gidney bits L-1 down to S_cuc+1
        for i in range(L - 1, S_cuc, -1):
            prev_c = carry_out[i - 1]
            ti = t_q[i]
            gi = g_q[i]
            c.cx(prev_c, gi)
            c.and_uncompute(ti, b[i], gi)
            c.cx(prev_c, b[i])
            c.ccx(a0, ti, b[i])
            c.cx(prev_c, ti)

        # Backward Cuccaro bits S_cuc down to 1
        for i in range(S_cuc, 0, -1):
            prev_c = carry_out[i - 1]
            ti = t_q[i]
            c.ccx(prev_c, b[i], ti)
            c.cx(ti, b[i])
            c.ccx(a0, prev_c, b[i])
            c.cx(ti, prev_c)

        # Uncompute t_q[1..L-1] and un-flip a[1..2k-2]
        for i in range(1, L):
            c.cx(a[i], t_q[i])
        for i in range(1, 2 * k - 1):
            c.cx(ap, a[i])
        for i in range(1, L):
            c.cx(a[i - 1], a[i])
            c.and_uncompute(c2_q, a[i], t_q[i])
            c.cx(a[i - 1], a[i])

        # Switch a0 from nz back to c1 for backward bit 0
        c.cx(c2_q, a0)
        c.cx(ap, b[0])
        c.cx(ap, c0_q)
        c.and_uncompute(x0_q, b[0], c0_q)
        c.cx(ap, b[0])
        c.cx(x0_q, b[0])
        c.and_uncompute(a0, a[0], x0_q)
        c.cx(am, a0)
    else:
        # Regime 2: cswap on a[0..M-1] with 1-Toffoli zero-target z_save, t_q on M..L-1
        z_save = pool[0]
        t_pool = pool[1:]
        T = len(t_pool)
        M = L - T
        t_q = {M + idx: t_pool[idx] for idx in range(T)}

        c.and_compute(c2_q, a[M - 1], z_save)
        c.cx(z_save, a[M - 1])
        for i in range(M - 1, 0, -1):
            c.cx(a[i - 1], a[i])
            c.ccx(c2_q, a[i], a[i - 1])
            c.cx(a[i - 1], a[i])

        c.and_compute(c2_q, a[M], t_q[M])
        c.cx(z_save, t_q[M])
        for i in range(M + 1, L):
            c.cx(a[i - 1], a[i])
            c.and_compute(c2_q, a[i], t_q[i])
            c.cx(a[i - 1], a[i])

        for i in range(1, 2 * k - 1):
            c.cx(ap, a[i])
        for i in range(M, L):
            c.cx(a[i], t_q[i])

        c.cx(ap, b[0])
        c.and_compute(a[0], b[0], c0_q)
        c.cx(ap, c0_q)
        c.cx(ap, b[0])

        carry_out = {0: c0_q}

        for i in range(1, M):
            prev_c = carry_out[i - 1]
            c.cx(a[i], b[i])
            c.cx(a[i], prev_c)
            c.ccx(prev_c, b[i], a[i])
            carry_out[i] = a[i]

        for i in range(M, L):
            prev_c = carry_out[i - 1]
            ti = t_q[i]
            c.cx(ti, b[i])
            c.cx(ti, prev_c)
            c.ccx(prev_c, b[i], ti)
            carry_out[i] = ti

        c_last = carry_out[L - 1]
        c.and_compute(a0, a[2 * k - 2], s[4 * k - 1])
        c.ccx(c2_q, a[2 * k - 3], s[4 * k - 1])
        c.and_compute(c2_q, a[2 * k - 2], s[4 * k])
        c.cx(a0, s[4 * k])
        c.cx(am, s[4 * k])
        c.cx(ap, s[4 * k])
        c.cx(c2_q, s[4 * k])
        c.and_compute(s[4 * k - 1], c_last, cc1_q)
        c.cx(c2_q, s[4 * k + 1])
        c.ccx(s[4 * k], cc1_q, s[4 * k + 1])
        c.cx(cc1_q, s[4 * k])
        c.and_uncompute(s[4 * k - 1], c_last, cc1_q)
        c.cx(c2_q, a0)
        c.ccx(a0, c_last, s[4 * k - 1])

        for i in range(L - 1, M - 1, -1):
            prev_c = carry_out[i - 1]
            ti = t_q[i]
            c.ccx(prev_c, b[i], ti)
            c.cx(ti, b[i])
            c.ccx(a0, prev_c, b[i])
            c.cx(ti, prev_c)

        for i in range(M - 1, 0, -1):
            prev_c = carry_out[i - 1]
            c.ccx(prev_c, b[i], a[i])
            c.cx(a[i], b[i])
            c.ccx(a0, prev_c, b[i])
            c.cx(a[i], prev_c)

        c.cx(ap, b[0])
        c.cx(ap, c0_q)
        c.and_uncompute(a[0], b[0], c0_q)
        c.cx(ap, b[0])
        c.ccx(a0, a[0], b[0])

        for i in range(M, L):
            c.cx(a[i], t_q[i])
        for i in range(1, 2 * k - 1):
            c.cx(ap, a[i])
        for i in range(M + 1, L):
            c.cx(a[i - 1], a[i])
            c.and_uncompute(c2_q, a[i], t_q[i])
            c.cx(a[i - 1], a[i])
        c.cx(z_save, t_q[M])
        c.and_uncompute(c2_q, a[M], t_q[M])

        for i in range(1, M):
            c.cx(a[i - 1], a[i])
            c.ccx(c2_q, a[i], a[i - 1])
            c.cx(a[i - 1], a[i])
        c.cx(z_save, a[M - 1])
        c.and_uncompute(c2_q, a[M - 1], z_save)

        c.cx(c2_q, a0)
        c.cx(am, a0)

    # All of z[1:] (including s[4k+2]) is now back at 0; write s[4k+2] = c2 & ~s[4k+1]
    c.x(s[4 * k + 1])
    c.and_compute(c2_q, s[4 * k + 1], s[4 * k + 2])
    c.x(s[4 * k + 1])

    # Uncompute c2_q
    c.cx(ap, am)
    c.cx(ap, a0)
    c.and_uncompute(am, a0, c2_q)
    c.cx(ap, a0)
    c.cx(ap, am)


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

    # Bit L = n - 2: write carry c_{n-2} directly into clean zero target[n-1]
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

    # Subtract 2^{n-2} mod 2^n on top 2 bits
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

    if n <= 7:
        c = ReversibleCircuit(3 * n)
        a = list(range(n))
        s = list(range(n, 3 * n))
        c0, c1, c2 = s[0], s[1], s[2]

        c.and_compute(a[3], a[2], s[7])
        c.cx(a[3], s[6])
        c.cx(s[7], s[6])
        c.ccx(s[7], a[1], s[6])

        c.cx(a[3], a[2])
        c.and_compute(a[1], a[2], s[5])
        c.cx(a[3], a[2])
        c.cx(s[7], s[5])
        c.and_compute(a[0], s[5], c0)
        c.cx(s[7], s[5])

        c.cx(a[4], s[7])
        c.ccx(a[0], s[7], s[5])
        c.cx(a[4], s[7])

        c.cx(c0, a[1])
        c.cx(c0, s[6])
        c.and_compute(a[1], s[6], c1)
        c.cx(c0, c1)

        c.cx(c1, a[2])
        c.cx(c1, s[7])
        c.and_compute(a[2], s[7], c2)
        c.cx(c1, c2)

        c.cx(a[3], c2)
        c.x(c2)
        c.and_compute(a[4], c2, s[8])
        c.x(c2)
        c.cx(a[3], c2)
        c.cx(a[4], s[9])
        c.x(a[3])
        c.ccx(s[8], a[3], s[9])
        c.x(a[3])

        c.cx(c1, c2)
        c.and_uncompute(a[2], s[7], c2)
        c.cx(c1, s[7])
        c.ccx(a[4], a[2], s[7])
        c.cx(c1, a[2])

        c.cx(c0, c1)
        c.and_uncompute(a[1], s[6], c1)
        c.cx(c0, s[6])
        c.ccx(a[4], a[1], s[6])
        c.cx(c0, a[1])

        c.cx(a[4], s[5])
        c.and_uncompute(a[0], s[5], c0)
        c.cx(a[4], s[5])

        for j in range(5, n):
            z = s[:5] + s[2 * j + 1 :]
            _step_j(c, a, s, j, z)

        _write_low_5(c, a, s)
        return c

    if n == 8:
        # Zero-ancilla (24-qubit) radix-4 Booth squaring with 6 delayed low bits (48 Toffolis)
        c = ReversibleCircuit(24)
        a = list(range(8))
        s = list(range(8, 24))

        c.x(a[7])

        p = {i: s[i - 1] for i in range(1, 4)}
        for i in range(1, 4):
            c.and_compute(a[i - 1], a[i], p[i])

        # Simplified bit 5 of B_2^2 in t5 = s[3], exact bit 6 directly in s[6]
        t5 = s[3]
        c.cx(a[3], a[2])
        c.cx(a[3], a[1])
        c.and_compute(a[2], a[1], t5)
        c.cx(a[3], a[1])
        c.cx(a[3], a[2])

        c.cx(p[3], a[3])
        c.x(a[0])
        c.cx(a[1], a[0])
        c.cx(p[1], a[0])
        c.and_compute(a[3], a[0], s[6])
        c.cx(p[1], a[0])
        c.cx(a[1], a[0])
        c.x(a[0])
        c.cx(p[3], a[3])

        # Booth k = 2: updates s[6] to final bit 6 and writes s[7..10], keeping t5 unchanged
        _booth_step_p(
            c, a, s, p, 2, [s[4], s[5]] + s[10:], S_lo_override=[t5, s[6]], skip_bit0=True
        )

        # Uncompute t5 back to 0
        c.cx(a[3], a[2])
        c.cx(a[3], a[1])
        c.and_uncompute(a[2], a[1], t5)
        c.cx(a[3], a[1])
        c.cx(a[3], a[2])

        # Booth k = 3: writes s[11..14] and updates s[7..10]
        _booth_step_p(c, a, s, p, 3, [s[3], s[4], s[5], s[14], s[15]])

        # Uncompute p[1..3] so s[0..5] are all clean zero
        for i in range(1, 4):
            c.and_uncompute(a[i - 1], a[i], p[i])

        c.x(a[7])
        _add_final(c, a, s[8:], s[:6])
        _write_low_6(c, a, s)
        return c

    if n % 2 == 1:
        # Odd n >= 9: zero-ancilla radix-2 with 6 delayed low bits
        c = ReversibleCircuit(3 * n)
        a = list(range(n))
        s = list(range(n, 3 * n))

        c.and_compute(a[3], a[2], s[7])
        c.cx(a[3], s[6])
        c.cx(s[7], s[6])
        c.ccx(s[7], a[1], s[6])

        m, c0, c1, c2 = s[0], s[1], s[2], s[3]
        c.cx(a[1], a[2])
        c.cx(a[1], a[3])
        c.and_compute(a[2], a[3], m)
        c.cx(a[1], m)
        c.cx(a[1], a[3])
        c.cx(a[1], a[2])

        c.and_compute(a[0], m, c0)

        c.cx(c0, a[1])
        c.cx(c0, s[6])
        c.and_compute(a[1], s[6], c1)
        c.cx(c0, c1)

        c.cx(c1, a[2])
        c.cx(c1, s[7])
        c.and_compute(a[2], s[7], c2)
        c.cx(c1, c2)

        c.cx(a[3], c2)
        c.x(c2)
        c.and_compute(a[4], c2, s[8])
        c.x(c2)
        c.cx(a[3], c2)
        c.cx(a[4], s[9])
        c.x(a[3])
        c.ccx(s[8], a[3], s[9])
        c.x(a[3])

        c.cx(c1, c2)
        c.and_uncompute(a[2], s[7], c2)
        c.cx(c1, s[7])
        c.ccx(a[4], a[2], s[7])
        c.cx(c1, a[2])

        c.cx(c0, c1)
        c.and_uncompute(a[1], s[6], c1)
        c.cx(c0, s[6])
        c.ccx(a[4], a[1], s[6])
        c.cx(c0, a[1])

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

    # Even n >= 10: Hybrid radix-4 Booth on b_{n-2} = A_{n-2} - 2^{n-3} plus
    # two LSB-first radix-2 steps (j = n - 2, n - 1), using 1 extra ancilla
    # (3n + 1 qubits; 212 Toffolis on 49 qubits at n = 16).
    c = ReversibleCircuit(3 * n + 1)
    a = list(range(n))
    s = list(range(n, 3 * n))
    extra = [3 * n]
    m_sub = n - 2

    # Flip bit m_sub - 1 so a[0..m_sub-1] represents b_{m_sub} = A_{m_sub} - 2^{m_sub-1}
    c.x(a[m_sub - 1])

    # Precompute adjacent products p[i] = a[i-1] & a[i] for i = 1..6 into s[0..5]
    p = {i: s[i - 1] for i in range(1, 7)}
    for i in range(1, 7):
        c.and_compute(a[i - 1], a[i], p[i])

    # Booth step k = 2: directly computes s[7..10] of B_3^2 (no t5/t6)
    _booth_step_k2_low7(c, a, s, p, [s[6]] + extra + s[10:])

    # Booth steps k = 3, 4 using precomputed p[1..6]
    _booth_step_p(c, a, s, p, 3, [s[6]] + extra + s[14:])
    if m_sub >= 10:
        _booth_step_p(c, a, s, p, 4, [s[6]] + extra + s[18:])

    if m_sub >= 12:
        # Extend precomputed products with p[7] in s[6] for Booth step k = 5
        p[7] = s[6]
        c.and_compute(a[6], a[7], p[7])
        _booth_step_p(c, a, s, p, 5, extra + s[22:])
        for i in range(1, 8):
            c.and_uncompute(a[i - 1], a[i], p[i])
    else:
        for i in range(1, 7):
            c.and_uncompute(a[i - 1], a[i], p[i])

    # Booth steps k = 6..m_sub//2 - 1 without precomputed p
    for k in range(6, m_sub // 2):
        _booth_step_nop(c, a, s, k, s[:7] + extra + s[4 * k + 2 :])

    # Restore bit m_sub - 1
    c.x(a[m_sub - 1])

    # Convert b_{m_sub}^2 to A_{m_sub}^2 via s[m_sub..2*m_sub-1] += A_{m_sub} - 2^{m_sub-2}
    _add_final(c, a[:m_sub], s[m_sub : 2 * m_sub], s[:7] + extra + s[2 * m_sub :])

    # Finish the top two bits of a via LSB-first radix-2 steps j = n - 2 and j = n - 1
    _step_j(c, a, s, n - 2, s[:7] + extra + s[2 * (n - 2) + 1 :])
    _step_j(c, a, s, n - 1, s[:7] + extra + s[2 * (n - 1) + 1 :])

    # Reconstruct delayed low bits s[0..6]
    _write_low_7(c, a, s)
    return c
