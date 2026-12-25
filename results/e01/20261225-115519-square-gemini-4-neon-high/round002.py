"""Radix-4 Booth squaring with precomputed adjacent products, 7-bit delayed low
reconstruction, and hybrid Gidney/Cuccaro arithmetic.

For n <= 8 and odd n >= 9, uses zero-ancilla LSB-first radix-2 squaring
(51 Toffolis on 24 qubits at n = 8).

For even n >= 10, computes b^2 where b = a - 2^{n-1} using n/2 radix-4 Booth
digits with 1 extra ancilla qubit (3n + 1 total qubits; 225 Toffolis on 49
qubits at n = 16):
1. Precomputes adjacent products p_i = a_{i-1} & a_i for i = 1..6 into s[0..5]
   so Booth steps k = 2, 3, 4 compute x_i = (c1 & a_i) ^ (c2 & a_{i-1}) in 1
   Toffoli via ((c1 ^ a_{i-1}) & (c2 ^ a_i)) ^ p_i and perform uncontrolled
   addition via 2's complement target negation.
2. Keeps s[0..6] clean zero throughout steps k >= 3 using temporary B_2^2 bits
   at k = 2 (simplifying bit 5 since it is only gated by a[0]) and uncomputing
   them with zero Toffolis.
3. Uncomputes p_1..p_6 after k = 4, then runs controlled Booth steps for k >= 5
   using c_1 & a_0 at bit 0, s[4k+2] freed as a carry ancilla, 1-Toffoli
   zero-target cswap, and hybrid Gidney/Cuccaro carries.
4. Converts b^2 to a^2 via s[n..2n-1] += a - 2^{n-2} (using clean zero s[2n-1]
   directly as the final carry-out) and reconstructs s[0..6] in 10 Toffolis.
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


def _booth_step_p(
    c: ReversibleCircuit,
    a: list[int],
    s: list[int],
    p: dict[int, int],
    k: int,
    z: list[int],
    S_override: list[int] | None = None,
    skip_low_2: bool = False,
) -> None:
    """Radix-4 Booth step k using precomputed p[i] = a[i-1] & a[i] (i = 1..2k-2).

    Updates S = s[2k+1..4k+2] (or S_override) from B_k^2 to B_{k+1}^2.
    Requires len(z) >= 3 clean zero qubits disjoint from a, p, and S.
    """
    S = S_override if S_override is not None else s[2 * k + 1 : 4 * k + 3]
    am = a[2 * k - 1]
    a0 = a[2 * k]
    ap = a[2 * k + 1]
    c2_q = z[0]
    rem = z[1:]
    L = 2 * k

    has_p2k = (2 * k) in p
    has_p2k1 = (2 * k + 1) in p

    # Step 1: preload C_k into S[2k-1..2k+1] and compute c2 into c2_q
    if has_p2k and has_p2k1:
        c.cx(a0, S[2 * k - 1])
        c.cx(p[2 * k], S[2 * k - 1])
        c.and_compute(am, ap, c2_q)
        c.cx(p[2 * k], S[2 * k])
        c.cx(c2_q, S[2 * k])
        c.cx(ap, c2_q)
        c.cx(p[2 * k], c2_q)
        c.cx(p[2 * k + 1], c2_q)
        c.and_compute(c2_q, ap, S[2 * k + 1])
    else:
        if has_p2k:
            c.cx(a0, S[2 * k - 1])
            c.cx(p[2 * k], S[2 * k - 1])
        else:
            c.x(am)
            c.and_compute(am, a0, S[2 * k - 1])
            c.x(am)
        c.cx(ap, a0)
        c.and_compute(am, a0, S[2 * k])
        c.cx(ap, am)
        c.and_compute(am, a0, c2_q)
        c.cx(ap, am)
        c.cx(ap, a0)
        c.and_compute(c2_q, ap, S[2 * k + 1])

    # Step 2: 2's-complement negate S controlled on neg = ap
    for q in S:
        c.cx(ap, q)

    # Set c1_q = a0 <- am ^ a0
    c.cx(am, a0)
    c1_q = a0

    R = len(rem)
    if R >= 4:
        x0_q, c0_q, xL_q, cL_q = rem[0], rem[1], rem[2], rem[3]
        mid_pool = rem[4:]
        M_mid = L - 2
        R_mid = len(mid_pool)
        n1 = min(M_mid, R_mid)
        n2 = min(M_mid, R_mid - n1)
        n0 = M_mid - n1
        mode1_end = M_mid - n2  # bits 1..n0: mode 0; n0+1..mode1_end: mode 1; mode1_end+1..M_mid: mode 2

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

        # Forward bit L - 1
        prev_c = carry_out[L - 2]
        c.and_compute(c2_q, a[L - 2], xL_q)
        c.cx(prev_c, xL_q)
        c.cx(prev_c, S[L - 1])
        c.and_compute(xL_q, S[L - 1], cL_q)
        c.cx(prev_c, cL_q)

        # Turnaround
        c.ccx(S[L], cL_q, S[L + 1])
        c.cx(cL_q, S[L])

        # Backward bit L - 1
        c.cx(prev_c, cL_q)
        c.and_uncompute(xL_q, S[L - 1], cL_q)
        c.cx(prev_c, xL_q)
        c.cx(xL_q, S[L - 1])
        c.and_uncompute(c2_q, a[L - 2], xL_q)

        # Backward middle bits: Mode 2
        for i in range(M_mid, mode1_end, -1):
            prev_c = carry_out[i - 1]
            xi = xv[i]
            ci = cv[i]
            c.cx(prev_c, ci)
            c.and_uncompute(xi, S[i], ci)
            c.cx(prev_c, xi)
            if skip_low_2 and i == 1:
                c.cx(prev_c, S[i])
            else:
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
        if not skip_low_2:
            c.cx(x0_q, S[0])
        c.and_uncompute(c1_q, a[0], x0_q)
    else:
        # 2 <= R < 4: share tmp for bit 0 and bit L - 1, Mode 0 for all middle bits
        c0_q, tmp = rem[0], rem[1]
        carry_out = {0: c0_q}

        c.and_compute(c1_q, a[0], tmp)
        c.and_compute(tmp, S[0], c0_q)
        c.and_uncompute(c1_q, a[0], tmp)

        for i in range(1, L - 1):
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

        prev_c = carry_out[L - 2]
        c.and_compute(c2_q, a[L - 2], tmp)
        c.cx(tmp, S[L - 1])
        c.cx(tmp, prev_c)
        c.ccx(prev_c, S[L - 1], tmp)

        c.ccx(S[L], tmp, S[L + 1])
        c.cx(tmp, S[L])

        c.ccx(prev_c, S[L - 1], tmp)
        c.cx(tmp, prev_c)
        c.cx(prev_c, S[L - 1])
        c.and_uncompute(c2_q, a[L - 2], tmp)

        for i in range(L - 2, 0, -1):
            prev_c = carry_out[i - 1]
            c.ccx(prev_c, S[i], p[i])
            c.cx(p[i], prev_c)
            c.cx(prev_c, S[i])
            c.cx(a[i - 1], c1_q)
            c.cx(a[i], c2_q)
            c.ccx(c1_q, c2_q, p[i])
            c.cx(a[i], c2_q)
            c.cx(a[i - 1], c1_q)

        c.and_compute(c1_q, a[0], tmp)
        c.and_uncompute(tmp, S[0], c0_q)
        c.cx(tmp, S[0])
        c.and_uncompute(c1_q, a[0], tmp)

    # Restore a0 from c1_q
    c.cx(am, a0)

    # Step 4: undo 2's-complement negation of S
    for q in S:
        c.cx(ap, q)

    # Step 5: uncompute c2_q
    if has_p2k and has_p2k1:
        c.cx(p[2 * k + 1], c2_q)
        c.cx(p[2 * k], c2_q)
        c.cx(ap, c2_q)
        c.and_uncompute(am, ap, c2_q)
    else:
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

        # Forward cswap a[0..M-1] into z_save
        c.and_compute(c2_q, a[M - 1], z_save)
        c.cx(z_save, a[M - 1])
        for i in range(M - 1, 0, -1):
            c.cx(a[i - 1], a[i])
            c.ccx(c2_q, a[i], a[i - 1])
            c.cx(a[i - 1], a[i])

        # Prepare t_q[M..L-1] before flipping a[1..2k-2] by neg = ap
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

        # Forward bit 0 (a[0] holds a_0 & ~c2)
        c.cx(ap, b[0])
        c.and_compute(a[0], b[0], c0_q)
        c.cx(ap, c0_q)
        c.cx(ap, b[0])

        carry_out = {0: c0_q}

        # Forward Cuccaro bits 1..M-1 (carry in a[i])
        for i in range(1, M):
            prev_c = carry_out[i - 1]
            c.cx(a[i], b[i])
            c.cx(a[i], prev_c)
            c.ccx(prev_c, b[i], a[i])
            carry_out[i] = a[i]

        # Forward Cuccaro bits M..L-1 (carry in t_q[i])
        for i in range(M, L):
            prev_c = carry_out[i - 1]
            ti = t_q[i]
            c.cx(ti, b[i])
            c.cx(ti, prev_c)
            c.ccx(prev_c, b[i], ti)
            carry_out[i] = ti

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

        # Backward Cuccaro bits L-1 down to M
        for i in range(L - 1, M - 1, -1):
            prev_c = carry_out[i - 1]
            ti = t_q[i]
            c.ccx(prev_c, b[i], ti)
            c.cx(ti, b[i])
            c.ccx(a0, prev_c, b[i])
            c.cx(ti, prev_c)

        # Backward Cuccaro bits M-1 down to 1
        for i in range(M - 1, 0, -1):
            prev_c = carry_out[i - 1]
            c.ccx(prev_c, b[i], a[i])
            c.cx(a[i], b[i])
            c.ccx(a0, prev_c, b[i])
            c.cx(a[i], prev_c)

        # Backward bit 0
        c.cx(ap, b[0])
        c.cx(ap, c0_q)
        c.and_uncompute(a[0], b[0], c0_q)
        c.cx(ap, b[0])
        c.ccx(a0, a[0], b[0])

        # Uncompute t_q[M..L-1] and restore a[0..2k-2], z_save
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

    if n <= 8:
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

    # Even n >= 10: Radix-4 Booth on b = a - 2^{n-1} with 1 extra ancilla and 7 delayed low bits
    c = ReversibleCircuit(3 * n + 1)
    a = list(range(n))
    s = list(range(n, 3 * n))
    extra = [3 * n]

    # Flip MSB so a represents signed 2's-complement b = a - 2^{n-1}
    c.x(a[n - 1])

    # Precompute adjacent products p[i] = a[i-1] & a[i] for i = 1..6 into s[0..5]
    p = {i: s[i - 1] for i in range(1, 7)}
    for i in range(1, 7):
        c.and_compute(a[i - 1], a[i], p[i])

    # Compute temporary bits 5 and 6 of B_2^2 into t5 = s[6], t6 = extra[0]
    t5, t6 = s[6], extra[0]
    c.cx(a[3], a[2])
    c.cx(a[3], a[1])
    c.and_compute(a[2], a[1], t5)
    c.cx(a[3], a[1])
    c.cx(a[3], a[2])

    c.cx(p[3], a[3])
    c.x(a[0])
    c.cx(a[1], a[0])
    c.cx(p[1], a[0])
    c.and_compute(a[3], a[0], t6)
    c.cx(p[1], a[0])
    c.cx(a[1], a[0])
    c.x(a[0])
    c.cx(p[3], a[3])

    # Booth step k = 2: produces s[7..10] of B_3^2, leaving t5 and t6 unchanged
    _booth_step_p(
        c, a, s, p, 2, s[11:], S_override=[t5, t6, s[7], s[8], s[9], s[10]], skip_low_2=True
    )

    # Uncompute t6 and t5 back to 0 (s[6] and extra[0] clean zero)
    c.cx(p[3], a[3])
    c.x(a[0])
    c.cx(a[1], a[0])
    c.cx(p[1], a[0])
    c.and_uncompute(a[3], a[0], t6)
    c.cx(p[1], a[0])
    c.cx(a[1], a[0])
    c.x(a[0])
    c.cx(p[3], a[3])

    c.cx(a[3], a[2])
    c.cx(a[3], a[1])
    c.and_uncompute(a[2], a[1], t5)
    c.cx(a[3], a[1])
    c.cx(a[3], a[2])

    # Booth steps k = 3, 4 using precomputed p[1..6]
    _booth_step_p(c, a, s, p, 3, [s[6]] + extra + s[15:])
    _booth_step_p(c, a, s, p, 4, [s[6]] + extra + s[19:])

    # Uncompute p[1..6] back to 0 so s[0..6] and extra[0] are all clean zero
    for i in range(1, 7):
        c.and_uncompute(a[i - 1], a[i], p[i])

    # Booth steps k = 5..n//2 - 1 without precomputed p
    for k in range(5, n // 2):
        _booth_step_nop(c, a, s, k, s[:7] + extra + s[4 * k + 2 :])

    # Restore original MSB a[n - 1]
    c.x(a[n - 1])

    # Convert b^2 to a^2 via s[n..2n-1] += a - 2^{n-2} (mod 2^n)
    _add_final(c, a, s[n:], s[:7] + extra)

    # Reconstruct delayed low bits s[0..6]
    _write_low_7(c, a, s)
    return c
