"""Zero-ancilla shifted-binary LSB-first squaring via X_j = A_j - 2^{j-1}.

Uses the recurrence X_{j+1} = X_j + 2^{j-1} * (2*a_j - 1) whose digit
s_j = 2*a_j - 1 in {-1, +1} is never zero, replacing controlled additions with
uncontrolled 2's-complement additions at j Toffolis per step (all Gidney):
- n <= 4: specialized zero-ancilla circuits.
- 5 <= n <= 9: zero-ancilla (3n qubits) shifted-binary squaring with 4 delayed
  low bits, 5-Toffoli X_4^2[4..6] bootstrap, and _add_final conversion
  (38 Toffolis on 24 qubits at n = 8).
- n >= 10: zero-ancilla (3n qubits) shifted-binary squaring with 6 delayed low
  bits, 15-Toffoli Booth k = 2 bootstrap of X_6^2[6..10] (with a[5] flipped),
  and _add_final conversion (158 Toffolis on 48 qubits at n = 16).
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
    """Compute s[4..6] of (A_4 - 8)^2 directly in 5 Toffolis, leaving s[0..3] zero."""
    c1 = s[0]
    t01 = s[1]

    c.x(a[0])
    c.x(a[1])
    c.and_compute(a[0], a[1], t01)
    c.x(a[2])
    c.and_compute(t01, a[2], s[4])
    c.x(a[2])
    c.and_uncompute(a[0], a[1], t01)
    c.x(a[1])
    c.x(a[0])

    c.cx(a[2], a[1])
    c.cx(a[3], a[1])
    c.and_compute(a[0], a[1], c1)
    c.cx(a[3], a[1])
    c.cx(a[2], a[1])

    u = s[4]
    p = a[1]
    q = a[2]
    neg = a[3]
    c.x(neg)

    c.and_compute(u, neg, s[6])

    c.cx(neg, u)
    c.cx(u, p)
    c.cx(u, c1)
    c.and_compute(p, c1, s[5])
    c.cx(u, c1)
    c.cx(u, p)
    c.cx(neg, u)
    c.cx(q, s[5])
    c.x(s[5])
    c.cx(neg, s[5])
    c.cx(p, s[5])
    c.cx(c1, s[5])

    c.cx(p, u)
    c.cx(c1, u)
    c.x(u)
    c.x(neg)

    c.cx(a[2], a[1])
    c.cx(a[3], a[1])
    c.and_uncompute(a[0], a[1], c1)
    c.cx(a[3], a[1])
    c.cx(a[2], a[1])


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
    """Radix-4 Booth step k using precomputed p[1..2k-3] (and optional p[2k-2])."""
    S = S_lo_override if S_lo_override is not None else s[2 * k + 1 : 4 * k - 1]
    am = a[2 * k - 1]
    a0 = a[2 * k]
    ap = a[2 * k + 1]
    c2_q, x0_q, c0_q, h_q = z[0], z[1], z[2], z[3]
    mid_pool = z[4:]
    L = 2 * k - 2
    M_mid = L - 1

    c.cx(ap, am)
    c.cx(ap, a0)
    c.and_compute(am, a0, c2_q)
    c.cx(ap, a0)
    c.cx(ap, am)

    for q in S:
        c.cx(ap, q)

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

    c.and_compute(c1_q, a[0], x0_q)
    c.and_compute(x0_q, S[0], c0_q)
    carry_out[0] = c0_q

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

    c.and_uncompute(x0_q, S[0], c0_q)
    if not skip_bit0:
        c.cx(x0_q, S[0])
    c.and_uncompute(c1_q, a[0], x0_q)

    c.cx(am, a0)

    for q in S:
        c.cx(ap, q)

    c.x(u2)
    c.and_compute(c2_q, u2, s[4 * k + 2])
    c.x(u2)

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

    # Bootstrap s[6..10] of X_6^2 = (A_6 - 32)^2 in 15 Toffolis via Booth k = 2
    p = {i: s[i - 1] for i in range(1, 4)}
    for i in range(1, 4):
        c.and_compute(a[i - 1], a[i], p[i])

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

    c.x(a[5])
    _booth_step_p(
        c, a, s, p, 2, [s[4], s[5]] + s[10:], S_lo_override=[t5, s[6]], skip_bit0=True
    )
    c.x(a[5])

    c.cx(a[3], a[2])
    c.cx(a[3], a[1])
    c.and_uncompute(a[2], a[1], t5)
    c.cx(a[3], a[1])
    c.cx(a[3], a[2])

    for i in range(1, 4):
        c.and_uncompute(a[i - 1], a[i], p[i])

    for j in range(6, n):
        _step_x(c, a, s, j, s[:6] + s[2 * j + 1 :])

    _add_final(c, a, s[n:], s[:6])
    _write_low_6(c, a, s)
    return c
