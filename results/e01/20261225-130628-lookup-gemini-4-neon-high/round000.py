"""Split-address rank-compressed modular lookup with RREF pivot zero-Toffoli uncomputation."""
import itertools
from qwb.referees.reversible import ReversibleCircuit


C_MUL = 0x9E3779B1
C_OFF = 0x7F4A7C15
MASK32 = 0xFFFFFFFF
MASK24 = 0xFFFFFF
MOD24 = 1 << 24


def _popcount(x: int) -> int:
    return bin(x).count("1")


def _mobius(vals, m: int):
    anf = list(vals)
    size = 1 << m
    for i in range(m):
        step = 1 << i
        for mask in range(size):
            if mask & step:
                anf[mask] ^= anf[mask ^ step]
    return anf


def _maj(c: ReversibleCircuit, carry: int, out_b: int, b_bit: int):
    c.cx(b_bit, out_b)
    c.cx(b_bit, carry)
    c.ccx(carry, out_b, b_bit)


def _maj_inv(c: ReversibleCircuit, carry: int, out_b: int, b_bit: int):
    c.ccx(carry, out_b, b_bit)
    c.cx(b_bit, carry)
    c.cx(b_bit, out_b)


def _uma(c: ReversibleCircuit, carry: int, out_b: int, b_bit: int):
    c.ccx(carry, out_b, b_bit)
    c.cx(b_bit, carry)
    c.cx(carry, out_b)


def _gidney_fwd(c: ReversibleCircuit, carry: int, out_b: int, b_bit: int, next_c: int):
    c.cx(carry, out_b)
    c.cx(carry, b_bit)
    c.and_compute(out_b, b_bit, next_c)
    c.cx(carry, next_c)


def _gidney_bwd_sum(c: ReversibleCircuit, carry: int, out_b: int, b_bit: int, next_c: int):
    c.cx(carry, next_c)
    c.and_uncompute(out_b, b_bit, next_c)
    c.cx(carry, b_bit)
    c.cx(b_bit, out_b)


def _gidney_bwd_restore(c: ReversibleCircuit, carry: int, out_b: int, b_bit: int, next_c: int):
    c.cx(carry, next_c)
    c.and_uncompute(out_b, b_bit, next_c)
    c.cx(carry, b_bit)
    c.cx(carry, out_b)


def _build_forest(req_masks, m: int):
    nodes = set(req_masks)
    parent = {}
    for deg in range(m, 1, -1):
        for s in sorted(x for x in list(nodes) if _popcount(x) == deg):
            if deg == 2:
                b0 = (s & -s).bit_length() - 1
                b1 = (s ^ (1 << b0)).bit_length() - 1
                parent[s] = (1 << b0, b1)
            else:
                chosen = None
                for bit in range(m):
                    if (s >> bit) & 1:
                        p = s ^ (1 << bit)
                        if p in nodes:
                            chosen = (p, bit)
                            break
                if chosen is None:
                    bit = s.bit_length() - 1
                    p = s ^ (1 << bit)
                    nodes.add(p)
                    chosen = (p, bit)
                parent[s] = chosen
    children = {s: [] for s in nodes}
    roots = []
    for s in sorted(nodes):
        p, _ = parent[s]
        if _popcount(p) == 1:
            roots.append(s)
        else:
            children[p].append(s)
    max_depth = 0

    def dfs_depth(s: int, d: int):
        nonlocal max_depth
        if d > max_depth:
            max_depth = d
        for ch in children[s]:
            dfs_depth(ch, d + 1)

    for r in roots:
        dfs_depth(r, 1)
    return nodes, parent, children, roots, max_depth


def _run_forest(c: ReversibleCircuit, q, anc, roots, children, parent, on_visit):
    def dfs(s: int, d: int):
        p, bit = parent[s]
        if d == 0:
            wire_a = q[p.bit_length() - 1]
        else:
            wire_a = anc[d - 1]
        c.and_compute(wire_a, q[bit], anc[d])
        on_visit(s, anc[d])
        for ch in children[s]:
            dfs(ch, d + 1)
        c.and_uncompute(wire_a, q[bit], anc[d])

    for r in roots:
        dfs(r, 0)


def _is_independent(anf_y, masks):
    basis = {}
    for s in masks:
        v = anf_y[s]
        while v:
            lb = v.bit_length() - 1
            if lb in basis:
                v ^= basis[lb]
            else:
                basis[lb] = v
                break
        else:
            return False
    return True


def _evaluate_pivots(anf_y, M: int, m: int, pivots, piv_parent, anf_extra):
    pivots = sorted(pivots, key=lambda s: (_popcount(s), s))
    piv_set = set(pivots)
    R = len(pivots)

    row_val = [0] * M
    size = 1 << m
    for mask in range(size):
        v = anf_y[mask]
        if v:
            bit_m = 1 << mask
            for r in range(M):
                if (v >> r) & 1:
                    row_val[r] |= bit_m

    used_q = [False] * M
    piv_q = [-1] * R
    to_piv_cnots = []
    for i, s in enumerate(pivots):
        p = -1
        for r in range(M):
            if not used_q[r] and ((row_val[r] >> s) & 1):
                p = r
                break
        used_q[p] = True
        piv_q[i] = p
        for r in range(M):
            if r != p and ((row_val[r] >> s) & 1):
                row_val[r] ^= row_val[p]
                to_piv_cnots.append((p, r))

    bwd_mask_or = 0
    for r in range(M):
        bwd_mask_or |= row_val[r]

    req_bwd = []
    req_fwd = []
    for mask in range(size):
        if _popcount(mask) >= 2 and mask not in piv_set:
            in_y = (bwd_mask_or >> mask) & 1
            in_e = anf_extra is not None and anf_extra[mask] != 0
            if in_y:
                req_bwd.append(mask)
                req_fwd.append(mask)
            elif in_e:
                req_fwd.append(mask)

    fwd_nodes, fwd_parent, fwd_children, fwd_roots, anc_fwd = _build_forest(req_fwd, m)
    bwd_nodes, bwd_parent, bwd_children, bwd_roots, anc_bwd = _build_forest(req_bwd, m)

    return {
        "pivots": pivots,
        "piv_set": piv_set,
        "piv_parent": dict(piv_parent),
        "piv_q": piv_q,
        "to_piv_cnots": to_piv_cnots,
        "row_val": row_val,
        "anf_extra": anf_extra,
        "m": m,
        "fwd_roots": fwd_roots,
        "fwd_children": fwd_children,
        "fwd_parent": fwd_parent,
        "bwd_roots": bwd_roots,
        "bwd_children": bwd_children,
        "bwd_parent": bwd_parent,
        "t_fwd": R + len(fwd_nodes),
        "t_bwd": len(bwd_nodes),
        "anc_fwd": anc_fwd,
        "anc_bwd": anc_bwd,
        "anc_needed": max(anc_fwd, anc_bwd),
    }


def _greedy_pivots(anf_y, M: int, m: int, prefer_bit: int = -1):
    basis = {}
    pivots = []
    piv_set = set()
    piv_parent = {}
    size = 1 << m

    def try_add(s: int, require_bit: int = -1):
        if len(pivots) >= M or s in piv_set:
            return
        deg = _popcount(s)
        if deg == 2:
            b0 = (s & -s).bit_length() - 1
            b1 = (s ^ (1 << b0)).bit_length() - 1
            cand_p = (1 << b0, b1)
        else:
            cand_p = None
            for bit in range(m):
                if (s >> bit) & 1:
                    if require_bit >= 0 and bit == require_bit:
                        continue
                    p = s ^ (1 << bit)
                    if p in piv_set:
                        cand_p = (p, bit)
                        break
            if cand_p is None:
                return
        v = anf_y[s]
        while v:
            lb = v.bit_length() - 1
            if lb in basis:
                v ^= basis[lb]
            else:
                basis[lb] = v
                pivots.append(s)
                piv_set.add(s)
                piv_parent[s] = cand_p
                return

    if prefer_bit >= 0:
        for deg in range(2, m + 1):
            for s in range(size):
                if _popcount(s) == deg and ((s >> prefer_bit) & 1):
                    try_add(s, require_bit=prefer_bit)
    for deg in range(2, m + 1):
        for s in range(size):
            if _popcount(s) == deg:
                try_add(s)
    return pivots, piv_parent


def _plan_pivot_anf(anf_y, M: int, m: int, anf_extra=None, keep_by_anc: bool = False):
    if M == 0:
        plan = _evaluate_pivots(anf_y, 0, m, [], {}, anf_extra)
        return {plan["anc_needed"]: plan} if keep_by_anc else plan

    candidates = []

    if m == 5 and M >= 12:
        for v4 in range(5):
            rest = [i for i in range(5) if i != v4]
            pairings = [
                (rest[0], rest[1], rest[2], rest[3]),
                (rest[0], rest[2], rest[1], rest[3]),
                (rest[0], rest[3], rest[1], rest[2]),
            ]
            for a, b, c_i, d in pairings:
                m_ab = (1 << a) | (1 << b)
                m_cd = (1 << c_i) | (1 << d)
                m_abc = m_ab | (1 << c_i)
                m_abd = m_ab | (1 << d)
                m_acd = m_cd | (1 << a)
                m_bcd = m_cd | (1 << b)
                m_abcd = m_abc | (1 << d)
                m_abce = m_abc | (1 << v4)
                m_abde = m_abd | (1 << v4)
                m_acde = m_acd | (1 << v4)
                m_bcde = m_bcd | (1 << v4)
                m_all = m_abcd | (1 << v4)
                pivs = [
                    m_ab, m_cd, m_abc, m_abd, m_acd, m_bcd,
                    m_abcd, m_abce, m_abde, m_acde, m_bcde, m_all,
                ]
                pp = {
                    m_ab: (1 << a, b),
                    m_cd: (1 << c_i, d),
                    m_abc: (m_ab, c_i),
                    m_abd: (m_ab, d),
                    m_acd: (m_cd, a),
                    m_bcd: (m_cd, b),
                    m_abcd: (m_abc, d),
                    m_abce: (m_abc, v4),
                    m_abde: (m_abd, v4),
                    m_acde: (m_acd, v4),
                    m_bcde: (m_bcd, v4),
                    m_all: (m_abcd, v4),
                }
                if _is_independent(anf_y, pivs):
                    added = False
                    if M >= 13:
                        for u in (a, b, c_i, d):
                            m_u4 = (1 << u) | (1 << v4)
                            pivs13 = pivs + [m_u4]
                            if _is_independent(anf_y, pivs13):
                                pp13 = dict(pp)
                                pp13[m_u4] = (1 << u, v4)
                                candidates.append((pivs13, pp13))
                                added = True
                                break
                    if not added:
                        candidates.append((pivs, pp))
                    break
            if candidates:
                break

    candidates.append(_greedy_pivots(anf_y, M, m, prefer_bit=-1))
    for vb in range(m):
        candidates.append(_greedy_pivots(anf_y, M, m, prefer_bit=vb))

    if keep_by_anc:
        best_by_anc = {}
        for pivs, pp in candidates:
            plan = _evaluate_pivots(anf_y, M, m, pivs, pp, anf_extra)
            a_need = plan["anc_needed"]
            prev = best_by_anc.get(a_need)
            if prev is None or (plan["t_fwd"] + plan["t_bwd"] < prev["t_fwd"] + prev["t_bwd"]):
                best_by_anc[a_need] = plan
        return best_by_anc

    best_plan = None
    for pivs, pp in candidates:
        plan = _evaluate_pivots(anf_y, M, m, pivs, pp, anf_extra)
        if best_plan is None or (plan["t_fwd"] + plan["t_bwd"] < best_plan["t_fwd"] + best_plan["t_bwd"]):
            best_plan = plan
    return best_plan


def _apply_pivot_anf_fwd(c: ReversibleCircuit, q, y, anc, plan, extra=None):
    pivots = plan["pivots"]
    piv_set = plan["piv_set"]
    piv_parent = plan["piv_parent"]
    piv_q = plan["piv_q"]
    to_piv_cnots = plan["to_piv_cnots"]
    row_val = plan["row_val"]
    anf_extra = plan["anf_extra"]
    m = plan["m"]
    M = len(y)
    E = len(extra) if extra is not None else 0

    piv_wire = {}
    for i, s in enumerate(pivots):
        p, bit = piv_parent[s]
        if _popcount(p) == 1:
            wire_a = q[p.bit_length() - 1]
        else:
            wire_a = piv_wire[p]
        targ = y[piv_q[i]]
        c.and_compute(wire_a, q[bit], targ)
        piv_wire[s] = targ
        if extra is not None:
            em = anf_extra[s]
            for e in range(E):
                if (em >> e) & 1:
                    c.cx(targ, extra[e])

    def on_visit(s: int, w: int):
        if s not in piv_set:
            for r in range(M):
                if (row_val[r] >> s) & 1:
                    c.cx(w, y[r])
            if extra is not None:
                em = anf_extra[s]
                for e in range(E):
                    if (em >> e) & 1:
                        c.cx(w, extra[e])

    _run_forest(c, q, anc, plan["fwd_roots"], plan["fwd_children"], plan["fwd_parent"], on_visit)

    for r in range(M):
        rv = row_val[r]
        if rv & 1:
            c.x(y[r])
        for b in range(m):
            if (rv >> (1 << b)) & 1:
                c.cx(q[b], y[r])
    if extra is not None:
        e0 = anf_extra[0]
        for e in range(E):
            if (e0 >> e) & 1:
                c.x(extra[e])
        for b in range(m):
            eb = anf_extra[1 << b]
            if eb:
                for e in range(E):
                    if (eb >> e) & 1:
                        c.cx(q[b], extra[e])

    for ctrl, targ in reversed(to_piv_cnots):
        c.cx(y[ctrl], y[targ])


def _apply_pivot_anf_bwd(c: ReversibleCircuit, q, y, anc, plan):
    pivots = plan["pivots"]
    piv_set = plan["piv_set"]
    piv_parent = plan["piv_parent"]
    piv_q = plan["piv_q"]
    to_piv_cnots = plan["to_piv_cnots"]
    row_val = plan["row_val"]
    m = plan["m"]
    M = len(y)

    for ctrl, targ in to_piv_cnots:
        c.cx(y[ctrl], y[targ])

    for r in range(M):
        rv = row_val[r]
        if rv & 1:
            c.x(y[r])
        for b in range(m):
            if (rv >> (1 << b)) & 1:
                c.cx(q[b], y[r])

    def on_visit(s: int, w: int):
        if s not in piv_set:
            for r in range(M):
                if (row_val[r] >> s) & 1:
                    c.cx(w, y[r])

    _run_forest(c, q, anc, plan["bwd_roots"], plan["bwd_children"], plan["bwd_parent"], on_visit)

    piv_wire = {pivots[i]: y[piv_q[i]] for i in range(len(pivots))}
    for i in range(len(pivots) - 1, -1, -1):
        s = pivots[i]
        p, bit = piv_parent[s]
        if _popcount(p) == 1:
            wire_a = q[p.bit_length() - 1]
        else:
            wire_a = piv_wire[p]
        c.and_uncompute(wire_a, q[bit], y[piv_q[i]])


def _candidate_gammas(a_lo_raw, b_lo_raw):
    gammas = [0]
    ub = sorted(set(b_lo_raw))
    if len(ub) > 1:
        gaps = []
        for i in range(len(ub)):
            nxt = (i + 1) % len(ub)
            g = (ub[nxt] - ub[i]) & MASK24
            if g == 0:
                g = MOD24
            gaps.append((g, ub[nxt]))
        gaps.sort(reverse=True)
        for _, u_nxt in gaps[:2]:
            gammas.append((MOD24 - u_nxt) & MASK24)
    ua = sorted(set(a_lo_raw))
    if len(ua) > 1:
        best_g = -1
        best_u = 0
        for i in range(len(ua)):
            nxt = (i + 1) % len(ua)
            g = (ua[nxt] - ua[i]) & MASK24
            if g == 0:
                g = MOD24
            if g > best_g:
                best_g = g
                best_u = ua[nxt]
        gammas.append(best_u & MASK24)
    return list(dict.fromkeys(gammas))


def _compress_split(D: int, V, S0, S1, gamma: int):
    n0 = len(S0)
    n1 = len(S1)
    N0 = 1 << n0
    N1 = 1 << n1

    A_hi = [0] * N0
    A_lo = [0] * N0
    for a in range(N0):
        s = (D - gamma) & MASK32
        for j in range(n0):
            if (a >> j) & 1:
                s = (s + V[S0[j]]) & MASK32
        A_hi[a] = s >> 24
        A_lo[a] = s & MASK24

    B_hi = [0] * N1
    B_lo = [0] * N1
    for b in range(N1):
        s = gamma & MASK32
        for j in range(n1):
            if (b >> j) & 1:
                s = (s + V[S1[j]]) & MASK32
        B_hi[b] = s >> 24
        B_lo[b] = s & MASK24

    a_min = min(A_lo)
    for b in range(N1):
        if B_lo[b] + a_min >= MOD24:
            B_hi[b] = (B_hi[b] + 1) & 0xFF
            B_lo[b] = 0

    sig = [0] * N0
    for a in range(N0):
        alo = A_lo[a]
        mask = 0
        for b in range(N1):
            if alo + B_lo[b] >= MOD24:
                mask |= 1 << b
        sig[a] = mask

    order = sorted(range(N0), key=lambda a: A_lo[a])
    r_vals = [0] * N0
    sig_by_rank = [sig[order[0]]]
    cur_rank = 0
    for idx in range(1, N0):
        a = order[idx]
        if sig[a] != sig_by_rank[cur_rank]:
            cur_rank += 1
            sig_by_rank.append(sig[a])
        r_vals[a] = cur_rank
    U = cur_rank + 1
    k = (U - 1).bit_length() if U > 1 else 0

    if k == 0:
        t_vals = [0] * N1
    else:
        t_vals = [0] * N1
        mod_k = 1 << k
        for b in range(N1):
            theta = U
            for rk in range(1, U):
                if (sig_by_rank[rk] >> b) & 1:
                    theta = rk
                    break
            t_vals[b] = mod_k - theta

    return k, U, A_hi, r_vals, B_hi, t_vals


def _build_direct_anf(n: int) -> ReversibleCircuit:
    table = [((x * C_MUL + n * C_OFF) & MASK32) >> 24 for x in range(1 << n)]
    anf = _mobius(table, n)
    req = [mask for mask in range(1 << n) if _popcount(mask) >= 2 and anf[mask] != 0]
    _, parent, children, roots, max_depth = _build_forest(req, n)

    c = ReversibleCircuit(n + 8 + max_depth)
    addr = list(range(n))
    out = list(range(n, n + 8))
    anc = list(range(n + 8, n + 8 + max_depth))

    def on_visit(s: int, w: int):
        v = anf[s]
        for k in range(8):
            if (v >> k) & 1:
                c.cx(w, out[k])

    _run_forest(c, addr, anc, roots, children, parent, on_visit)

    v0 = anf[0]
    for k in range(8):
        if (v0 >> k) & 1:
            c.x(out[k])
    for b in range(n):
        vb = anf[1 << b]
        if vb:
            for k in range(8):
                if (vb >> k) & 1:
                    c.cx(addr[b], out[k])
    return c


def _build_split(n: int) -> ReversibleCircuit:
    D = (n * C_OFF) & MASK32
    V = [(C_MUL << i) & MASK32 for i in range(n)]
    n0 = n // 2
    n1 = n - n0

    if n <= 10:
        partitions = [list(comb) for comb in itertools.combinations(range(n), n0)]
    else:
        partitions = [list(range(n0))]

    shortlist = []
    for S0 in partitions:
        s0_set = set(S0)
        S1 = [i for i in range(n) if i not in s0_set]

        N0 = 1 << n0
        N1 = 1 << n1
        a_lo_raw = [0] * N0
        for a in range(N0):
            s = D
            for j in range(n0):
                if (a >> j) & 1:
                    s = (s + V[S0[j]]) & MASK32
            a_lo_raw[a] = s & MASK24
        b_lo_raw = [0] * N1
        for b in range(N1):
            s = 0
            for j in range(n1):
                if (b >> j) & 1:
                    s = (s + V[S1[j]]) & MASK32
            b_lo_raw[b] = s & MASK24

        best_local = None
        for gamma in _candidate_gammas(a_lo_raw, b_lo_raw):
            res = _compress_split(D, V, S0, S1, gamma)
            k, U = res[0], res[1]
            if best_local is None or (k, U) < (best_local[0], best_local[1]):
                best_local = (k, U, S0, S1, res)
        shortlist.append(best_local)

    shortlist.sort(key=lambda item: (item[0], item[1]))
    top_candidates = shortlist[:16]

    best_choice = None
    for k, _, S0, S1, res in top_candidates:
        _, _, A_hi, r_vals, B_hi, t_vals = res
        anf_r = _mobius(r_vals, n0)
        anf_ahi = _mobius(A_hi, n0)
        bt_vals = [B_hi[b] | (t_vals[b] << 8) for b in range(1 << n1)]
        anf_bt = _mobius(bt_vals, n1)

        plan1 = _plan_pivot_anf(anf_r, k, n0, anf_extra=anf_ahi, keep_by_anc=False)
        plans2 = _plan_pivot_anf(anf_bt, 8 + k, n1, anf_extra=None, keep_by_anc=True)

        for anc2, plan2 in plans2.items():
            min_t_anc = max(1, anc2)
            max_t_anc = max(min_t_anc, k + 7)
            for t_anc in range(min_t_anc, max_t_anc + 1):
                if k > 0:
                    g = min(k, t_anc)
                    f = min(7, t_anc - g)
                    t_add = (2 * k - g) + (14 - f)
                else:
                    f = min(7, t_anc)
                    t_add = 14 - f
                t_tot = plan1["t_fwd"] + plan2["t_fwd"] + t_add + plan2["t_bwd"] + plan1["t_bwd"]
                q_tot = n + 16 + 2 * k + t_anc
                score = t_tot * q_tot
                if best_choice is None or score < best_choice[0]:
                    best_choice = (score, k, S0, S1, plan1, plan2, t_anc)

    _, k, S0, S1, plan1, plan2, t_anc = best_choice
    total_qubits = n + 16 + 2 * k + t_anc
    c = ReversibleCircuit(total_qubits)

    out = list(range(n, n + 8))
    rank = list(range(n + 8, n + 8 + k))
    B_hi_reg = list(range(n + 8 + k, n + 16 + k))
    t_reg = list(range(n + 16 + k, n + 16 + 2 * k))
    temp = list(range(n + 16 + 2 * k, total_qubits))

    q0 = list(S0)
    q1 = list(S1)
    bt_reg = B_hi_reg + t_reg
    anc_s1 = B_hi_reg + t_reg + temp

    # Sweep 1: out = A_hi(x0), rank = r(x0)
    _apply_pivot_anf_fwd(c, q0, rank, anc_s1, plan1, extra=out)

    # Sweep 2: B_hi = B_hi'(x1), t = t(x1)
    _apply_pivot_anf_fwd(c, q1, bt_reg, temp, plan2, extra=None)

    # Carry-out of rank + t and in-place out += B_hi + c_in (mod 256)
    if k > 0:
        g = min(k, t_anc)
        f = min(7, t_anc - g)

        # Forward carry-out of rank + t
        c.and_compute(rank[0], t_reg[0], temp[0])
        curr_c = temp[0]
        for j in range(1, g):
            _gidney_fwd(c, curr_c, rank[j], t_reg[j], temp[j])
            curr_c = temp[j]
        for j in range(g, k):
            _maj(c, curr_c, rank[j], t_reg[j])
            curr_c = t_reg[j]

        # In-place out += B_hi + curr_c (mod 256)
        c_wire = curr_c
        for j in range(f):
            _gidney_fwd(c, c_wire, out[j], B_hi_reg[j], temp[g + j])
            c_wire = temp[g + j]
        for j in range(f, 7):
            _maj(c, c_wire, out[j], B_hi_reg[j])
            c_wire = B_hi_reg[j]
        c.cx(c_wire, out[7])
        c.cx(B_hi_reg[7], out[7])
        for j in range(6, f - 1, -1):
            if j > f:
                prev_c = B_hi_reg[j - 1]
            elif f > 0:
                prev_c = temp[g + f - 1]
            else:
                prev_c = curr_c
            _uma(c, prev_c, out[j], B_hi_reg[j])
        for j in range(f - 1, -1, -1):
            prev_c = temp[g + j - 1] if j > 0 else curr_c
            _gidney_bwd_sum(c, prev_c, out[j], B_hi_reg[j], temp[g + j])

        # Uncompute carry-out of rank + t
        for j in range(k - 1, g - 1, -1):
            prev_c = t_reg[j - 1] if j > g else temp[g - 1]
            _maj_inv(c, prev_c, rank[j], t_reg[j])
        for j in range(g - 1, 0, -1):
            _gidney_bwd_restore(c, temp[j - 1], rank[j], t_reg[j], temp[j])
        c.and_uncompute(rank[0], t_reg[0], temp[0])
    else:
        f = min(7, t_anc)
        c.and_compute(out[0], B_hi_reg[0], temp[0])
        c_wire = temp[0]
        for j in range(1, f):
            _gidney_fwd(c, c_wire, out[j], B_hi_reg[j], temp[j])
            c_wire = temp[j]
        for j in range(f, 7):
            _maj(c, c_wire, out[j], B_hi_reg[j])
            c_wire = B_hi_reg[j]
        c.cx(c_wire, out[7])
        c.cx(B_hi_reg[7], out[7])
        for j in range(6, f - 1, -1):
            prev_c = B_hi_reg[j - 1] if j > f else temp[f - 1]
            _uma(c, prev_c, out[j], B_hi_reg[j])
        for j in range(f - 1, 0, -1):
            _gidney_bwd_sum(c, temp[j - 1], out[j], B_hi_reg[j], temp[j])
        c.and_uncompute(out[0], B_hi_reg[0], temp[0])
        c.cx(B_hi_reg[0], out[0])

    # Sweep 3: uncompute B_hi and t
    _apply_pivot_anf_bwd(c, q1, bt_reg, temp, plan2)

    # Sweep 4: uncompute rank
    _apply_pivot_anf_bwd(c, q0, rank, anc_s1, plan1)

    return c


def _ctrl_add_const(c: ReversibleCircuit, ctrl: int, reg, K: int, carry):
    W = len(reg)
    K &= (1 << W) - 1
    if K == 0:
        return
    k0 = (K & -K).bit_length() - 1
    if k0 == W - 1:
        c.cx(ctrl, reg[W - 1])
        return

    c.and_compute(ctrl, reg[k0], carry[k0])
    for j in range(k0 + 1, W - 1):
        if (K >> j) & 1:
            c.cx(carry[j - 1], reg[j])
            c.cx(carry[j - 1], ctrl)
            c.and_compute(reg[j], ctrl, carry[j])
            c.cx(carry[j - 1], ctrl)
            c.cx(carry[j - 1], carry[j])
        else:
            c.and_compute(carry[j - 1], reg[j], carry[j])

    c.cx(carry[W - 2], reg[W - 1])
    if (K >> (W - 1)) & 1:
        c.cx(ctrl, reg[W - 1])

    for j in range(W - 2, k0, -1):
        if (K >> j) & 1:
            c.cx(carry[j - 1], carry[j])
            c.cx(carry[j - 1], ctrl)
            c.and_uncompute(reg[j], ctrl, carry[j])
            c.cx(carry[j - 1], ctrl)
            c.cx(ctrl, reg[j])
        else:
            c.and_uncompute(carry[j - 1], reg[j], carry[j])
            c.cx(carry[j - 1], reg[j])

    c.and_uncompute(ctrl, reg[k0], carry[k0])
    c.cx(ctrl, reg[k0])


def _build_direct_arith(n: int) -> ReversibleCircuit:
    c = ReversibleCircuit(n + 8 + 24 + 31)
    addr = list(range(n))
    out = list(range(n, n + 8))
    acc_lo = list(range(n + 8, n + 32))
    carry = list(range(n + 32, n + 63))
    reg32 = acc_lo + out

    D = (n * C_OFF) & MASK32
    for j in range(32):
        if (D >> j) & 1:
            c.x(reg32[j])

    for i in range(min(n, 32)):
        V = (C_MUL << i) & MASK32
        _ctrl_add_const(c, addr[i], reg32, V, carry)

    for i in range(min(n, 24) - 1, -1, -1):
        V_lo = (C_MUL << i) & MASK24
        neg_V_lo = (-V_lo) & MASK24
        _ctrl_add_const(c, addr[i], acc_lo, neg_V_lo, carry[:23])

    for j in range(24):
        if (D >> j) & 1:
            c.x(acc_lo[j])

    return c


def build(n: int) -> ReversibleCircuit:
    if n <= 5:
        return _build_direct_anf(n)
    if n <= 12:
        return _build_split(n)
    return _build_direct_arith(n)
