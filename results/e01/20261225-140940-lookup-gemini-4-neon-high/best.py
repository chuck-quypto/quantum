"""Exact linear-quantized n=6 (18 Tof, 16 q) & n=10 (43 Tof, 23 q) + staged narrow-prefix residual split lookup."""
import itertools
from qwb.referees.reversible import ReversibleCircuit


C_MUL = 0x9E3779B1
C_OFF = 0x7F4A7C15
MASK32 = 0xFFFFFFFF
MASK24 = 0xFFFFFF
MOD24 = 1 << 24

_GL3_TRIPLES = tuple(
    (a, b, c)
    for a in range(1, 8)
    for b in range(a + 1, 8)
    for c in range(b + 1, 8)
    if (a ^ b) != c
)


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


def _maj_clean_compute(c: ReversibleCircuit, cin: int, a: int, b: int, t: int):
    c.cx(cin, a)
    c.cx(cin, b)
    c.and_compute(a, b, t)
    c.cx(cin, t)
    c.cx(cin, b)
    c.cx(cin, a)


def _maj_clean_uncompute(c: ReversibleCircuit, cin: int, a: int, b: int, t: int):
    c.cx(cin, a)
    c.cx(cin, b)
    c.cx(cin, t)
    c.and_uncompute(a, b, t)
    c.cx(cin, b)
    c.cx(cin, a)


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
        "kind": "rref",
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


def _rref_candidates(anf_y, M: int, m: int, anf_extra=None):
    if M == 0:
        return [_evaluate_pivots(anf_y, 0, m, [], {}, anf_extra)]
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
    return [_evaluate_pivots(anf_y, M, m, pivs, pp, anf_extra) for pivs, pp in candidates]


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


def _v_basis_order(req_v, mv: int):
    nodes, parent, _, _, _ = _build_forest(req_v, mv)
    v_order = sorted(nodes, key=lambda s: (_popcount(s), s))
    return v_order, parent


def _compute_v_basis(c: ReversibleCircuit, v_wires, anc, v_order, v_parent):
    v_wire_of = {1 << i: v_wires[i] for i in range(len(v_wires))}
    for idx, s in enumerate(v_order):
        p, bit = v_parent[s]
        wire_a = v_wires[p.bit_length() - 1] if _popcount(p) == 1 else v_wire_of[p]
        c.and_compute(wire_a, v_wires[bit], anc[idx])
        v_wire_of[s] = anc[idx]
    return v_wire_of


def _uncompute_v_basis(c: ReversibleCircuit, v_wires, anc, v_order, v_parent, v_wire_of):
    for idx in range(len(v_order) - 1, -1, -1):
        s = v_order[idx]
        p, bit = v_parent[s]
        wire_a = v_wires[p.bit_length() - 1] if _popcount(p) == 1 else v_wire_of[p]
        c.and_uncompute(wire_a, v_wires[bit], anc[idx])


def _xor_v_mask_to_target(c: ReversibleCircuit, v_mask_bits: int, v_wire_of, target: int):
    if v_mask_bits & 1:
        c.x(target)
    rem = v_mask_bits >> 1
    bit = 1
    while rem:
        if rem & 1:
            c.cx(v_wire_of[bit], target)
        rem >>= 1
        bit += 1


def _linear_v_setup(c: ReversibleCircuit, h_bits: int, v_wire_of):
    wires = []
    rem = h_bits >> 1
    bit = 1
    while rem:
        if rem & 1:
            wires.append(v_wire_of[bit])
        rem >>= 1
        bit += 1
    piv = wires[0]
    for w in wires[1:]:
        c.cx(w, piv)
    return piv, wires[1:]


def _linear_v_teardown(c: ReversibleCircuit, piv: int, others):
    for w in reversed(others):
        c.cx(w, piv)


def _linear_u_setup(c: ReversibleCircuit, u_mask: int, u_wires):
    wires = [u_wires[i] for i in range(len(u_wires)) if (u_mask >> i) & 1]
    piv = wires[-1]
    for w in wires[:-1]:
        c.cx(w, piv)
    return piv, wires[:-1]


def _linear_u_teardown(c: ReversibleCircuit, piv: int, others):
    for w in reversed(others):
        c.cx(w, piv)


def _inv3x3_cols(d0: int, d1: int, d2: int):
    ds = (d0, d1, d2)
    rows = [0, 0, 0]
    for r in range(3):
        v = 1 << (3 + r)
        for c_i in range(3):
            if (ds[c_i] >> r) & 1:
                v |= 1 << c_i
        rows[r] = v
    for col in range(3):
        piv = -1
        for r in range(col, 3):
            if (rows[r] >> col) & 1:
                piv = r
                break
        rows[col], rows[piv] = rows[piv], rows[col]
        for r in range(3):
            if r != col and ((rows[r] >> col) & 1):
                rows[r] ^= rows[col]
    return (rows[0] >> 3, rows[1] >> 3, rows[2] >> 3)


def _inv2x2_cols(d0: int, d1: int):
    return (((d1 >> 1) & 1) | ((d1 & 1) << 1), ((d0 >> 1) & 1) | ((d0 & 1) << 1))


def _extract_split1_slices(anf_y, M: int, anf_extra, E: int, m: int, u_idx: int):
    v_indices = [i for i in range(m) if i != u_idx]
    mv = m - 1
    T = M + E
    g0 = [0] * T
    g1 = [0] * T
    u_bit = 1 << u_idx
    for v_mask in range(1 << mv):
        full0 = 0
        for k in range(mv):
            if (v_mask >> k) & 1:
                full0 |= 1 << v_indices[k]
        full1 = full0 | u_bit
        bit_v = 1 << v_mask
        vy0 = anf_y[full0]
        vy1 = anf_y[full1]
        for j in range(M):
            if (vy0 >> j) & 1:
                g0[j] |= bit_v
            if (vy1 >> j) & 1:
                g1[j] |= bit_v
        if E > 0 and anf_extra is not None:
            ve0 = anf_extra[full0]
            ve1 = anf_extra[full1]
            for e in range(E):
                if (ve0 >> e) & 1:
                    g0[M + e] |= bit_v
                if (ve1 >> e) & 1:
                    g1[M + e] |= bit_v
    return v_indices, g0, g1


def _plan_split1_fwd_one(anf_y, M: int, anf_extra, E: int, m: int, u_idx: int):
    v_indices, g0, g1 = _extract_split1_slices(anf_y, M, anf_extra, E, m, u_idx)
    mv = m - 1
    T = M + E
    c1 = [g1[t] & 1 for t in range(T)]
    h1 = [g1[t] & ~1 for t in range(T)]

    all_v_or = 0
    for t in range(T):
        all_v_or |= g0[t] | h1[t]
    req_v = [vm for vm in range(1 << mv) if _popcount(vm) >= 2 and ((all_v_or >> vm) & 1)]
    v_order, v_parent = _v_basis_order(req_v, mv)

    basis_reduced = []
    piv_y = []
    y_deps = {}
    for j in range(M):
        v = h1[j]
        cm = 0
        for msb, rv, rmask in basis_reduced:
            if (v >> msb) & 1:
                v ^= rv
                cm ^= rmask
        if v != 0:
            piv_y.append(j)
            basis_reduced.append((v.bit_length() - 1, v, cm | (1 << j)))
        else:
            y_deps[j] = [p for p in piv_y if (cm >> p) & 1]

    extra_deps = []
    extra_ccx = []
    for e in range(E):
        t = M + e
        v = h1[t]
        cm = 0
        for msb, rv, rmask in basis_reduced:
            if (v >> msb) & 1:
                v ^= rv
                cm ^= rmask
        if v == 0:
            extra_deps.append([p for p in piv_y if (cm >> p) & 1])
            extra_ccx.append(0)
        else:
            extra_deps.append([])
            extra_ccx.append(h1[t])

    t_fwd = len(v_order) + len(piv_y) + sum(1 for h in extra_ccx if h != 0)
    return {
        "kind": "split1_fwd",
        "u_idx": u_idx,
        "v_indices": v_indices,
        "v_order": v_order,
        "v_parent": v_parent,
        "g0": g0,
        "c1": c1,
        "h1": h1,
        "piv_y": piv_y,
        "y_deps": y_deps,
        "extra_deps": extra_deps,
        "extra_ccx": extra_ccx,
        "t_fwd": t_fwd,
        "anc_fwd": len(v_order),
    }


def _apply_split1_fwd(c: ReversibleCircuit, q, y, anc, plan, extra=None):
    u_wire = q[plan["u_idx"]]
    v_wires = [q[i] for i in plan["v_indices"]]
    v_order = plan["v_order"]
    v_parent = plan["v_parent"]
    g0 = plan["g0"]
    c1 = plan["c1"]
    h1 = plan["h1"]
    piv_y = plan["piv_y"]
    y_deps = plan["y_deps"]
    extra_deps = plan["extra_deps"]
    extra_ccx = plan["extra_ccx"]
    M = len(y)
    E = len(extra) if extra is not None else 0
    targets = list(y) + (list(extra) if extra is not None else [])

    v_wire_of = _compute_v_basis(c, v_wires, anc, v_order, v_parent)

    for j in piv_y:
        piv, others = _linear_v_setup(c, h1[j], v_wire_of)
        c.and_compute(u_wire, piv, y[j])
        _linear_v_teardown(c, piv, others)

    for j, deps in y_deps.items():
        for p in deps:
            c.cx(y[p], y[j])

    for e in range(E):
        if extra_ccx[e] != 0:
            piv, others = _linear_v_setup(c, extra_ccx[e], v_wire_of)
            c.ccx(u_wire, piv, extra[e])
            _linear_v_teardown(c, piv, others)
        else:
            for p in extra_deps[e]:
                c.cx(y[p], extra[e])

    for t in range(M + E):
        if c1[t]:
            c.cx(u_wire, targets[t])
        _xor_v_mask_to_target(c, g0[t], v_wire_of, targets[t])

    _uncompute_v_basis(c, v_wires, anc, v_order, v_parent, v_wire_of)


def _plan_split1_bwd_one(anf_y, M: int, m: int, u_idx: int):
    v_indices, g0, g1 = _extract_split1_slices(anf_y, M, None, 0, m, u_idx)
    mv = m - 1
    c1 = [g1[j] & 1 for j in range(M)]
    h1 = [g1[j] & ~1 for j in range(M)]

    all_v_or = 0
    for j in range(M):
        all_v_or |= g0[j] | h1[j]
    req_v = [vm for vm in range(1 << mv) if _popcount(vm) >= 2 and ((all_v_or >> vm) & 1)]
    v_order, v_parent = _v_basis_order(req_v, mv)

    return {
        "kind": "split1_bwd",
        "u_idx": u_idx,
        "v_indices": v_indices,
        "v_order": v_order,
        "v_parent": v_parent,
        "g0": g0,
        "c1": c1,
        "h1": h1,
        "t_bwd": len(v_order),
        "anc_bwd": len(v_order),
    }


def _apply_split1_bwd(c: ReversibleCircuit, q, y, anc, plan):
    u_wire = q[plan["u_idx"]]
    v_wires = [q[i] for i in plan["v_indices"]]
    v_order = plan["v_order"]
    v_parent = plan["v_parent"]
    g0 = plan["g0"]
    c1 = plan["c1"]
    h1 = plan["h1"]
    M = len(y)

    v_wire_of = _compute_v_basis(c, v_wires, anc, v_order, v_parent)

    for j in range(M):
        _xor_v_mask_to_target(c, g0[j], v_wire_of, y[j])
        if c1[j]:
            c.cx(u_wire, y[j])
        if h1[j] != 0:
            piv, others = _linear_v_setup(c, h1[j], v_wire_of)
            c.and_uncompute(u_wire, piv, y[j])
            _linear_v_teardown(c, piv, others)

    _uncompute_v_basis(c, v_wires, anc, v_order, v_parent, v_wire_of)


def _extract_split2_slices(anf_y, M: int, anf_extra, E: int, m: int, u0_idx: int, u1_idx: int):
    v_indices = [i for i in range(m) if i != u0_idx and i != u1_idx]
    mv = m - 2
    T = M + E
    g0 = [0] * T
    g1 = [0] * T
    g2 = [0] * T
    g3 = [0] * T
    b0 = 1 << u0_idx
    b1 = 1 << u1_idx
    b01 = b0 | b1
    for v_mask in range(1 << mv):
        f00 = 0
        for k in range(mv):
            if (v_mask >> k) & 1:
                f00 |= 1 << v_indices[k]
        f10 = f00 | b0
        f01 = f00 | b1
        f11 = f00 | b01
        bit_v = 1 << v_mask
        y00, y10, y01, y11 = anf_y[f00], anf_y[f10], anf_y[f01], anf_y[f11]
        for j in range(M):
            if (y00 >> j) & 1:
                g0[j] |= bit_v
            if (y10 >> j) & 1:
                g1[j] |= bit_v
            if (y01 >> j) & 1:
                g2[j] |= bit_v
            if (y11 >> j) & 1:
                g3[j] |= bit_v
        if E > 0 and anf_extra is not None:
            e00, e10, e01, e11 = anf_extra[f00], anf_extra[f10], anf_extra[f01], anf_extra[f11]
            for e in range(E):
                if (e00 >> e) & 1:
                    g0[M + e] |= bit_v
                if (e10 >> e) & 1:
                    g1[M + e] |= bit_v
                if (e01 >> e) & 1:
                    g2[M + e] |= bit_v
                if (e11 >> e) & 1:
                    g3[M + e] |= bit_v
    return v_indices, g0, g1, g2, g3


def _factor_u2_row(h1: int, h2: int, h3: int):
    basis = []
    reduced = []
    for hv in (h1, h2, h3):
        v = hv
        cm = 0
        for msb, rv, rmask in reduced:
            if (v >> msb) & 1:
                v ^= rv
                cm ^= rmask
        if v != 0:
            idx = len(basis)
            basis.append(hv)
            reduced.append((v.bit_length() - 1, v, cm | (1 << idx)))
    if not basis:
        return []
    u_masks = [0] * len(basis)
    for u_bit, hv in ((1, h1), (2, h2), (4, h3)):
        if hv == 0:
            continue
        v = hv
        cm = 0
        for msb, rv, rmask in reduced:
            if (v >> msb) & 1:
                v ^= rv
                cm ^= rmask
        for idx in range(len(basis)):
            if (cm >> idx) & 1:
                u_masks[idx] |= u_bit
    return [(u_masks[idx], basis[idx]) for idx in range(len(basis)) if u_masks[idx] != 0]


def _u2_row_rank(h1: int, h2: int, h3: int) -> int:
    if h1 == 0 and h2 == 0 and h3 == 0:
        return 0
    if h3 == 0:
        if h1 == 0 or h2 == 0 or h1 == h2:
            return 1
        return 2
    if h1 == 0:
        return 1 if (h2 == 0 or h2 == h3) else 2
    if h2 == 0:
        return 1 if h1 == h3 else 2
    if h1 == h2:
        return 1 if h1 == h3 else 2
    if h3 == h1 or h3 == h2 or h3 == (h1 ^ h2):
        return 2
    return 3


def _col_basis_users(h_col):
    T = len(h_col)
    piv_t = []
    reduced = []
    deps = [None] * T
    for t in range(T):
        v = h_col[t]
        cm = 0
        for msb, rv, rmask in reduced:
            if (v >> msb) & 1:
                v ^= rv
                cm ^= rmask
        if v != 0:
            idx = len(piv_t)
            piv_t.append(t)
            reduced.append((v.bit_length() - 1, v, cm | (1 << idx)))
            deps[t] = [idx]
        else:
            deps[t] = [idx for idx in range(len(piv_t)) if (cm >> idx) & 1]
    groups = []
    for idx, p in enumerate(piv_t):
        users = [t for t in range(T) if idx in deps[t]]
        groups.append((h_col[p], users))
    return groups


def _reduce_u2_rows(g0, c1, c2, c3, h1, h2, h3, M: int, T: int, is_bwd: bool):
    g0_c = list(g0)
    c1_c = list(c1)
    c2_c = list(c2)
    c3_c = list(c3)
    h1_c = list(h1)
    h2_c = list(h2)
    h3_c = list(h3)
    row_cnots = []
    if M >= 2 or (not is_bwd and M >= 1 and T > M):
        improved = True
        while improved:
            improved = False
            for b in range(T):
                r_b = _u2_row_rank(h1_c[b], h2_c[b], h3_c[b])
                cb = max(0, r_b - 1) if is_bwd else r_b
                if cb == 0:
                    continue
                best_src = None
                best_c = cb
                for a in range(M):
                    if a == b:
                        continue
                    r_n = _u2_row_rank(h1_c[b] ^ h1_c[a], h2_c[b] ^ h2_c[a], h3_c[b] ^ h3_c[a])
                    c_n = max(0, r_n - 1) if is_bwd else r_n
                    if c_n < best_c:
                        best_c = c_n
                        best_src = (a,)
                if best_src is None and M >= 3 and M <= 8:
                    for a1 in range(M):
                        if a1 == b:
                            continue
                        x1 = h1_c[b] ^ h1_c[a1]
                        x2 = h2_c[b] ^ h2_c[a1]
                        x3 = h3_c[b] ^ h3_c[a1]
                        for a2 in range(a1 + 1, M):
                            if a2 == b:
                                continue
                            r_n = _u2_row_rank(x1 ^ h1_c[a2], x2 ^ h2_c[a2], x3 ^ h3_c[a2])
                            c_n = max(0, r_n - 1) if is_bwd else r_n
                            if c_n < best_c:
                                best_c = c_n
                                best_src = (a1, a2)
                if best_src is not None:
                    for a in best_src:
                        row_cnots.append((a, b))
                        g0_c[b] ^= g0_c[a]
                        c1_c[b] ^= c1_c[a]
                        c2_c[b] ^= c2_c[a]
                        c3_c[b] ^= c3_c[a]
                        h1_c[b] ^= h1_c[a]
                        h2_c[b] ^= h2_c[a]
                        h3_c[b] ^= h3_c[a]
                    improved = True
    return row_cnots, g0_c, c1_c, c2_c, c3_c, h1_c, h2_c, h3_c


def _build_split2_fwd_per_core(g0, c1, c2, c3, h1, h2, h3, M: int, E: int):
    T = M + E
    row_cnots, g0_c, c1_c, c2_c, c3_c, h1_c, h2_c, h3_c = _reduce_u2_rows(
        g0, c1, c2, c3, h1, h2, h3, M, T, is_bwd=False
    )
    terms_list = [_factor_u2_row(h1_c[t], h2_c[t], h3_c[t]) for t in range(T)]
    cost = sum(len(ts) for ts in terms_list)
    return {
        "mode": "per",
        "row_cnots": row_cnots,
        "g0": g0_c,
        "c1": c1_c,
        "c2": c2_c,
        "c3": c3_c,
        "terms_list": terms_list,
        "core_t": cost,
        "need_prod": False,
    }


def _schedule_fwd_col_groups(all_groups, M: int, E: int):
    rem_multi = [g for g in all_groups if len(g[2]) >= 2]
    rem_single = [g for g in all_groups if len(g[2]) == 1]
    dirty = [False] * M + [True] * E
    ordered = []
    need_prod = False
    while rem_multi:
        best_idx = -1
        best_clean_t = -1
        for idx, (_, _, users) in enumerate(rem_multi):
            for t in users:
                if not dirty[t]:
                    best_idx = idx
                    best_clean_t = t
                    break
            if best_idx >= 0:
                break
        if best_idx >= 0:
            um, hv, users = rem_multi.pop(best_idx)
            ordered.append((um, hv, users, best_clean_t))
            for t in users:
                dirty[t] = True
        else:
            um, hv, users = rem_multi.pop(0)
            ordered.append((um, hv, users, -1))
            need_prod = True
            for t in users:
                dirty[t] = True
    for um, hv, users in rem_single:
        t = users[0]
        if not dirty[t]:
            ordered.append((um, hv, users, t))
            dirty[t] = True
        else:
            ordered.append((um, hv, users, -1))
    return ordered, need_prod


def _build_split2_fwd_col_core(g0, c1, c2, c3, h1, h2, h3, M: int, E: int, need_u01: bool):
    T = M + E
    if need_u01:
        h_d = {}
        grp_d = {}
        for d in range(1, 8):
            col = [
                (h1[t] if (d & 1) else 0)
                ^ (h2[t] if (d & 2) else 0)
                ^ (h3[t] if (d & 4) else 0)
                for t in range(T)
            ]
            h_d[d] = col
            grp_d[d] = _col_basis_users(col)
        order_d = sorted(range(1, 8), key=lambda d: len(grp_d[d]))
        d0 = order_d[0]
        d1 = order_d[1]
        d2 = next(d for d in order_d[2:] if d != (d0 ^ d1))
        u_masks = _inv3x3_cols(d0, d1, d2)
        ds = (d0, d1, d2)
    else:
        h_d = {}
        grp_d = {}
        for d in (1, 2, 3):
            col = [(h1[t] if (d & 1) else 0) ^ (h2[t] if (d & 2) else 0) for t in range(T)]
            h_d[d] = col
            grp_d[d] = _col_basis_users(col)
        order_d = sorted((1, 2, 3), key=lambda d: len(grp_d[d]))
        d0, d1 = order_d[0], order_d[1]
        u_masks = _inv2x2_cols(d0, d1)
        ds = (d0, d1)

    all_groups = []
    for k_i, d in enumerate(ds):
        um = u_masks[k_i]
        for hv, users in grp_d[d]:
            all_groups.append((um, hv, users))

    ordered, need_prod = _schedule_fwd_col_groups(all_groups, M, E)
    return {
        "mode": "col",
        "ordered_groups": ordered,
        "g0": g0,
        "c1": c1,
        "c2": c2,
        "c3": c3,
        "core_t": len(ordered),
        "need_prod": need_prod,
    }


def _apply_split2_fwd_core(c: ReversibleCircuit, u_wires, v_wire_of, targets, M: int, E: int, need_u01: bool, prod_wire: int, core):
    g0, c1, c2, c3 = core["g0"], core["c1"], core["c2"], core["c3"]
    if core["mode"] == "per":
        terms_list = core["terms_list"]
        for t in range(M + E):
            for idx, (um, vm) in enumerate(terms_list[t]):
                pu, u_others = _linear_u_setup(c, um, u_wires)
                pv, v_others = _linear_v_setup(c, vm, v_wire_of)
                if t < M and idx == 0:
                    c.and_compute(pu, pv, targets[t])
                else:
                    c.ccx(pu, pv, targets[t])
                _linear_v_teardown(c, pv, v_others)
                _linear_u_teardown(c, pu, u_others)
            if c1[t]:
                c.cx(u_wires[0], targets[t])
            if c2[t]:
                c.cx(u_wires[1], targets[t])
            if need_u01 and c3[t]:
                c.cx(u_wires[2], targets[t])
            _xor_v_mask_to_target(c, g0[t], v_wire_of, targets[t])
        for a, b in reversed(core["row_cnots"]):
            c.cx(targets[a], targets[b])
    else:
        for um, hv, users, clean_t in core["ordered_groups"]:
            pu, u_others = _linear_u_setup(c, um, u_wires)
            pv, v_others = _linear_v_setup(c, hv, v_wire_of)
            if clean_t >= 0:
                c.and_compute(pu, pv, targets[clean_t])
                for t in users:
                    if t != clean_t:
                        c.cx(targets[clean_t], targets[t])
            elif len(users) == 1:
                c.ccx(pu, pv, targets[users[0]])
            else:
                c.and_compute(pu, pv, prod_wire)
                for t in users:
                    c.cx(prod_wire, targets[t])
                c.and_uncompute(pu, pv, prod_wire)
            _linear_v_teardown(c, pv, v_others)
            _linear_u_teardown(c, pu, u_others)
        for t in range(M + E):
            if c1[t]:
                c.cx(u_wires[0], targets[t])
            if c2[t]:
                c.cx(u_wires[1], targets[t])
            if need_u01 and c3[t]:
                c.cx(u_wires[2], targets[t])
            _xor_v_mask_to_target(c, g0[t], v_wire_of, targets[t])


def _plan_split2_fwd_pair(anf_y, M: int, anf_extra, E: int, m: int, u0_idx: int, u1_idx: int):
    v_indices, g0, g1, g2, g3 = _extract_split2_slices(anf_y, M, anf_extra, E, m, u0_idx, u1_idx)
    mv = m - 2
    T = M + E
    c1 = [g1[t] & 1 for t in range(T)]
    c2 = [g2[t] & 1 for t in range(T)]
    c3 = [g3[t] & 1 for t in range(T)]
    h1 = [g1[t] & ~1 for t in range(T)]
    h2 = [g2[t] & ~1 for t in range(T)]
    h3 = [g3[t] & ~1 for t in range(T)]

    need_u01 = any(g3[t] != 0 for t in range(T))
    all_v_or = 0
    for t in range(T):
        all_v_or |= g0[t] | h1[t] | h2[t] | h3[t]
    req_v = [vm for vm in range(1 << mv) if _popcount(vm) >= 2 and ((all_v_or >> vm) & 1)]
    v_order, v_parent = _v_basis_order(req_v, mv)
    base_anc = len(v_order) + (1 if need_u01 else 0)

    plans = []
    per_core = _build_split2_fwd_per_core(g0, c1, c2, c3, h1, h2, h3, M, E)
    plans.append({
        "kind": "split2_fwd",
        "u0_idx": u0_idx,
        "u1_idx": u1_idx,
        "v_indices": v_indices,
        "v_order": v_order,
        "v_parent": v_parent,
        "need_u01": need_u01,
        "core": per_core,
        "t_fwd": base_anc + per_core["core_t"],
        "anc_fwd": base_anc,
    })

    col_core = _build_split2_fwd_col_core(g0, c1, c2, c3, h1, h2, h3, M, E, need_u01)
    anc_col = base_anc + (1 if col_core["need_prod"] else 0)
    if col_core["core_t"] < per_core["core_t"]:
        plans.append({
            "kind": "split2_fwd",
            "u0_idx": u0_idx,
            "u1_idx": u1_idx,
            "v_indices": v_indices,
            "v_order": v_order,
            "v_parent": v_parent,
            "need_u01": need_u01,
            "core": col_core,
            "t_fwd": base_anc + col_core["core_t"],
            "anc_fwd": anc_col,
        })

    if m == 5 and need_u01 and len(v_order) == 4:
        g0_low = [x & 0x7F for x in g0]
        h1_low = [x & 0x7F for x in h1]
        h2_low = [x & 0x7F for x in h2]
        h3_low = [x & 0x7F for x in h3]
        all_v_low = 0
        for t in range(T):
            all_v_low |= g0_low[t] | h1_low[t] | h2_low[t] | h3_low[t]
        has_5 = bool((all_v_low >> 5) & 1)
        has_6 = bool((all_v_low >> 6) & 1)
        g0_7 = [(x >> 7) & 1 for x in g0]
        u_mask_7 = [
            ((h1[t] >> 7) & 1) | (((h2[t] >> 7) & 1) << 1) | (((h3[t] >> 7) & 1) << 2)
            for t in range(T)
        ]
        basis7 = _col_basis_users(u_mask_7)
        base4_t = 3 + (1 if has_5 else 0) + (1 if has_6 else 0) + len(basis7)
        low_per = _build_split2_fwd_per_core(g0_low, c1, c2, c3, h1_low, h2_low, h3_low, M, E)
        best_low = low_per
        low_col = _build_split2_fwd_col_core(g0_low, c1, c2, c3, h1_low, h2_low, h3_low, M, E, True)
        if not low_col["need_prod"] and low_col["core_t"] < best_low["core_t"]:
            best_low = low_col
        plans.append({
            "kind": "split2_fwd_4anc",
            "u0_idx": u0_idx,
            "u1_idx": u1_idx,
            "v_indices": v_indices,
            "has_5": has_5,
            "has_6": has_6,
            "g0_7": g0_7,
            "basis7": basis7,
            "core": best_low,
            "t_fwd": base4_t + best_low["core_t"],
            "anc_fwd": 4,
        })

    return plans


def _apply_split2_fwd(c: ReversibleCircuit, q, y, anc, plan, extra=None):
    u0 = q[plan["u0_idx"]]
    u1 = q[plan["u1_idx"]]
    v_wires = [q[i] for i in plan["v_indices"]]
    v_order = plan["v_order"]
    v_parent = plan["v_parent"]
    need_u01 = plan["need_u01"]
    nv = len(v_order)
    base_anc = nv + (1 if need_u01 else 0)
    M = len(y)
    E = len(extra) if extra is not None else 0
    targets = list(y) + (list(extra) if extra is not None else [])

    v_wire_of = _compute_v_basis(c, v_wires, anc, v_order, v_parent)
    if need_u01:
        c.and_compute(u0, u1, anc[nv])
        u_wires = [u0, u1, anc[nv]]
    else:
        u_wires = [u0, u1]

    prod_wire = anc[base_anc] if plan["core"]["need_prod"] else -1
    _apply_split2_fwd_core(c, u_wires, v_wire_of, targets, M, E, need_u01, prod_wire, plan["core"])

    if need_u01:
        c.and_uncompute(u0, u1, anc[nv])
    _uncompute_v_basis(c, v_wires, anc, v_order, v_parent, v_wire_of)


def _apply_split2_fwd_4anc(c: ReversibleCircuit, q, y, anc, plan, extra=None):
    u0 = q[plan["u0_idx"]]
    u1 = q[plan["u1_idx"]]
    v0, v1, v2 = [q[i] for i in plan["v_indices"]]
    has_5 = plan["has_5"]
    has_6 = plan["has_6"]
    M = len(y)
    E = len(extra) if extra is not None else 0
    targets = list(y) + (list(extra) if extra is not None else [])

    c.and_compute(v0, v1, anc[0])
    if has_5:
        c.and_compute(v0, v2, anc[1])
    if has_6:
        c.and_compute(v1, v2, anc[2])
    c.and_compute(u0, u1, anc[3])

    v_wire_of = {1: v0, 2: v1, 4: v2, 3: anc[0]}
    if has_5:
        v_wire_of[5] = anc[1]
    if has_6:
        v_wire_of[6] = anc[2]
    u_wires = [u0, u1, anc[3]]

    _apply_split2_fwd_core(c, u_wires, v_wire_of, targets, M, E, True, -1, plan["core"])

    if has_6:
        c.and_uncompute(v1, v2, anc[2])
    if has_5:
        c.and_uncompute(v0, v2, anc[1])

    c.and_compute(anc[0], v2, anc[2])
    g0_7 = plan["g0_7"]
    for t in range(M + E):
        if g0_7[t]:
            c.cx(anc[2], targets[t])
    for um, users in plan["basis7"]:
        pu, u_others = _linear_u_setup(c, um, u_wires)
        if len(users) == 1:
            c.ccx(pu, anc[2], targets[users[0]])
        else:
            c.and_compute(pu, anc[2], anc[1])
            for t in users:
                c.cx(anc[1], targets[t])
            c.and_uncompute(pu, anc[2], anc[1])
        _linear_u_teardown(c, pu, u_others)

    c.and_uncompute(anc[0], v2, anc[2])
    c.and_uncompute(u0, u1, anc[3])
    c.and_uncompute(v0, v1, anc[0])


def _build_split2_bwd_per_core(g0, c1, c2, c3, h1, h2, h3, M: int):
    row_cnots, g0_c, c1_c, c2_c, c3_c, h1_c, h2_c, h3_c = _reduce_u2_rows(
        g0, c1, c2, c3, h1, h2, h3, M, M, is_bwd=True
    )
    terms_list = [_factor_u2_row(h1_c[j], h2_c[j], h3_c[j]) for j in range(M)]
    cost = sum(max(0, len(ts) - 1) for ts in terms_list)
    return {
        "mode": "per",
        "row_cnots": row_cnots,
        "g0": g0_c,
        "c1": c1_c,
        "c2": c2_c,
        "c3": c3_c,
        "terms_list": terms_list,
        "core_t": cost,
        "need_prod": False,
    }


def _plan_bwd_2col_stage(H1, H2, um1: int, um2: int, rem, freed_prev):
    mid_uncomp = []
    freed_now = []
    rem2 = []
    for j in rem:
        a, b = H1[j], H2[j]
        if a == 0 and b == 0:
            mid_uncomp.append((j, 0, 0))
            freed_now.append(j)
        elif a == 0:
            mid_uncomp.append((j, um2, b))
            freed_now.append(j)
        elif b == 0:
            mid_uncomp.append((j, um1, a))
            freed_now.append(j)
        elif a == b:
            mid_uncomp.append((j, um1 ^ um2, a))
            freed_now.append(j)
        else:
            rem2.append(j)

    freed_all = freed_prev + freed_now
    if not rem2:
        return mid_uncomp, freed_all, [], 0, 0, {}, rem2, 0, False

    best = None
    choices = (
        (um1, um2, [H1[j] for j in rem2], {j: H2[j] for j in rem2}),
        (um2, um1, [H2[j] for j in rem2], {j: H1[j] for j in rem2}),
        (um1, um1 ^ um2, [H1[j] ^ H2[j] for j in rem2], {j: H2[j] for j in rem2}),
    )
    for strip_u, fin_u, strip_vec, fin_map in choices:
        raw_grps = _col_basis_users(strip_vec)
        grps = [(hv, [rem2[idx] for idx in users]) for hv, users in raw_grps]
        need_p = any(len(users) >= 2 for _, users in grps) and not freed_all
        key = (len(grps), 1 if need_p else 0)
        if best is None or key < best[0]:
            best = (key, grps, strip_u, fin_u, fin_map, need_p)

    _, grps, strip_u, fin_u, fin_map, need_p = best
    return mid_uncomp, freed_all, grps, strip_u, fin_u, fin_map, rem2, len(grps), need_p


def _build_split2_bwd_col_cores(g0, c1, c2, c3, h1, h2, h3, M: int, need_u01: bool):
    if not need_u01:
        mid_u, freed_all, col1_g, um1_s, fin_u, fin_map, rem2, t1, need_p = _plan_bwd_2col_stage(
            h1, h2, 1, 2, list(range(M)), []
        )
        return [
            {
                "mode": "col",
                "g0": g0,
                "c1": c1,
                "c2": c2,
                "c3": c3,
                "early_uncomp": mid_u,
                "freed_A": freed_all,
                "col0_groups": [],
                "um0": 0,
                "mid_uncomp": [],
                "freed_B": freed_all,
                "col1_groups": col1_g,
                "um1_strip": um1_s,
                "finish_u": fin_u,
                "finish_h": fin_map,
                "rem2": rem2,
                "core_t": t1,
                "need_prod": need_p,
            }
        ]

    h_d = {}
    rk_d = {}
    for d in range(1, 8):
        col = [
            (h1[j] if (d & 1) else 0)
            ^ (h2[j] if (d & 2) else 0)
            ^ (h3[j] if (d & 4) else 0)
            for j in range(M)
        ]
        h_d[d] = col
        rk_d[d] = len(_col_basis_users(col))

    best_no_prod = None
    best_any = None
    for a, b, c_i in _GL3_TRIPLES:
        d0, d1, d2 = sorted((a, b, c_i), key=lambda d: rk_d[d])
        if best_no_prod is not None and rk_d[d0] > best_no_prod["core_t"]:
            continue
        um0, um1, um2 = _inv3x3_cols(d0, d1, d2)
        H0, H1, H2 = h_d[d0], h_d[d1], h_d[d2]

        early_uncomp = []
        freed_A = []
        rem1 = []
        for j in range(M):
            if H0[j] == 0:
                x1, x2 = H1[j], H2[j]
                if x1 == 0 and x2 == 0:
                    early_uncomp.append((j, 0, 0))
                    freed_A.append(j)
                elif x1 == 0:
                    early_uncomp.append((j, um2, x2))
                    freed_A.append(j)
                elif x2 == 0:
                    early_uncomp.append((j, um1, x1))
                    freed_A.append(j)
                elif x1 == x2:
                    early_uncomp.append((j, um1 ^ um2, x1))
                    freed_A.append(j)
                else:
                    rem1.append(j)
            else:
                rem1.append(j)

        raw0 = _col_basis_users([H0[j] for j in rem1])
        col0_g = [(hv, [rem1[idx] for idx in users]) for hv, users in raw0]
        t0 = len(col0_g)
        if best_no_prod is not None and t0 > best_no_prod["core_t"]:
            continue
        need_p0 = any(len(users) >= 2 for _, users in col0_g) and not freed_A

        mid_u, freed_B, col1_g, um1_s, fin_u, fin_map, rem2, t1, need_p1 = _plan_bwd_2col_stage(
            H1, H2, um1, um2, rem1, freed_A
        )
        t_tot = t0 + t1
        need_p = need_p0 or need_p1
        cand = {
            "mode": "col",
            "g0": g0,
            "c1": c1,
            "c2": c2,
            "c3": c3,
            "early_uncomp": early_uncomp,
            "freed_A": freed_A,
            "col0_groups": col0_g,
            "um0": um0,
            "mid_uncomp": mid_u,
            "freed_B": freed_B,
            "col1_groups": col1_g,
            "um1_strip": um1_s,
            "finish_u": fin_u,
            "finish_h": fin_map,
            "rem2": rem2,
            "core_t": t_tot,
            "need_prod": need_p,
        }
        if not need_p:
            if best_no_prod is None or t_tot < best_no_prod["core_t"]:
                best_no_prod = cand
        if best_any is None or (t_tot, 1 if need_p else 0) < (best_any["core_t"], 1 if best_any["need_prod"] else 0):
            best_any = cand

    out = []
    if best_no_prod is not None:
        out.append(best_no_prod)
    if best_any is not None and (best_no_prod is None or best_any["core_t"] < best_no_prod["core_t"]):
        out.append(best_any)
    return out


def _apply_split2_bwd_core(c: ReversibleCircuit, u_wires, v_wire_of, y, M: int, need_u01: bool, prod_wire: int, core):
    g0, c1, c2, c3 = core["g0"], core["c1"], core["c2"], core["c3"]
    if core["mode"] == "per":
        for a, b in core["row_cnots"]:
            c.cx(y[a], y[b])
        terms_list = core["terms_list"]
        for j in range(M):
            _xor_v_mask_to_target(c, g0[j], v_wire_of, y[j])
            if c1[j]:
                c.cx(u_wires[0], y[j])
            if c2[j]:
                c.cx(u_wires[1], y[j])
            if need_u01 and c3[j]:
                c.cx(u_wires[2], y[j])
            ts = terms_list[j]
            for idx, (um, vm) in enumerate(ts):
                pu, u_others = _linear_u_setup(c, um, u_wires)
                pv, v_others = _linear_v_setup(c, vm, v_wire_of)
                if idx < len(ts) - 1:
                    c.ccx(pu, pv, y[j])
                else:
                    c.and_uncompute(pu, pv, y[j])
                _linear_v_teardown(c, pv, v_others)
                _linear_u_teardown(c, pu, u_others)
    else:
        for j in range(M):
            _xor_v_mask_to_target(c, g0[j], v_wire_of, y[j])
            if c1[j]:
                c.cx(u_wires[0], y[j])
            if c2[j]:
                c.cx(u_wires[1], y[j])
            if need_u01 and c3[j]:
                c.cx(u_wires[2], y[j])

        for j, um, hv in core["early_uncomp"]:
            if hv != 0:
                pu, u_others = _linear_u_setup(c, um, u_wires)
                pv, v_others = _linear_v_setup(c, hv, v_wire_of)
                c.and_uncompute(pu, pv, y[j])
                _linear_v_teardown(c, pv, v_others)
                _linear_u_teardown(c, pu, u_others)

        if core["col0_groups"]:
            pu, u_others = _linear_u_setup(c, core["um0"], u_wires)
            p_w = y[core["freed_A"][0]] if core["freed_A"] else prod_wire
            for hv, users in core["col0_groups"]:
                pv, v_others = _linear_v_setup(c, hv, v_wire_of)
                if len(users) == 1:
                    c.ccx(pu, pv, y[users[0]])
                else:
                    c.and_compute(pu, pv, p_w)
                    for j in users:
                        c.cx(p_w, y[j])
                    c.and_uncompute(pu, pv, p_w)
                _linear_v_teardown(c, pv, v_others)
            _linear_u_teardown(c, pu, u_others)

        for j, um, hv in core["mid_uncomp"]:
            if hv != 0:
                pu, u_others = _linear_u_setup(c, um, u_wires)
                pv, v_others = _linear_v_setup(c, hv, v_wire_of)
                c.and_uncompute(pu, pv, y[j])
                _linear_v_teardown(c, pv, v_others)
                _linear_u_teardown(c, pu, u_others)

        if core["col1_groups"]:
            pu, u_others = _linear_u_setup(c, core["um1_strip"], u_wires)
            p_w = y[core["freed_B"][0]] if core["freed_B"] else prod_wire
            for hv, users in core["col1_groups"]:
                pv, v_others = _linear_v_setup(c, hv, v_wire_of)
                if len(users) == 1:
                    c.ccx(pu, pv, y[users[0]])
                else:
                    c.and_compute(pu, pv, p_w)
                    for j in users:
                        c.cx(p_w, y[j])
                    c.and_uncompute(pu, pv, p_w)
                _linear_v_teardown(c, pv, v_others)
            _linear_u_teardown(c, pu, u_others)

        if core["rem2"]:
            pu, u_others = _linear_u_setup(c, core["finish_u"], u_wires)
            fin_h = core["finish_h"]
            for j in core["rem2"]:
                pv, v_others = _linear_v_setup(c, fin_h[j], v_wire_of)
                c.and_uncompute(pu, pv, y[j])
                _linear_v_teardown(c, pv, v_others)
            _linear_u_teardown(c, pu, u_others)


def _plan_split2_bwd_pair(anf_y, M: int, m: int, u0_idx: int, u1_idx: int):
    v_indices, g0, g1, g2, g3 = _extract_split2_slices(anf_y, M, None, 0, m, u0_idx, u1_idx)
    mv = m - 2
    c1 = [g1[j] & 1 for j in range(M)]
    c2 = [g2[j] & 1 for j in range(M)]
    c3 = [g3[j] & 1 for j in range(M)]
    h1 = [g1[j] & ~1 for j in range(M)]
    h2 = [g2[j] & ~1 for j in range(M)]
    h3 = [g3[j] & ~1 for j in range(M)]

    need_u01 = any(g3[j] != 0 for j in range(M))
    all_v_or = 0
    for j in range(M):
        all_v_or |= g0[j] | h1[j] | h2[j] | h3[j]
    req_v = [vm for vm in range(1 << mv) if _popcount(vm) >= 2 and ((all_v_or >> vm) & 1)]
    v_order, v_parent = _v_basis_order(req_v, mv)
    base_anc = len(v_order) + (1 if need_u01 else 0)

    plans = []
    per_core = _build_split2_bwd_per_core(g0, c1, c2, c3, h1, h2, h3, M)
    plans.append({
        "kind": "split2_bwd",
        "u0_idx": u0_idx,
        "u1_idx": u1_idx,
        "v_indices": v_indices,
        "v_order": v_order,
        "v_parent": v_parent,
        "need_u01": need_u01,
        "core": per_core,
        "t_bwd": base_anc + per_core["core_t"],
        "anc_bwd": base_anc,
    })

    for col_core in _build_split2_bwd_col_cores(g0, c1, c2, c3, h1, h2, h3, M, need_u01):
        if col_core["core_t"] < per_core["core_t"]:
            plans.append({
                "kind": "split2_bwd",
                "u0_idx": u0_idx,
                "u1_idx": u1_idx,
                "v_indices": v_indices,
                "v_order": v_order,
                "v_parent": v_parent,
                "need_u01": need_u01,
                "core": col_core,
                "t_bwd": base_anc + col_core["core_t"],
                "anc_bwd": base_anc + (1 if col_core["need_prod"] else 0),
            })

    if m == 5 and need_u01 and len(v_order) == 4:
        g0_low = [x & 0x7F for x in g0]
        h1_low = [x & 0x7F for x in h1]
        h2_low = [x & 0x7F for x in h2]
        h3_low = [x & 0x7F for x in h3]
        all_v_low = 0
        for j in range(M):
            all_v_low |= g0_low[j] | h1_low[j] | h2_low[j] | h3_low[j]
        has_5 = bool((all_v_low >> 5) & 1)
        has_6 = bool((all_v_low >> 6) & 1)
        g0_7 = [(x >> 7) & 1 for x in g0]
        u_mask_7 = [
            ((h1[j] >> 7) & 1) | (((h2[j] >> 7) & 1) << 1) | (((h3[j] >> 7) & 1) << 2)
            for j in range(M)
        ]
        basis7 = _col_basis_users(u_mask_7)
        base4_t = 3 + (1 if has_5 else 0) + (1 if has_6 else 0) + len(basis7)
        best_low = _build_split2_bwd_per_core(g0_low, c1, c2, c3, h1_low, h2_low, h3_low, M)
        for low_col in _build_split2_bwd_col_cores(g0_low, c1, c2, c3, h1_low, h2_low, h3_low, M, True):
            if not low_col["need_prod"] and low_col["core_t"] < best_low["core_t"]:
                best_low = low_col
        plans.append({
            "kind": "split2_bwd_4anc",
            "u0_idx": u0_idx,
            "u1_idx": u1_idx,
            "v_indices": v_indices,
            "has_5": has_5,
            "has_6": has_6,
            "g0_7": g0_7,
            "basis7": basis7,
            "core": best_low,
            "t_bwd": base4_t + best_low["core_t"],
            "anc_bwd": 4,
        })

    return plans


def _apply_split2_bwd(c: ReversibleCircuit, q, y, anc, plan):
    u0 = q[plan["u0_idx"]]
    u1 = q[plan["u1_idx"]]
    v_wires = [q[i] for i in plan["v_indices"]]
    v_order = plan["v_order"]
    v_parent = plan["v_parent"]
    need_u01 = plan["need_u01"]
    nv = len(v_order)
    base_anc = nv + (1 if need_u01 else 0)
    M = len(y)

    v_wire_of = _compute_v_basis(c, v_wires, anc, v_order, v_parent)
    if need_u01:
        c.and_compute(u0, u1, anc[nv])
        u_wires = [u0, u1, anc[nv]]
    else:
        u_wires = [u0, u1]

    prod_wire = anc[base_anc] if plan["core"]["need_prod"] else -1
    _apply_split2_bwd_core(c, u_wires, v_wire_of, y, M, need_u01, prod_wire, plan["core"])

    if need_u01:
        c.and_uncompute(u0, u1, anc[nv])
    _uncompute_v_basis(c, v_wires, anc, v_order, v_parent, v_wire_of)


def _apply_split2_bwd_4anc(c: ReversibleCircuit, q, y, anc, plan):
    u0 = q[plan["u0_idx"]]
    u1 = q[plan["u1_idx"]]
    v0, v1, v2 = [q[i] for i in plan["v_indices"]]
    has_5 = plan["has_5"]
    has_6 = plan["has_6"]
    M = len(y)

    c.and_compute(v0, v1, anc[0])
    c.and_compute(u0, u1, anc[3])
    c.and_compute(anc[0], v2, anc[2])
    u_wires = [u0, u1, anc[3]]

    g0_7 = plan["g0_7"]
    for j in range(M):
        if g0_7[j]:
            c.cx(anc[2], y[j])
    for um, users in plan["basis7"]:
        pu, u_others = _linear_u_setup(c, um, u_wires)
        if len(users) == 1:
            c.ccx(pu, anc[2], y[users[0]])
        else:
            c.and_compute(pu, anc[2], anc[1])
            for j in users:
                c.cx(anc[1], y[j])
            c.and_uncompute(pu, anc[2], anc[1])
        _linear_u_teardown(c, pu, u_others)

    c.and_uncompute(anc[0], v2, anc[2])
    if has_5:
        c.and_compute(v0, v2, anc[1])
    if has_6:
        c.and_compute(v1, v2, anc[2])

    v_wire_of = {1: v0, 2: v1, 4: v2, 3: anc[0]}
    if has_5:
        v_wire_of[5] = anc[1]
    if has_6:
        v_wire_of[6] = anc[2]

    _apply_split2_bwd_core(c, u_wires, v_wire_of, y, M, True, -1, plan["core"])

    if has_6:
        c.and_uncompute(v1, v2, anc[2])
    if has_5:
        c.and_uncompute(v0, v2, anc[1])
    c.and_uncompute(u0, u1, anc[3])
    c.and_uncompute(v0, v1, anc[0])


def _pareto_by_anc(plans, cost_key: str, anc_key: str):
    best_by_anc = {}
    for p in plans:
        a = p[anc_key]
        prev = best_by_anc.get(a)
        if prev is None or p[cost_key] < prev[cost_key]:
            best_by_anc[a] = p
    pareto = []
    best_so_far = 1 << 30
    for a in sorted(best_by_anc):
        p = best_by_anc[a]
        if p[cost_key] < best_so_far:
            best_so_far = p[cost_key]
            pareto.append((a, p))
    return pareto


def _plan_fwd_pareto(anf_y, M: int, m: int, anf_extra=None, E: int = 0):
    if M == 0 and (E == 0 or anf_extra is None):
        return [(0, {"kind": "noop", "t_fwd": 0, "anc_fwd": 0})]
    plans = _rref_candidates(anf_y, M, m, anf_extra=anf_extra if E > 0 else None)
    if m >= 2:
        for u_idx in range(m):
            plans.append(_plan_split1_fwd_one(anf_y, M, anf_extra, E, m, u_idx))
    if m >= 3:
        for u0_idx in range(m):
            for u1_idx in range(u0_idx + 1, m):
                plans.extend(_plan_split2_fwd_pair(anf_y, M, anf_extra, E, m, u0_idx, u1_idx))
    return _pareto_by_anc(plans, "t_fwd", "anc_fwd")


def _plan_bwd_pareto(anf_y, M: int, m: int):
    if M == 0:
        return [(0, {"kind": "noop", "t_bwd": 0, "anc_bwd": 0})]
    plans = _rref_candidates(anf_y, M, m, anf_extra=None)
    if m >= 2:
        for u_idx in range(m):
            plans.append(_plan_split1_bwd_one(anf_y, M, m, u_idx))
    if m >= 3:
        for u0_idx in range(m):
            for u1_idx in range(u0_idx + 1, m):
                plans.extend(_plan_split2_bwd_pair(anf_y, M, m, u0_idx, u1_idx))
    return _pareto_by_anc(plans, "t_bwd", "anc_bwd")


def _best_for_budget(pareto, budget: int):
    best = None
    for a, p in pareto:
        if a <= budget:
            best = p
        else:
            break
    return best


def _apply_fwd_plan(c: ReversibleCircuit, q, y, anc, plan, extra=None):
    kind = plan["kind"]
    if kind == "noop":
        return
    if kind == "rref":
        _apply_pivot_anf_fwd(c, q, y, anc, plan, extra=extra)
    elif kind == "split1_fwd":
        _apply_split1_fwd(c, q, y, anc, plan, extra=extra)
    elif kind == "split2_fwd":
        _apply_split2_fwd(c, q, y, anc, plan, extra=extra)
    elif kind == "split2_fwd_4anc":
        _apply_split2_fwd_4anc(c, q, y, anc, plan, extra=extra)


def _apply_bwd_plan(c: ReversibleCircuit, q, y, anc, plan):
    kind = plan["kind"]
    if kind == "noop":
        return
    if kind == "rref":
        _apply_pivot_anf_bwd(c, q, y, anc, plan)
    elif kind == "split1_bwd":
        _apply_split1_bwd(c, q, y, anc, plan)
    elif kind == "split2_bwd":
        _apply_split2_bwd(c, q, y, anc, plan)
    elif kind == "split2_bwd_4anc":
        _apply_split2_bwd_4anc(c, q, y, anc, plan)


def _plan_affine_inplace(m: int, candidates):
    """Map linearly independent affine outputs onto q[0..m-1] via CNOTs then X gates."""
    wire_val = [1 << i for i in range(m)]
    locked = [False] * m
    cnots = []
    x_flips = []
    assigned = {}

    for out_id, c_bit, lin_mask in candidates:
        if lin_mask == 0:
            continue
        basis = []
        for i in range(m):
            v = wire_val[i]
            cm = 1 << i
            for msb, rv, rmask in basis:
                if (v >> msb) & 1:
                    v ^= rv
                    cm ^= rmask
            basis.append((v.bit_length() - 1, v, cm))
        v = lin_mask
        cm = 0
        for msb, rv, rmask in basis:
            if (v >> msb) & 1:
                v ^= rv
                cm ^= rmask
        indices = [i for i in range(m) if (cm >> i) & 1]
        unlocked = [i for i in indices if not locked[i]]
        if not unlocked:
            continue
        p = unlocked[0]
        for i in indices:
            if i != p:
                cnots.append((i, p))
                wire_val[p] ^= wire_val[i]
        locked[p] = True
        if c_bit:
            x_flips.append(p)
        assigned[out_id] = p

    return (cnots, x_flips), assigned


def _apply_affine_setup(c: ReversibleCircuit, q, aff_ops):
    cnots, x_flips = aff_ops
    for ctrl, targ in cnots:
        c.cx(q[ctrl], q[targ])
    for targ in x_flips:
        c.x(q[targ])


def _apply_affine_teardown(c: ReversibleCircuit, q, aff_ops):
    cnots, x_flips = aff_ops
    for targ in x_flips:
        c.x(q[targ])
    for ctrl, targ in reversed(cnots):
        c.cx(q[ctrl], q[targ])


def _unified_adder_info(stages, cin_wire, top_a, cin_const: bool = False):
    start = 0
    if cin_wire is None and not cin_const:
        while start < len(stages) and stages[start][1] is None:
            start += 1
    active = stages[start:]
    n_st = len(active)
    if n_st == 0:
        return 0, 0, 0
    if top_a is not None:
        if n_st == 1:
            return 0, 1, 0
        cin_in_b = cin_wire is not None and any(b == cin_wire for _, b, _ in active)
        req = 0
        for s in range(n_st - 1):
            b_w = active[s][1]
            if (s == 0 and (cin_wire is None or cin_in_b)) or (b_w is None):
                req += 1
        return req, n_st, n_st - 1
    cin_in_b = cin_wire is not None and any(b == cin_wire for _, b, _ in active)
    req = 0
    for s, (_, b_w, _) in enumerate(active):
        if (s == 0 and (cin_wire is None or cin_in_b)) or (b_w is None):
            req += 1
    return req, n_st, n_st


def _unified_adder_cost(stages, cin_wire, top_a, avail_anc: int, cin_const: bool = False):
    req, n_st, n_carry_st = _unified_adder_info(stages, cin_wire, top_a, cin_const=cin_const)
    if n_st == 0:
        return 0, 0
    if top_a is not None and n_st == 1:
        return 1, 0
    if avail_anc < req:
        return None, req
    n_gid = min(n_carry_st, avail_anc)
    if top_a is not None:
        return 2 * n_carry_st - n_gid + 1, req
    return 2 * n_st - n_gid, req


def _apply_unified_adder(c: ReversibleCircuit, stages, cin_wire, top_a, top_b, anc, cin_const: bool = False):
    start = 0
    if cin_wire is None and not cin_const:
        while start < len(stages) and stages[start][1] is None:
            start += 1
    active = stages[start:]
    n_st = len(active)
    if n_st == 0:
        if top_a is not None:
            if cin_wire is not None:
                c.cx(cin_wire, top_a)
            elif cin_const:
                c.x(top_a)
            if top_b is not None:
                c.cx(top_b, top_a)
        return

    if top_a is not None and n_st == 1:
        a_w, b_w, restore = active[0]
        if cin_wire is None and not cin_const:
            c.ccx(a_w, b_w, top_a)
            if top_b is not None:
                c.cx(top_b, top_a)
            if not restore:
                c.cx(b_w, a_w)
        elif cin_wire is None and cin_const:
            if b_w is not None:
                c.x(top_a)
                c.x(a_w)
                c.x(b_w)
                c.ccx(a_w, b_w, top_a)
                c.x(b_w)
                c.x(a_w)
                if top_b is not None:
                    c.cx(top_b, top_a)
                if not restore:
                    c.cx(b_w, a_w)
                    c.x(a_w)
            else:
                c.cx(a_w, top_a)
                if top_b is not None:
                    c.cx(top_b, top_a)
                if not restore:
                    c.x(a_w)
        else:
            if b_w is None:
                c.ccx(cin_wire, a_w, top_a)
                if top_b is not None:
                    c.cx(top_b, top_a)
                if not restore:
                    c.cx(cin_wire, a_w)
            elif b_w == cin_wire:
                c.cx(cin_wire, top_a)
                if top_b is not None:
                    c.cx(top_b, top_a)
            else:
                c.cx(cin_wire, top_a)
                c.cx(cin_wire, a_w)
                c.cx(cin_wire, b_w)
                c.ccx(a_w, b_w, top_a)
                c.cx(cin_wire, b_w)
                if restore:
                    c.cx(cin_wire, a_w)
                else:
                    c.cx(b_w, a_w)
                if top_b is not None:
                    c.cx(top_b, top_a)
        return

    n_carry_st = n_st - 1 if top_a is not None else n_st
    cin_in_b = cin_wire is not None and any(b == cin_wire for _, b, _ in active)
    mandatory = []
    optional = []
    for s in range(n_carry_st):
        b_w = active[s][1]
        if (s == 0 and (cin_wire is None or cin_in_b)) or (b_w is None):
            mandatory.append(s)
        else:
            optional.append(s)

    use_gidney = [False] * n_carry_st
    stage_anc = [-1] * n_carry_st
    anc_ptr = 0
    for s in mandatory:
        use_gidney[s] = True
        stage_anc[s] = anc[anc_ptr]
        anc_ptr += 1
    for s in optional:
        if anc_ptr < len(anc):
            use_gidney[s] = True
            stage_anc[s] = anc[anc_ptr]
            anc_ptr += 1

    prev_c = cin_wire
    carries = []
    for s in range(n_carry_st):
        a_w, b_w, _ = active[s]
        if prev_c is None:
            nc = stage_anc[s]
            if cin_const:
                c.x(a_w)
                c.x(b_w)
                c.and_compute(a_w, b_w, nc)
                c.x(nc)
                c.x(b_w)
                c.x(a_w)
            else:
                c.and_compute(a_w, b_w, nc)
        elif b_w is None:
            nc = stage_anc[s]
            c.and_compute(prev_c, a_w, nc)
        elif use_gidney[s]:
            nc = stage_anc[s]
            _gidney_fwd(c, prev_c, a_w, b_w, nc)
        else:
            _maj(c, prev_c, a_w, b_w)
            nc = b_w
        carries.append((prev_c, nc))
        prev_c = nc

    if top_a is not None:
        a_w, b_w, restore = active[n_st - 1]
        if b_w is None:
            c.ccx(prev_c, a_w, top_a)
            if not restore:
                c.cx(prev_c, a_w)
        else:
            c.cx(prev_c, top_a)
            c.cx(prev_c, a_w)
            c.cx(prev_c, b_w)
            c.ccx(a_w, b_w, top_a)
            c.cx(prev_c, b_w)
            if restore:
                c.cx(prev_c, a_w)
            else:
                c.cx(b_w, a_w)
        if top_b is not None:
            c.cx(top_b, top_a)

    for s in range(n_carry_st - 1, -1, -1):
        a_w, b_w, restore = active[s]
        pc, nc = carries[s]
        if pc is None:
            if cin_const:
                c.x(a_w)
                c.x(b_w)
                c.x(nc)
                c.and_uncompute(a_w, b_w, nc)
                c.x(b_w)
                c.x(a_w)
                if not restore:
                    c.cx(b_w, a_w)
                    c.x(a_w)
            else:
                c.and_uncompute(a_w, b_w, nc)
                if not restore:
                    c.cx(b_w, a_w)
        elif b_w is None:
            c.and_uncompute(pc, a_w, nc)
            if not restore:
                c.cx(pc, a_w)
        elif use_gidney[s]:
            if restore:
                _gidney_bwd_restore(c, pc, a_w, b_w, nc)
            else:
                _gidney_bwd_sum(c, pc, a_w, b_w, nc)
        else:
            if restore:
                _maj_inv(c, pc, a_w, b_w)
            else:
                _uma(c, pc, a_w, b_w)


def _profile_L(n: int, ops):
    L = [0] * n
    for sign, shift, cin_bit in ops:
        for i in range(n):
            pos = i + shift
            if 0 <= pos < 8:
                L[i] += sign * (1 << pos)
        if cin_bit is not None and cin_bit < n:
            pos = max(0, shift)
            if pos < 8:
                L[cin_bit] += sign * (1 << pos)
    return L


def _min_expand_width(lo: int, hi: int, min_w: int = 1) -> int:
    span = hi - lo
    for cw in range(min_w, 8):
        r0 = lo & ((1 << (cw - 1)) - 1)
        if r0 + span < (1 << cw):
            return cw
    return 8


def _plan_part2_steps(n: int, D_hi: int, d_min: int, d_max: int, ops):
    if not ops:
        return 8, D_hi, []

    elig = []
    for idx, (sign, shift, cin_bit) in enumerate(ops):
        if cin_bit is None and shift <= 1:
            has_b = (n >= 1) if shift >= 0 else (n > -shift)
            if has_b:
                elig.append(idx)

    best = None
    for mask in range(1 << len(elig)):
        const_flags = [False] * len(ops)
        total_const = 0
        for b_i, op_idx in enumerate(elig):
            if (mask >> b_i) & 1:
                const_flags[op_idx] = True
                sign, shift, _ = ops[op_idx]
                total_const += sign * (1 << max(0, shift))
        D_hi_start = (D_hi - total_const) & 0xFF
        cur_lo = D_hi_start + d_min
        cur_hi = D_hi_start + d_max
        w0 = _min_expand_width(cur_lo, cur_hi, 1)
        cur_w = w0

        narrow_list = []
        high_list = []
        for idx, (sign, shift, cin_bit) in enumerate(ops):
            cc = const_flags[idx]
            if shift <= 0:
                rsh = -shift
                nb = min(max(0, n - rsh), 8)
                max_mag = ((1 << nb) - 1) + (1 if (cin_bit is not None and cin_bit < n) else 0) + (1 if cc else 0)
                min_mag = 1 if cc else 0
                if sign == 1:
                    op_min, op_max = min_mag, max_mag
                else:
                    op_min, op_max = -max_mag, -min_mag
                narrow_list.append((op_max - op_min, sign, shift, cin_bit, cc, op_min, op_max))
            else:
                high_list.append((sign, shift, cin_bit, cc))
        narrow_list.sort(key=lambda item: item[0])

        steps = []
        narrow_w_sum = 0
        for _, sign, shift, cin_bit, cc, op_min, op_max in narrow_list:
            next_lo = cur_lo + op_min
            next_hi = cur_hi + op_max
            next_w = _min_expand_width(next_lo, next_hi, cur_w)
            if next_w > cur_w:
                steps.append(("expand", cur_w, next_w, cur_lo))
                cur_w = next_w
            steps.append(("op", cur_w, sign, shift, cin_bit, cc))
            narrow_w_sum += cur_w
            cur_lo, cur_hi = next_lo, next_hi

        if cur_w < 8:
            steps.append(("expand", cur_w, 8, cur_lo))
            cur_w = 8
        for sign, shift, cin_bit, cc in high_list:
            steps.append(("op", 8, sign, shift, cin_bit, cc))

        key = (w0, narrow_w_sum, mask)
        if best is None or key < best[0]:
            best = (key, w0, D_hi_start, steps)

    return best[1], best[2], best[3]


def _step_op_spec(n: int, addr, out, width: int, shift: int, cin_bit):
    if shift >= 0:
        out_slice = out[shift:width]
        W = width - shift
        B = [addr[j] for j in range(min(n, W))]
    else:
        rsh = -shift
        out_slice = out[0:width]
        W = width
        B = [addr[rsh + j] for j in range(min(max(0, n - rsh), width))]
    cin_wire = addr[cin_bit] if (cin_bit is not None and cin_bit < n) else None
    return out_slice, W, B, cin_wire


def _part2_cost(n: int, part2_steps, E: int):
    addr = list(range(n))
    out = list(range(n, n + 8))
    total_t = 0
    min_E_req = 0
    max_E_useful = 0
    for step in part2_steps:
        if step[0] != "op":
            continue
        _, width, sign, shift, cin_bit, cin_const = step
        out_slice, W, B, cin_wire = _step_op_spec(n, addr, out, width, shift, cin_bit)
        if not B and cin_wire is None and not cin_const:
            continue
        if W == 1:
            continue
        stages = [(out_slice[j], B[j] if j < len(B) else None, False) for j in range(W - 1)]
        top_a = out_slice[W - 1]
        free_hi = 8 - width
        avail = free_hi + E
        req, _, n_carry = _unified_adder_info(stages, cin_wire, top_a, cin_const=cin_const)
        if req - free_hi > min_E_req:
            min_E_req = req - free_hi
        if n_carry - free_hi > max_E_useful:
            max_E_useful = n_carry - free_hi
        t_op, _ = _unified_adder_cost(stages, cin_wire, top_a, avail, cin_const=cin_const)
        if t_op is None:
            return None, min_E_req, max_E_useful
        total_t += t_op
    return total_t, min_E_req, max_E_useful


def _apply_expand(c: ReversibleCircuit, out, w_old: int, w_new: int, lo: int):
    if w_new <= w_old:
        return
    q0 = lo >> (w_old - 1)
    if (q0 & 1) == 0:
        val0 = q0 >> 1
        val1 = (q0 + 1) >> 1
    else:
        val1 = q0 >> 1
        val0 = (q0 + 1) >> 1
    diff = val0 ^ val1
    for j in range(w_new - w_old):
        k = w_old + j
        if (val0 >> j) & 1:
            c.x(out[k])
        if (diff >> j) & 1:
            c.cx(out[w_old - 1], out[k])


def _apply_part2_steps(c: ReversibleCircuit, addr, out, extra_anc, part2_steps):
    n = len(addr)
    for step in part2_steps:
        if step[0] == "expand":
            _, w_old, w_new, lo = step
            _apply_expand(c, out, w_old, w_new, lo)
            continue
        _, width, sign, shift, cin_bit, cin_const = step
        out_slice, W, B, cin_wire = _step_op_spec(n, addr, out, width, shift, cin_bit)
        if not B and cin_wire is None and not cin_const:
            continue
        if W == 1:
            if B:
                c.cx(B[0], out_slice[0])
            if cin_wire is not None:
                c.cx(cin_wire, out_slice[0])
            if cin_const:
                c.x(out_slice[0])
            continue
        if sign == -1:
            for q in out_slice:
                c.x(q)
        stages = [(out_slice[j], B[j] if j < len(B) else None, False) for j in range(W - 1)]
        top_a = out_slice[W - 1]
        top_b = B[W - 1] if len(B) >= W else None
        anc = out[width:] + extra_anc
        _apply_unified_adder(c, stages, cin_wire, top_a, top_b, anc, cin_const=cin_const)
        if sign == -1:
            for q in out_slice:
                c.x(q)


def _circle_brun_gammas(a_lo_raw, b_lo_raw):
    a_set = sorted(set(a_lo_raw))
    b_thr = sorted(set((-b) & MASK24 for b in b_lo_raw))
    events = sorted([(v, 0) for v in b_thr] + [(v, 1) for v in a_set])
    L = len(events)
    m_alt = 0
    gammas = [0]
    for i in range(L):
        nxt = (i + 1) % L
        if events[i][1] == 1 and events[nxt][1] == 0:
            m_alt += 1
            gammas.append(events[nxt][0])
    return m_alt, list(dict.fromkeys(gammas))


def _compress_residual(D_lo: int, W, S0, S1, gamma: int, w: int, z_offset: int):
    n0 = len(S0)
    n1 = len(S1)
    N0 = 1 << n0
    N1 = 1 << n1
    mask_w = (1 << w) - 1

    A_hi = [0] * N0
    A_lo = [0] * N0
    for a in range(N0):
        s = D_lo - gamma
        for j in range(n0):
            if (a >> j) & 1:
                s += W[S0[j]]
        A_hi[a] = (z_offset + (s // MOD24)) & mask_w
        A_lo[a] = s % MOD24

    B_hi = [0] * N1
    B_lo = [0] * N1
    for b in range(N1):
        s = gamma
        for j in range(n1):
            if (b >> j) & 1:
                s += W[S1[j]]
        B_hi[b] = (s // MOD24) & mask_w
        B_lo[b] = s % MOD24

    a_min = min(A_lo)
    for b in range(N1):
        if B_lo[b] + a_min >= MOD24:
            B_hi[b] = (B_hi[b] + 1) & mask_w
            B_lo[b] = 0

    if w >= 2:
        mask_lo = (1 << (w - 1)) - 1
        best_kb = 0
        best_key = (w, 1 << 30)
        for kb in range(1 << (w - 1)):
            or_val = 0
            shifted = [(B_hi[b] - kb) & mask_lo for b in range(N1)]
            for v in shifted:
                or_val |= v
            nb = _popcount(or_val)
            if nb > best_key[0]:
                continue
            anf_s = _mobius(shifted, n1)
            non_aff = 0
            for j in range(w - 1):
                if (or_val >> j) & 1:
                    is_aff = True
                    for mk in range(N1):
                        if _popcount(mk) >= 2 and ((anf_s[mk] >> j) & 1):
                            is_aff = False
                            break
                    if not is_aff:
                        non_aff += 1
            key = (nb, non_aff)
            if key < best_key:
                best_key = key
                best_kb = kb
                if key == (0, 0):
                    break
        if best_kb != 0:
            for a in range(N0):
                A_hi[a] = (A_hi[a] + best_kb) & mask_w
            for b in range(N1):
                B_hi[b] = (B_hi[b] - best_kb) & mask_w

    sig = [0] * N0
    for a in range(N0):
        alo = A_lo[a]
        mask = 0
        for b in range(N1):
            if alo + B_lo[b] >= MOD24:
                mask |= 1 << b
        sig[a] = mask

    order = sorted(range(N0), key=lambda a: A_lo[a])
    raw_rank = [0] * N0
    sig_by_rank = [sig[order[0]]]
    cur_rank = 0
    for idx in range(1, N0):
        a = order[idx]
        if sig[a] != sig_by_rank[cur_rank]:
            cur_rank += 1
            sig_by_rank.append(sig[a])
        raw_rank[a] = cur_rank
    U = cur_rank + 1
    k = (U - 1).bit_length() if U > 1 else 0

    theta = [U] * N1
    for b in range(N1):
        for rk in range(1, U):
            if (sig_by_rank[rk] >> b) & 1:
                theta[b] = rk
                break

    mask_lo = (1 << (w - 1)) - 1 if w >= 2 else 0
    b_or_lo = 0
    for b in range(N1):
        b_or_lo |= B_hi[b] & mask_lo
    n_active_b = _popcount(b_or_lo)

    return k, U, n_active_b, A_hi, raw_rank, B_hi, theta


def _candidate_rhos(U: int, k: int, raw_rank, n0: int, max_rhos: int = 5):
    if k == 0 or U == (1 << k):
        return [list(range(U))]
    mod_k = 1 << k
    half = mod_k >> 1
    rhos = []

    if k >= 2:
        N0 = 1 << n0
        for m in range(max(1, U - half), min(half, U - 1) + 1):
            ind = [1 if raw_rank[a] >= m else 0 for a in range(N0)]
            anf = _mobius(ind, n0)
            if all(anf[mk] == 0 for mk in range(N0) if _popcount(mk) >= 2):
                rhos.append(list(range(half - m, half)) + list(range(half, half + U - m)))
                rhos.append(list(range(m)) + list(range(half, half + U - m)))

    slack = mod_k - U
    shift_order = [0, slack]
    if slack >= 2:
        shift_order.append(slack // 2)
    for c_s in range(1, slack):
        if c_s not in shift_order:
            shift_order.append(c_s)
    for c_s in shift_order:
        rhos.append([r + c_s for r in range(U)])
    if U >= 2:
        rhos.append(list(range(U - 1)) + [mod_k - 1])

    seen = []
    for r in rhos:
        if r not in seen:
            seen.append(r)
            if len(seen) >= max_rhos:
                break
    return seen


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


def _build_n6() -> ReversibleCircuit:
    """Exact 18-Toffoli, 16-qubit circuit for n=6 via 4-bit linear quantization and in-output carries."""
    c = ReversibleCircuit(16)
    x0, x1, x2, x3, x4, x5 = 0, 1, 2, 3, 4, 5
    o0, o1, o2, o3, o4, o5, o6, o7 = 6, 7, 8, 9, 10, 11, 12, 13
    e0, e1 = 14, 15
    out = [o0, o1, o2, o3, o4, o5, o6, o7]

    # Phase 1: borrow4 = carry_out((~F_lo) + G_lo) using o5, o6, o7, e0  [4 Tof]
    a0, a1, a2, a3 = o5, o6, o7, e0
    d0 = e1

    _maj_clean_compute(c, x5, x0, x1, a0)      # [1] a0 = MAJ(x5, x0, x1)
    c.and_compute(a0, x2, a1)                  # [2] a1 = a0 & x2
    c.x(x0)
    _maj_clean_compute(c, a1, x0, x3, a2)      # [3] a2 = MAJ(a1, ~x0, x3)
    c.x(x0)
    _maj_clean_compute(c, a2, x1, x4, a3)      # [4] a3 = borrow4

    # Compute out[0..4] = (25 + x1 + ~x5 + ~a3 + m) mod 32, placing d1 in o2 and d2 in o3  [5 Tof]
    c.cx(x1, o0)
    c.cx(x5, o0)
    c.x(x1)
    c.and_compute(x1, x5, o1)                  # [5] o1 = ~(~x1 & x5)
    c.x(x1)
    c.x(o1)

    c.x(a3)  # a3 = ~borrow4
    _gidney_fwd(c, a3, o0, x2, d0)             # [6] d0 = MAJ(~borrow4, o0, x2)
    _maj_clean_compute(c, d0, o1, x3, o2)      # [7] o2 = d1
    c.and_compute(o2, x4, o3)                  # [8] o3 = d2
    c.x(o3)
    c.x(x5)
    c.and_compute(o3, x5, o4)                  # [9] o4 = ~d2 & ~x5
    c.x(x5)
    c.x(o3)

    # Complete sums o3, o2, o1, o0 and uncompute d0  [0 Tof]
    c.x(o3)
    c.cx(x5, o3)
    c.cx(x4, o2)
    c.cx(x3, o1)
    c.cx(d0, o1)
    _gidney_bwd_sum(c, a3, o0, x2, d0)
    c.x(a3)

    # Uncompute a3, a2, a1, a0 -> o5, o6, o7, e0 all return to 0  [0 Tof]
    _maj_clean_uncompute(c, a2, x1, x4, a3)
    c.x(x0)
    _maj_clean_uncompute(c, a1, x0, x3, a2)
    c.x(x0)
    c.and_uncompute(a0, x2, a1)
    _maj_clean_uncompute(c, x5, x0, x1, a0)

    # Phase 2: out[5..7] are still clean 0 (logically equal to s = o4).
    # Subtract 2*x (out[1..7] -= x[0..5]) placing carries c3, c4, c5 into o5, o6, o7  [7 Tof]
    for q in (o1, o2, o3, o4):
        c.x(q)
    c.and_compute(o1, x0, e0)                  # [10] c0
    _gidney_fwd(c, e0, o2, x1, e1)             # [11] c1
    _maj(c, e1, o3, x2)                        # [12] c2 on x2
    _maj_clean_compute(c, x2, o4, x3, o5)      # [13] c3 into o5
    _maj_clean_compute(c, o5, o4, x4, o6)      # [14] c4 into o6
    _maj_clean_compute(c, o6, o4, x5, o7)      # [15] c5 into o7

    # Complete sums o7, o6, o5, o4 while o4 = ~s and x2 = c2
    c.cx(o4, o7)
    c.cx(o4, o6)
    c.cx(x5, o6)
    c.cx(o4, o5)
    c.cx(x4, o5)
    c.cx(x3, o4)
    c.cx(x2, o4)

    # Uncompute c2, c1, c0 and complete sums o3, o2, o1  [1 Tof]
    _uma(c, e1, o3, x2)                        # [16]
    _gidney_bwd_sum(c, e0, o2, x1, e1)
    c.and_uncompute(o1, x0, e0)
    c.cx(x0, o1)

    for q in out[1:8]:
        c.x(q)

    # Add 32*x + 128*x  [2 Tof]
    stages_add = [(o5, x0, False), (o6, x1, False)]
    _apply_unified_adder(c, stages_add, None, o7, x2, [e0])  # [17, 18]
    c.cx(x0, o7)
    return c


def _build_n10() -> ReversibleCircuit:
    """Exact 43-Toffoli, 23-qubit circuit for n=10 via exact M = 2p + q residual quantization."""
    c = ReversibleCircuit(23)
    x0, x1, x2, x3, x4, x5, x6, x7, x8, x9 = range(10)
    o0, o1, o2, o3, o4, o5, o6, o7 = range(10, 18)
    e0, e1, e2, e3, e4 = range(18, 23)
    addr = list(range(10))
    out = list(range(10, 18))
    anc = list(range(18, 23))

    # Persistent Part 1 ancillas
    c0_w, c1_w, m4_w, u4_w, q019_w = o2, o3, o4, o5, o6

    # Step 1: M = 2*p + q where p = x2+2*x3+4*x4, q = x5+2*x6+4*x7+8*x8.
    # m0 = x5, m1..m3 in-place on x6..x8, m4 on m4_w  [3 Tof]
    c.and_compute(x2, x6, c0_w)                # [1] c0 = x2 & x6
    _maj_clean_compute(c, c0_w, x3, x7, c1_w)  # [2] c1 = MAJ(c0, x3, x7)
    _maj_clean_compute(c, c1_w, x4, x8, m4_w)  # [3] m4 = MAJ(c1, x4, x8)
    c.cx(x2, x6)
    c.cx(x3, x7)
    c.cx(c0_w, x7)
    c.cx(x4, x8)
    c.cx(c1_w, x8)

    # Step 2: u4_w = ~x0 & ~x1, q019_w = (~x0 & x1) & x9  [2 Tof]
    c.x(x0)
    c.x(x1)
    c.and_compute(x0, x1, u4_w)                # [4] u4 = ~x0 & ~x1
    c.x(x1)
    c.cx(u4_w, x0)                             # x0 = p01 = ~x0 & x1
    c.and_compute(x0, x9, q019_w)              # [5] q019 = p01 & x9
    c.cx(u4_w, x0)
    c.x(x0)

    # Step 3: b_neg = carry_out_5(M + U) into o1  [8 Tof]
    p10x3_w, Q_w, u0c_w, k0_w, k1_w, k2_w, k3_w = e0, e1, e2, e3, e4, o7, o0

    # u0c = (u4 ^ (p10 & x3)) & ((x0 ^ x9) & (x0 ^ ~x4))  [3 Tof]
    c.x(x1)
    c.cx(u4_w, x1)                             # x1 = p10 = x0 & ~x1
    c.and_compute(x1, x3, p10x3_w)             # [6] p10 & x3
    c.cx(u4_w, x1)
    c.x(x1)

    c.cx(x0, x9)
    c.x(x4)
    c.cx(x0, x4)
    c.and_compute(x9, x4, Q_w)                 # [7] (x0 ^ x9) & (x0 ^ ~x4)
    c.cx(x0, x4)
    c.x(x4)
    c.cx(x0, x9)

    c.cx(u4_w, p10x3_w)
    c.and_compute(p10x3_w, Q_w, u0c_w)         # [8] u0c
    c.cx(u4_w, p10x3_w)

    # Bit 0: k0 = m0 & u0, u0 = x9 ^ (~x0 ^ u4) ^ u0c  [1 Tof]
    c.cx(x9, u0c_w)
    c.cx(x0, u0c_w)
    c.x(u0c_w)
    c.cx(u4_w, u0c_w)
    c.and_compute(x5, u0c_w, k0_w)             # [9] k0

    # Bit 1: k1 = MAJ(k0, m1, u1), u1 = x0 ^ x1 ^ u4 ^ q019  [1 Tof]
    c.cx(x0, q019_w)
    c.cx(x1, q019_w)
    c.cx(u4_w, q019_w)
    _maj_clean_compute(c, k0_w, x6, q019_w, k1_w)  # [10] k1
    c.cx(u4_w, q019_w)
    c.cx(x1, q019_w)
    c.cx(x0, q019_w)

    # Bit 2: k2 = MAJ(k1, m2, u2), u2 = (~x1) ^ u4 ^ q019  [1 Tof]
    c.x(q019_w)
    c.cx(x1, q019_w)
    c.cx(u4_w, q019_w)
    _maj_clean_compute(c, k1_w, x7, q019_w, k2_w)  # [11] k2
    c.cx(u4_w, q019_w)
    c.cx(x1, q019_w)
    c.x(q019_w)

    # Bit 3: k3 = MAJ(k2, m3, ~u4)  [1 Tof]
    c.x(u4_w)
    _maj_clean_compute(c, k2_w, x8, u4_w, k3_w)    # [12] k3
    c.x(u4_w)

    # Bit 4: o1 = b_neg = MAJ(k3, m4, u4)  [1 Tof]
    _maj_clean_compute(c, k3_w, m4_w, u4_w, o1)    # [13] b_neg

    # Uncompute k3, k2, k1, k0, u0c, Q, p10x3  [0 Tof]
    c.x(u4_w)
    _maj_clean_uncompute(c, k2_w, x8, u4_w, k3_w)
    c.x(u4_w)

    c.x(q019_w)
    c.cx(x1, q019_w)
    c.cx(u4_w, q019_w)
    _maj_clean_uncompute(c, k1_w, x7, q019_w, k2_w)
    c.cx(u4_w, q019_w)
    c.cx(x1, q019_w)
    c.x(q019_w)

    c.cx(x0, q019_w)
    c.cx(x1, q019_w)
    c.cx(u4_w, q019_w)
    _maj_clean_uncompute(c, k0_w, x6, q019_w, k1_w)
    c.cx(u4_w, q019_w)
    c.cx(x1, q019_w)
    c.cx(x0, q019_w)

    c.and_uncompute(x5, u0c_w, k0_w)
    c.cx(u4_w, u0c_w)
    c.x(u0c_w)
    c.cx(x0, u0c_w)
    c.cx(x9, u0c_w)

    c.cx(u4_w, p10x3_w)
    c.and_uncompute(p10x3_w, Q_w, u0c_w)
    c.cx(u4_w, p10x3_w)

    c.cx(x0, x9)
    c.x(x4)
    c.cx(x0, x4)
    c.and_uncompute(x9, x4, Q_w)
    c.cx(x0, x4)
    c.x(x4)
    c.cx(x0, x9)

    c.x(x1)
    c.cx(u4_w, x1)
    c.and_uncompute(x1, x3, p10x3_w)
    c.cx(u4_w, x1)
    c.x(x1)

    c.cx(o1, o0)  # o0 = b_neg, o1 = b_neg (= ~d1)

    # Step 4: b_pos = (~carry_out_4(M[0..3] + V + u4)) & (~m4), XOR into o0  [6 Tof]
    q119_w, kp0_w, kp1_w, kp2_w, cpos_w = e0, e1, e2, e3, e4

    c.x(u4_w)
    c.cx(x0, u4_w)
    c.cx(x1, u4_w)                             # u4_w = p11 = x0 & x1
    c.x(x9)
    c.and_compute(u4_w, x9, q119_w)            # [14] q119 = p11 & ~x9
    c.x(x9)
    c.cx(x1, u4_w)
    c.cx(x0, u4_w)
    c.x(u4_w)

    # Bit 0: kp0 = MAJ(u4, m0, v0), v0 = q019 ^ q119 ^ u4
    c.cx(q019_w, q119_w)
    c.cx(u4_w, q119_w)
    _maj_clean_compute(c, u4_w, x5, q119_w, kp0_w)   # [15] kp0
    c.cx(u4_w, q119_w)
    c.cx(q019_w, q119_w)

    # Bit 1: kp1 = MAJ(kp0, m1, v1), v1 = x0 ^ x1 ^ u4 ^ q119
    c.cx(x0, q119_w)
    c.cx(x1, q119_w)
    c.cx(u4_w, q119_w)
    _maj_clean_compute(c, kp0_w, x6, q119_w, kp1_w)  # [16] kp1
    c.cx(u4_w, q119_w)
    c.cx(x1, q119_w)
    c.cx(x0, q119_w)

    # Bit 2: kp2 = MAJ(kp1, m2, v2), v2 = (~x1) ^ q119
    c.x(q119_w)
    c.cx(x1, q119_w)
    _maj_clean_compute(c, kp1_w, x7, q119_w, kp2_w)  # [17] kp2
    c.cx(x1, q119_w)
    c.x(q119_w)

    # Bit 3: cpos = MAJ(kp2, m3, ~q119)
    c.x(q119_w)
    _maj_clean_compute(c, kp2_w, x8, q119_w, cpos_w)  # [18] cpos
    c.x(q119_w)

    c.x(cpos_w)
    c.x(m4_w)
    c.ccx(cpos_w, m4_w, o0)                    # [19] o0 ^= b_pos
    c.x(m4_w)
    c.x(cpos_w)

    # Uncompute cpos, kp2, kp1, kp0, q119, q019  [0 Tof]
    c.x(q119_w)
    _maj_clean_uncompute(c, kp2_w, x8, q119_w, cpos_w)
    c.x(q119_w)

    c.x(q119_w)
    c.cx(x1, q119_w)
    _maj_clean_uncompute(c, kp1_w, x7, q119_w, kp2_w)
    c.cx(x1, q119_w)
    c.x(q119_w)

    c.cx(x0, q119_w)
    c.cx(x1, q119_w)
    c.cx(u4_w, q119_w)
    _maj_clean_uncompute(c, kp0_w, x6, q119_w, kp1_w)
    c.cx(u4_w, q119_w)
    c.cx(x1, q119_w)
    c.cx(x0, q119_w)

    c.cx(q019_w, q119_w)
    c.cx(u4_w, q119_w)
    _maj_clean_uncompute(c, u4_w, x5, q119_w, kp0_w)
    c.cx(u4_w, q119_w)
    c.cx(q019_w, q119_w)

    c.x(u4_w)
    c.cx(x0, u4_w)
    c.cx(x1, u4_w)
    c.x(x9)
    c.and_uncompute(u4_w, x9, q119_w)
    c.x(x9)
    c.cx(x1, u4_w)
    c.cx(x0, u4_w)
    c.x(u4_w)

    c.x(x0)
    c.cx(u4_w, x0)
    c.and_uncompute(x0, x9, q019_w)
    c.cx(u4_w, x0)
    c.x(x0)

    # Step 5: b_m2 = u4 & m4 & m3 & m2 & m0, XOR into o0  [4 Tof]
    c.and_compute(u4_w, m4_w, e0)              # [20]
    c.and_compute(e0, x8, e1)                  # [21]
    c.and_compute(e1, x7, e2)                  # [22]
    c.ccx(e2, x5, o0)                          # [23] o0 = d0 = b_neg ^ b_pos ^ b_m2
    c.and_uncompute(e1, x7, e2)
    c.and_uncompute(e0, x8, e1)
    c.and_uncompute(u4_w, m4_w, e0)

    # Step 6: Uncompute u4_w and M  [0 Tof]
    c.x(x0)
    c.x(x1)
    c.and_uncompute(x0, x1, u4_w)
    c.x(x1)
    c.x(x0)

    c.cx(c1_w, x8)
    c.cx(x4, x8)
    c.cx(c0_w, x7)
    c.cx(x3, x7)
    c.cx(x2, x6)
    _maj_clean_uncompute(c, c1_w, x4, x8, m4_w)
    _maj_clean_uncompute(c, c0_w, x3, x7, c1_w)
    c.and_uncompute(x2, x6, c0_w)

    # Part 2 Step 1: out[0..5] = (54 + d) - (x >> 5) - x9; o6, o7 remain clean 0 (logically 1, 1)  [5 Tof]
    # Prepare ~(54 + d) in o0..o5: [~d0, d1, d1, ~d1, 0, 0] with o0 = d0, o1 = ~d1
    c.x(o0)
    c.cx(o1, o3)
    c.x(o1)
    c.cx(o1, o2)

    _gidney_fwd(c, x9, o0, x5, e0)             # [24] c0
    _gidney_fwd(c, e0, o1, x6, e1)             # [25] c1
    _gidney_fwd(c, e1, o2, x7, e2)             # [26] c2
    _maj_clean_compute(c, e2, o3, x8, o4)      # [27] c3 into o4
    c.and_compute(x9, o4, o5)                  # [28] c4 into o5
    c.cx(x9, o4)
    c.cx(x8, o3)
    c.cx(e2, o3)
    _gidney_bwd_sum(c, e1, o2, x7, e2)
    _gidney_bwd_sum(c, e0, o1, x6, e1)
    _gidney_bwd_sum(c, x9, o0, x5, e0)
    for q in out[0:6]:
        c.x(q)

    # Part 2 Step 2: out[0..7] += (x >> 2) using clean o6, o7 (logically 1, 1) for c5, ~c6  [7 Tof]
    c.and_compute(o0, x2, e0)                  # [29] c0
    _gidney_fwd(c, e0, o1, x3, e1)             # [30] c1
    _gidney_fwd(c, e1, o2, x4, e2)             # [31] c2
    _gidney_fwd(c, e2, o3, x5, e3)             # [32] c3
    _gidney_fwd(c, e3, o4, x6, e4)             # [33] c4
    _maj_clean_compute(c, e4, o5, x7, o6)      # [34] c5 into o6
    c.x(o6)
    c.x(x8)
    c.and_compute(o6, x8, o7)                  # [35] ~c6 = ~c5 & ~x8 into o7
    c.x(x8)
    c.x(o6)
    c.cx(x9, o7)                               # o7 = 1 ^ x9 ^ c6 = x9 ^ ~c6
    c.x(o6)
    c.cx(x8, o6)                               # o6 = 1 ^ x8 ^ c5
    c.cx(x7, o5)
    c.cx(e4, o5)
    _gidney_bwd_sum(c, e3, o4, x6, e4)
    _gidney_bwd_sum(c, e2, o3, x5, e3)
    _gidney_bwd_sum(c, e1, o2, x4, e2)
    _gidney_bwd_sum(c, e0, o1, x3, e1)
    c.and_uncompute(o0, x2, e0)
    c.cx(x2, o0)

    # Part 2 Step 3: out -= 2*x (out[1..7] -= x[0..6])  [6 Tof]
    for q in out[1:8]:
        c.x(q)
    stages_sub = [(out[1 + j], addr[j], False) for j in range(6)]
    _apply_unified_adder(c, stages_sub, None, out[7], addr[6], anc)  # [36..41]
    for q in out[1:8]:
        c.x(q)

    # Part 2 Step 4 & 5: out += 32*x + 128*x  [2 Tof]
    stages_add = [(out[5], addr[0], False), (out[6], addr[1], False)]
    _apply_unified_adder(c, stages_add, None, out[7], addr[2], anc)  # [42..43]
    c.cx(addr[0], out[7])
    return c


def _evaluate_split_config(
    n: int,
    w: int,
    part2_steps,
    S0,
    S1,
    k: int,
    A_hi,
    B_hi,
    r_vals,
    t_vals,
):
    n0 = len(S0)
    n1 = len(S1)
    N0 = 1 << n0
    N1 = 1 << n1

    anf_r = _mobius(r_vals, n0)
    anf_ahi = _mobius(A_hi, n0)
    anf_b_all = _mobius(B_hi, n1)
    anf_t = _mobius(t_vals, n1)

    aff0_cands = []
    for j in range(k):
        is_aff = True
        for mask in range(N0):
            if _popcount(mask) >= 2 and ((anf_r[mask] >> j) & 1):
                is_aff = False
                break
        if is_aff:
            c_bit = (anf_r[0] >> j) & 1
            lin = 0
            for b in range(n0):
                if (anf_r[1 << b] >> j) & 1:
                    lin |= 1 << b
            if lin != 0:
                aff0_cands.append((j, c_bit, lin))
    aff0_ops, aff0_map = _plan_affine_inplace(n0, aff0_cands)
    non_aff_r_bits = [j for j in range(k) if j not in aff0_map]
    n_rank = len(non_aff_r_bits)

    anf_rank_na = [0] * N0
    anf_s1 = [0] * N0
    for mask in range(N0):
        vr = anf_r[mask]
        va = anf_ahi[mask]
        r_pack = 0
        for idx, j in enumerate(non_aff_r_bits):
            if (vr >> j) & 1:
                r_pack |= 1 << idx
        anf_rank_na[mask] = r_pack
        anf_s1[mask] = r_pack | (va << n_rank)

    active_b = [j for j in range(w - 1) if any((B_hi[b] >> j) & 1 for b in range(N1))]
    bt_items = [("b", j) for j in active_b] + [("t", j) for j in range(k)]
    aff1_cands = []
    for item in bt_items:
        kind_i, j = item
        src = anf_b_all if kind_i == "b" else anf_t
        is_aff = True
        for mask in range(N1):
            if _popcount(mask) >= 2 and ((src[mask] >> j) & 1):
                is_aff = False
                break
        if is_aff:
            c_bit = (src[0] >> j) & 1
            lin = 0
            for b in range(n1):
                if (src[1 << b] >> j) & 1:
                    lin |= 1 << b
            if lin != 0:
                aff1_cands.append((item, c_bit, lin))
    aff1_ops, aff1_map = _plan_affine_inplace(n1, aff1_cands)
    non_aff_bt_items = [item for item in bt_items if item not in aff1_map]
    n_bt = len(non_aff_bt_items)

    anf_bt_na = [0] * N1
    anf_b_top = [0] * N1
    b_top_nonzero = False
    for mask in range(N1):
        vb = anf_b_all[mask]
        vt = anf_t[mask]
        bt_pack = 0
        for idx, (kind_i, j) in enumerate(non_aff_bt_items):
            val = vb if kind_i == "b" else vt
            if (val >> j) & 1:
                bt_pack |= 1 << idx
        anf_bt_na[mask] = bt_pack
        top_bit = (vb >> (w - 1)) & 1
        anf_b_top[mask] = top_bit
        if top_bit:
            b_top_nonzero = True

    pareto_s1 = _plan_fwd_pareto(anf_s1, n_rank + w, n0, anf_extra=None, E=0)
    pareto_s4 = _plan_bwd_pareto(anf_rank_na, n_rank, n0)
    pareto_s2 = _plan_fwd_pareto(
        anf_bt_na,
        n_bt,
        n1,
        anf_extra=anf_b_top if b_top_nonzero else None,
        E=1 if b_top_nonzero else 0,
    )
    pareto_s3 = _plan_bwd_pareto(anf_bt_na, n_bt, n1)

    active_b_set = set(active_b)
    add1_stages = [(0, 1, True) for _ in range(k)] + [
        (0, 1 if j in active_b_set else None, False) for j in range(w - 1)
    ]
    req_add1, _, n_carry_add1 = _unified_adder_info(add1_stages, None, 0)
    _, req_post, max_post = _part2_cost(n, part2_steps, 32)

    min_anc_s1 = max(pareto_s1[0][0], pareto_s4[0][0])
    min_anc_s2 = max(pareto_s2[0][0], pareto_s3[0][0], req_add1)

    free_out = 8 - w
    min_E = max(
        req_post,
        0,
        n_rank + min_anc_s1 - free_out,
        n_rank + n_bt + min_anc_s2 - free_out,
    )
    max_anc_useful_s1 = max(pareto_s1[-1][0], pareto_s4[-1][0])
    max_anc_useful_s2 = max(pareto_s2[-1][0], pareto_s3[-1][0], n_carry_add1)
    max_E = max(
        min_E,
        max_post,
        n_rank + max_anc_useful_s1 - free_out,
        n_rank + n_bt + max_anc_useful_s2 - free_out,
    )

    best = None
    for E in range(min_E, max_E + 1):
        temp_s1 = free_out + E - n_rank
        temp_s2 = free_out + E - n_rank - n_bt
        p1 = _best_for_budget(pareto_s1, temp_s1)
        p4 = _best_for_budget(pareto_s4, temp_s1)
        p2 = _best_for_budget(pareto_s2, temp_s2)
        p3 = _best_for_budget(pareto_s3, temp_s2)
        if p1 is None or p2 is None or p3 is None or p4 is None:
            continue
        t_add1, _ = _unified_adder_cost(add1_stages, None, 0, temp_s2)
        t_post, _, _ = _part2_cost(n, part2_steps, E)
        if t_add1 is None or t_post is None:
            continue
        t_tot = p1["t_fwd"] + p2["t_fwd"] + t_add1 + p3["t_bwd"] + p4["t_bwd"] + t_post
        q_tot = n + 8 + E
        score = t_tot * q_tot
        if best is None or score < best[0]:
            best = (
                score,
                {
                    "n": n,
                    "w": w,
                    "E": E,
                    "part2_steps": part2_steps,
                    "S0": S0,
                    "S1": S1,
                    "k": k,
                    "aff0_ops": aff0_ops,
                    "aff0_map": aff0_map,
                    "non_aff_r_bits": non_aff_r_bits,
                    "aff1_ops": aff1_ops,
                    "aff1_map": aff1_map,
                    "active_b": active_b,
                    "non_aff_bt_items": non_aff_bt_items,
                    "b_top_nonzero": b_top_nonzero,
                    "p1": p1,
                    "p2": p2,
                    "p3": p3,
                    "p4": p4,
                },
            )
    return best


def _emit_split_circuit(cfg) -> ReversibleCircuit:
    n = cfg["n"]
    w = cfg["w"]
    E = cfg["E"]
    S0 = cfg["S0"]
    S1 = cfg["S1"]
    k = cfg["k"]
    aff0_ops = cfg["aff0_ops"]
    aff0_map = cfg["aff0_map"]
    non_aff_r_bits = cfg["non_aff_r_bits"]
    aff1_ops = cfg["aff1_ops"]
    aff1_map = cfg["aff1_map"]
    active_b = set(cfg["active_b"])
    non_aff_bt_items = cfg["non_aff_bt_items"]
    b_top_nonzero = cfg["b_top_nonzero"]

    c = ReversibleCircuit(n + 8 + E)
    addr = list(range(n))
    out = list(range(n, n + 8))
    extra_anc = list(range(n + 8, n + 8 + E))
    part1_pool = out[w:] + extra_anc

    n_rank = len(non_aff_r_bits)
    n_bt = len(non_aff_bt_items)
    rank_non_aff = part1_pool[0:n_rank]
    bt_non_aff = part1_pool[n_rank : n_rank + n_bt]
    temp_s2 = part1_pool[n_rank + n_bt :]
    temp_s1 = part1_pool[n_rank:]

    q0 = [addr[i] for i in S0]
    q1 = [addr[i] for i in S1]

    _apply_fwd_plan(c, q0, rank_non_aff + out[:w], temp_s1, cfg["p1"], extra=None)
    _apply_fwd_plan(
        c,
        q1,
        bt_non_aff,
        temp_s2,
        cfg["p2"],
        extra=[out[w - 1]] if b_top_nonzero else None,
    )

    _apply_affine_setup(c, q0, aff0_ops)
    _apply_affine_setup(c, q1, aff1_ops)

    rank_na_pos = {j: idx for idx, j in enumerate(non_aff_r_bits)}
    rank_wires = [
        q0[aff0_map[j]] if j in aff0_map else rank_non_aff[rank_na_pos[j]]
        for j in range(k)
    ]
    bt_na_pos = {item: idx for idx, item in enumerate(non_aff_bt_items)}
    b_wires = []
    for j in range(w - 1):
        if j not in active_b:
            b_wires.append(None)
        elif ("b", j) in aff1_map:
            b_wires.append(q1[aff1_map[("b", j)]])
        else:
            b_wires.append(bt_non_aff[bt_na_pos[("b", j)]])
    t_wires = [
        q1[aff1_map[("t", j)]] if ("t", j) in aff1_map else bt_non_aff[bt_na_pos[("t", j)]]
        for j in range(k)
    ]

    stages = [(rank_wires[j], t_wires[j], True) for j in range(k)] + [
        (out[j], b_wires[j], False) for j in range(w - 1)
    ]
    _apply_unified_adder(c, stages, None, out[w - 1], None, temp_s2)

    _apply_affine_teardown(c, q1, aff1_ops)
    _apply_affine_teardown(c, q0, aff0_ops)

    _apply_bwd_plan(c, q1, bt_non_aff, temp_s2, cfg["p3"])
    _apply_bwd_plan(c, q0, rank_non_aff, temp_s1, cfg["p4"])

    _apply_part2_steps(c, addr, out, extra_anc, cfg["part2_steps"])
    return c


def _build_split(n: int) -> ReversibleCircuit:
    D = (n * C_OFF) & MASK32
    D_hi = D >> 24
    D_lo = D & MASK24
    V = [(C_MUL << i) & MASK32 for i in range(n)]
    n0 = n // 2
    n1 = n - n0

    if n <= 10:
        partitions = [list(comb) for comb in itertools.combinations(range(n), n0)]
    else:
        partitions = [list(range(n0)), list(range(n1, n))]

    part_info = []
    N0 = 1 << n0
    N1 = 1 << n1
    for S0 in partitions:
        s0_set = set(S0)
        S1 = [i for i in range(n) if i not in s0_set]
        a_lo_raw = [0] * N0
        for a in range(N0):
            s = D_lo
            for j in range(n0):
                if (a >> j) & 1:
                    s = (s + V[S0[j]]) & MASK24
            a_lo_raw[a] = s
        b_lo_raw = [0] * N1
        for b in range(N1):
            s = 0
            for j in range(n1):
                if (b >> j) & 1:
                    s = (s + V[S1[j]]) & MASK24
            b_lo_raw[b] = s
        m_alt, gammas = _circle_brun_gammas(a_lo_raw, b_lo_raw)
        k_est = (m_alt - 1).bit_length() if m_alt > 1 else 0
        part_info.append((k_est, m_alt, S0, S1, gammas))

    part_info.sort(key=lambda item: (item[0], item[1]))

    profiles = [
        [(+1, 7, None), (+1, 5, None), (-1, 1, None), (+1, -2, None), (-1, -5, 9 if n >= 10 else None)],
    ]
    if n >= 10:
        profiles.append(
            [(+1, 7, None), (+1, 5, None), (-1, 1, None), (+1, -2, 1), (-1, -5, 9)]
        )
    profiles.extend([
        [(+1, 7, None), (+1, 5, None), (-1, 1, None), (+1, -2, None)],
        [(+1, 7, None), (+1, 5, None), (-1, 1, None)],
        [],
    ])

    best_overall = None

    for ops in profiles:
        L = _profile_L(n, ops)
        W = []
        for i in range(n):
            raw = (V[i] - (L[i] << 24)) & MASK32
            if raw >= (1 << 31):
                raw -= 1 << 32
            W.append(raw)

        pos_sum = sum(wi for wi in W if wi > 0)
        neg_sum = sum(wi for wi in W if wi < 0)
        d_min = (D_lo + neg_sum) // MOD24
        d_max = (D_lo + pos_sum) // MOD24
        w, D_hi_start, part2_steps = _plan_part2_steps(n, D_hi, d_min, d_max, ops)

        if n >= 9 and w >= 4:
            n_base = 4
            n_brank = 2
            max_g = 1
            max_r = 2
        else:
            n_base = 16 if n >= 10 else 12
            n_brank = 4
            max_g = 2
            max_r = 5

        b_ranked = []
        for idx, (k_est, m_alt, S0, S1, gammas) in enumerate(part_info):
            b_pos = sum(W[i] for i in S1 if W[i] > 0)
            b_neg = sum(W[i] for i in S1 if W[i] < 0)
            b_span = (b_pos - b_neg) // MOD24 + 1
            b_ranked.append((b_span, k_est, m_alt, idx))
        b_ranked.sort()
        chosen_indices = set(range(min(n_base, len(part_info))))
        for _, _, _, idx in b_ranked[:n_brank]:
            chosen_indices.add(idx)

        for idx in chosen_indices:
            _, _, S0, S1, gammas = part_info[idx]
            g_results = []
            for gamma in gammas:
                res = _compress_residual(D_lo, W, S0, S1, gamma, w, D_hi_start)
                k, U, n_act_b = res[0], res[1], res[2]
                g_results.append((k, n_act_b, U, gamma, res))
            g_results.sort(key=lambda item: (item[0], item[1], item[2]))
            picked_g = [g_results[0]]
            if max_g >= 2:
                by_b = min(g_results, key=lambda item: (item[1], item[0], item[2]))
                if by_b[3] != picked_g[0][3]:
                    picked_g.append(by_b)
                elif len(g_results) >= 2:
                    picked_g.append(g_results[1])

            for k, _, U, _, res in picked_g:
                _, _, _, A_hi, raw_rank, B_hi, theta = res
                for rho in _candidate_rhos(U, k, raw_rank, n0, max_rhos=max_r):
                    r_vals = [rho[raw_rank[a]] for a in range(N0)]
                    mod_k = 1 << k
                    t_vals = [0 if theta[b] == U else mod_k - rho[theta[b]] for b in range(N1)]
                    cand = _evaluate_split_config(
                        n,
                        w,
                        part2_steps,
                        S0,
                        S1,
                        k,
                        A_hi,
                        B_hi,
                        r_vals,
                        t_vals,
                    )
                    if cand is not None and (best_overall is None or cand[0] < best_overall[0]):
                        best_overall = cand

    return _emit_split_circuit(best_overall[1])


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
    if n == 6:
        return _build_n6()
    if n == 10:
        return _build_n10()
    if n <= 12:
        return _build_split(n)
    return _build_direct_arith(n)
