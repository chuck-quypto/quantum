"""Residual linear-shift + rank-compressed split lookup with (1+4)/(2+3) bilinear synthesis and in-place affine folding."""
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

    # Per-output plan (needs only base_anc ancillas)
    terms_list = [_factor_u2_row(h1[t], h2[t], h3[t]) for t in range(T)]
    t_per = base_anc + sum(len(ts) for ts in terms_list)
    plans.append({
        "kind": "split2_fwd_per",
        "u0_idx": u0_idx,
        "u1_idx": u1_idx,
        "v_indices": v_indices,
        "v_order": v_order,
        "v_parent": v_parent,
        "need_u01": need_u01,
        "g0": g0,
        "c1": c1,
        "c2": c2,
        "c3": c3,
        "terms_list": terms_list,
        "t_fwd": t_per,
        "anc_fwd": base_anc,
    })

    # Column-shared plan
    cols = [0, 1, 2] if need_u01 else [0, 1]
    h_cols = [h1, h2, h3]
    col_groups = {col: _col_basis_users(h_cols[col]) for col in cols}
    any_multi = any(len(users) >= 2 for col in cols for _, users in col_groups[col])
    t_col = base_anc + sum(len(col_groups[col]) for col in cols)
    anc_col = base_anc + (1 if any_multi else 0)
    if t_col < t_per or anc_col <= base_anc:
        plans.append({
            "kind": "split2_fwd_col",
            "u0_idx": u0_idx,
            "u1_idx": u1_idx,
            "v_indices": v_indices,
            "v_order": v_order,
            "v_parent": v_parent,
            "need_u01": need_u01,
            "cols": cols,
            "col_groups": col_groups,
            "g0": g0,
            "c1": c1,
            "c2": c2,
            "c3": c3,
            "t_fwd": t_col,
            "anc_fwd": anc_col,
        })
    return plans


def _apply_split2_fwd_per(c: ReversibleCircuit, q, y, anc, plan, extra=None):
    u0 = q[plan["u0_idx"]]
    u1 = q[plan["u1_idx"]]
    v_wires = [q[i] for i in plan["v_indices"]]
    v_order = plan["v_order"]
    v_parent = plan["v_parent"]
    need_u01 = plan["need_u01"]
    nv = len(v_order)
    M = len(y)
    E = len(extra) if extra is not None else 0
    targets = list(y) + (list(extra) if extra is not None else [])

    v_wire_of = _compute_v_basis(c, v_wires, anc, v_order, v_parent)
    if need_u01:
        c.and_compute(u0, u1, anc[nv])
        u_wires = [u0, u1, anc[nv]]
    else:
        u_wires = [u0, u1]

    terms_list = plan["terms_list"]
    g0, c1, c2, c3 = plan["g0"], plan["c1"], plan["c2"], plan["c3"]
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
            c.cx(u0, targets[t])
        if c2[t]:
            c.cx(u1, targets[t])
        if need_u01 and c3[t]:
            c.cx(anc[nv], targets[t])
        _xor_v_mask_to_target(c, g0[t], v_wire_of, targets[t])

    if need_u01:
        c.and_uncompute(u0, u1, anc[nv])
    _uncompute_v_basis(c, v_wires, anc, v_order, v_parent, v_wire_of)


def _apply_split2_fwd_col(c: ReversibleCircuit, q, y, anc, plan, extra=None):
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

    for col in plan["cols"]:
        u_w = u_wires[col]
        for hv, users in plan["col_groups"][col]:
            pv, v_others = _linear_v_setup(c, hv, v_wire_of)
            if len(users) == 1:
                c.ccx(u_w, pv, targets[users[0]])
            else:
                prod = anc[base_anc]
                c.and_compute(u_w, pv, prod)
                for t in users:
                    c.cx(prod, targets[t])
                c.and_uncompute(u_w, pv, prod)
            _linear_v_teardown(c, pv, v_others)

    g0, c1, c2, c3 = plan["g0"], plan["c1"], plan["c2"], plan["c3"]
    for t in range(M + E):
        if c1[t]:
            c.cx(u0, targets[t])
        if c2[t]:
            c.cx(u1, targets[t])
        if need_u01 and c3[t]:
            c.cx(anc[nv], targets[t])
        _xor_v_mask_to_target(c, g0[t], v_wire_of, targets[t])

    if need_u01:
        c.and_uncompute(u0, u1, anc[nv])
    _uncompute_v_basis(c, v_wires, anc, v_order, v_parent, v_wire_of)


def _plan_split2_bwd_pair(anf_y, M: int, m: int, u0_idx: int, u1_idx: int):
    v_indices, g0, g1, g2, g3 = _extract_split2_slices(anf_y, M, None, 0, m, u0_idx, u1_idx)
    mv = m - 2
    plans = []

    # Per-output plan with greedy row CNOT reduction on y
    g0_c, g1_c, g2_c, g3_c = list(g0), list(g1), list(g2), list(g3)
    row_cnots = []
    if M >= 2:
        improved = True
        while improved:
            improved = False
            for b in range(M):
                cb = max(0, len(_factor_u2_row(g1_c[b] & ~1, g2_c[b] & ~1, g3_c[b] & ~1)) - 1)
                if cb == 0:
                    continue
                best_a = -1
                best_c = cb
                for a in range(M):
                    if a == b:
                        continue
                    c_new = max(
                        0,
                        len(
                            _factor_u2_row(
                                (g1_c[b] ^ g1_c[a]) & ~1,
                                (g2_c[b] ^ g2_c[a]) & ~1,
                                (g3_c[b] ^ g3_c[a]) & ~1,
                            )
                        )
                        - 1,
                    )
                    if c_new < best_c:
                        best_c = c_new
                        best_a = a
                if best_a >= 0:
                    row_cnots.append((best_a, b))
                    g0_c[b] ^= g0_c[best_a]
                    g1_c[b] ^= g1_c[best_a]
                    g2_c[b] ^= g2_c[best_a]
                    g3_c[b] ^= g3_c[best_a]
                    improved = True

    c1_p = [g1_c[j] & 1 for j in range(M)]
    c2_p = [g2_c[j] & 1 for j in range(M)]
    c3_p = [g3_c[j] & 1 for j in range(M)]
    h1_p = [g1_c[j] & ~1 for j in range(M)]
    h2_p = [g2_c[j] & ~1 for j in range(M)]
    h3_p = [g3_c[j] & ~1 for j in range(M)]
    need_u01_p = any(g3_c[j] != 0 for j in range(M))
    all_v_p = 0
    for j in range(M):
        all_v_p |= g0_c[j] | h1_p[j] | h2_p[j] | h3_p[j]
    req_v_p = [vm for vm in range(1 << mv) if _popcount(vm) >= 2 and ((all_v_p >> vm) & 1)]
    v_order_p, v_parent_p = _v_basis_order(req_v_p, mv)
    base_anc_p = len(v_order_p) + (1 if need_u01_p else 0)
    terms_list = [_factor_u2_row(h1_p[j], h2_p[j], h3_p[j]) for j in range(M)]
    t_per = base_anc_p + sum(max(0, len(ts) - 1) for ts in terms_list)
    plans.append({
        "kind": "split2_bwd_per",
        "u0_idx": u0_idx,
        "u1_idx": u1_idx,
        "v_indices": v_indices,
        "v_order": v_order_p,
        "v_parent": v_parent_p,
        "need_u01": need_u01_p,
        "row_cnots": row_cnots,
        "g0": g0_c,
        "c1": c1_p,
        "c2": c2_p,
        "c3": c3_p,
        "terms_list": terms_list,
        "t_bwd": t_per,
        "anc_bwd": base_anc_p,
    })

    # Column-shared backward plan (on original g0..g3)
    c1_s = [g1[j] & 1 for j in range(M)]
    c2_s = [g2[j] & 1 for j in range(M)]
    c3_s = [g3[j] & 1 for j in range(M)]
    h1_s = [g1[j] & ~1 for j in range(M)]
    h2_s = [g2[j] & ~1 for j in range(M)]
    h3_s = [g3[j] & ~1 for j in range(M)]
    need_u01_s = any(g3[j] != 0 for j in range(M))
    all_v_s = 0
    for j in range(M):
        all_v_s |= g0[j] | h1_s[j] | h2_s[j] | h3_s[j]
    req_v_s = [vm for vm in range(1 << mv) if _popcount(vm) >= 2 and ((all_v_s >> vm) & 1)]
    v_order_s, v_parent_s = _v_basis_order(req_v_s, mv)
    base_anc_s = len(v_order_s) + (1 if need_u01_s else 0)
    cols = [0, 1, 2] if need_u01_s else [0, 1]
    h_cols = [h1_s, h2_s, h3_s]
    col_groups = {col: _col_basis_users(h_cols[col]) for col in cols}
    last_col = max(cols, key=lambda col: len(col_groups[col]))
    strip_cols = [col for col in cols if col != last_col]
    any_multi = any(len(users) >= 2 for col in strip_cols for _, users in col_groups[col])
    t_col = base_anc_s + sum(len(col_groups[col]) for col in strip_cols)
    anc_col = base_anc_s + (1 if any_multi else 0)
    if t_col < t_per or anc_col < base_anc_p:
        plans.append({
            "kind": "split2_bwd_col",
            "u0_idx": u0_idx,
            "u1_idx": u1_idx,
            "v_indices": v_indices,
            "v_order": v_order_s,
            "v_parent": v_parent_s,
            "need_u01": need_u01_s,
            "strip_cols": strip_cols,
            "last_col": last_col,
            "col_groups": col_groups,
            "h_last": h_cols[last_col],
            "g0": g0,
            "c1": c1_s,
            "c2": c2_s,
            "c3": c3_s,
            "t_bwd": t_col,
            "anc_bwd": anc_col,
        })
    return plans


def _apply_split2_bwd_per(c: ReversibleCircuit, q, y, anc, plan):
    u0 = q[plan["u0_idx"]]
    u1 = q[plan["u1_idx"]]
    v_wires = [q[i] for i in plan["v_indices"]]
    v_order = plan["v_order"]
    v_parent = plan["v_parent"]
    need_u01 = plan["need_u01"]
    nv = len(v_order)
    M = len(y)

    for a, b in plan["row_cnots"]:
        c.cx(y[a], y[b])

    v_wire_of = _compute_v_basis(c, v_wires, anc, v_order, v_parent)
    if need_u01:
        c.and_compute(u0, u1, anc[nv])
        u_wires = [u0, u1, anc[nv]]
    else:
        u_wires = [u0, u1]

    g0, c1, c2, c3 = plan["g0"], plan["c1"], plan["c2"], plan["c3"]
    terms_list = plan["terms_list"]
    for j in range(M):
        _xor_v_mask_to_target(c, g0[j], v_wire_of, y[j])
        if c1[j]:
            c.cx(u0, y[j])
        if c2[j]:
            c.cx(u1, y[j])
        if need_u01 and c3[j]:
            c.cx(anc[nv], y[j])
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

    if need_u01:
        c.and_uncompute(u0, u1, anc[nv])
    _uncompute_v_basis(c, v_wires, anc, v_order, v_parent, v_wire_of)


def _apply_split2_bwd_col(c: ReversibleCircuit, q, y, anc, plan):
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

    g0, c1, c2, c3 = plan["g0"], plan["c1"], plan["c2"], plan["c3"]
    for j in range(M):
        _xor_v_mask_to_target(c, g0[j], v_wire_of, y[j])
        if c1[j]:
            c.cx(u0, y[j])
        if c2[j]:
            c.cx(u1, y[j])
        if need_u01 and c3[j]:
            c.cx(anc[nv], y[j])

    for col in plan["strip_cols"]:
        u_w = u_wires[col]
        for hv, users in plan["col_groups"][col]:
            pv, v_others = _linear_v_setup(c, hv, v_wire_of)
            if len(users) == 1:
                c.ccx(u_w, pv, y[users[0]])
            else:
                prod = anc[base_anc]
                c.and_compute(u_w, pv, prod)
                for j in users:
                    c.cx(prod, y[j])
                c.and_uncompute(u_w, pv, prod)
            _linear_v_teardown(c, pv, v_others)

    u_last = u_wires[plan["last_col"]]
    h_last = plan["h_last"]
    for j in range(M):
        if h_last[j] != 0:
            pv, v_others = _linear_v_setup(c, h_last[j], v_wire_of)
            c.and_uncompute(u_last, pv, y[j])
            _linear_v_teardown(c, pv, v_others)

    if need_u01:
        c.and_uncompute(u0, u1, anc[nv])
    _uncompute_v_basis(c, v_wires, anc, v_order, v_parent, v_wire_of)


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
    elif kind == "split2_fwd_per":
        _apply_split2_fwd_per(c, q, y, anc, plan, extra=extra)
    elif kind == "split2_fwd_col":
        _apply_split2_fwd_col(c, q, y, anc, plan, extra=extra)


def _apply_bwd_plan(c: ReversibleCircuit, q, y, anc, plan):
    kind = plan["kind"]
    if kind == "noop":
        return
    if kind == "rref":
        _apply_pivot_anf_bwd(c, q, y, anc, plan)
    elif kind == "split1_bwd":
        _apply_split1_bwd(c, q, y, anc, plan)
    elif kind == "split2_bwd_per":
        _apply_split2_bwd_per(c, q, y, anc, plan)
    elif kind == "split2_bwd_col":
        _apply_split2_bwd_col(c, q, y, anc, plan)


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
        # Express lin_mask as XOR of wire_val[i]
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


def _unified_adder_info(stages, cin_wire, top_a):
    start = 0
    if cin_wire is None:
        while start < len(stages) and stages[start][1] is None:
            start += 1
    active = stages[start:]
    if not active:
        return 0, 0
    if len(active) == 1 and cin_wire is None and top_a is not None:
        return 0, 1
    cin_in_b = cin_wire is not None and any(b == cin_wire for _, b, _ in active)
    req = 0
    for s, (_, b_w, _) in enumerate(active):
        if (s == 0 and (cin_wire is None or cin_in_b)) or (b_w is None):
            req += 1
    return req, len(active)


def _unified_adder_cost(stages, cin_wire, top_a, avail_anc: int):
    req, n_st = _unified_adder_info(stages, cin_wire, top_a)
    if n_st == 0:
        return 0, 0
    if req == 0 and n_st == 1 and cin_wire is None and top_a is not None:
        return 1, 0
    if avail_anc < req:
        return None, req
    n_gid = min(n_st, avail_anc)
    return 2 * n_st - n_gid, req


def _apply_unified_adder(c: ReversibleCircuit, stages, cin_wire, top_a, top_b, anc):
    start = 0
    if cin_wire is None:
        while start < len(stages) and stages[start][1] is None:
            start += 1
    active = stages[start:]
    if not active:
        if top_a is not None:
            if cin_wire is not None:
                c.cx(cin_wire, top_a)
            if top_b is not None:
                c.cx(top_b, top_a)
        return
    if len(active) == 1 and cin_wire is None and top_a is not None:
        a_w, b_w, restore = active[0]
        c.ccx(a_w, b_w, top_a)
        if top_b is not None:
            c.cx(top_b, top_a)
        if not restore:
            c.cx(b_w, a_w)
        return

    n_st = len(active)
    cin_in_b = cin_wire is not None and any(b == cin_wire for _, b, _ in active)
    mandatory = []
    optional = []
    for s, (_, b_w, _) in enumerate(active):
        if (s == 0 and (cin_wire is None or cin_in_b)) or (b_w is None):
            mandatory.append(s)
        else:
            optional.append(s)

    use_gidney = [False] * n_st
    stage_anc = [-1] * n_st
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
    for s, (a_w, b_w, _) in enumerate(active):
        if prev_c is None:
            nc = stage_anc[s]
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
        c.cx(prev_c, top_a)
        if top_b is not None:
            c.cx(top_b, top_a)

    for s in range(n_st - 1, -1, -1):
        a_w, b_w, restore = active[s]
        pc, nc = carries[s]
        if pc is None:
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


def _profile_op_spec(n: int, addr, out, sign: int, shift: int, cin_bit):
    if shift >= 0:
        out_slice = out[shift:8]
        W = 8 - shift
        B = [addr[j] for j in range(min(n, W))]
    else:
        rsh = -shift
        out_slice = out[0:8]
        W = 8
        B = [addr[rsh + j] for j in range(min(max(0, n - rsh), 8))]
    cin_wire = addr[cin_bit] if (cin_bit is not None and cin_bit < n) else None
    return out_slice, W, B, cin_wire


def _profile_post_cost(n: int, ops, avail_anc: int):
    addr = list(range(n))
    out = list(range(n, n + 8))
    total_t = 0
    max_req = 0
    for sign, shift, cin_bit in ops:
        out_slice, W, B, cin_wire = _profile_op_spec(n, addr, out, sign, shift, cin_bit)
        if not B and cin_wire is None:
            continue
        if W == 1:
            continue
        stages = [(out_slice[j], B[j] if j < len(B) else None, False) for j in range(W - 1)]
        top_a = out_slice[W - 1]
        t_op, req_op = _unified_adder_cost(stages, cin_wire, top_a, avail_anc)
        if req_op > max_req:
            max_req = req_op
        if t_op is None:
            return None, max_req
        total_t += t_op
    return total_t, max_req


def _apply_profile_ops(c: ReversibleCircuit, addr, out, anc, ops):
    n = len(addr)
    for sign, shift, cin_bit in ops:
        out_slice, W, B, cin_wire = _profile_op_spec(n, addr, out, sign, shift, cin_bit)
        if not B and cin_wire is None:
            continue
        if W == 1:
            if B:
                c.cx(B[0], out_slice[0])
            if cin_wire is not None:
                c.cx(cin_wire, out_slice[0])
            continue
        if sign == -1:
            for q in out_slice:
                c.x(q)
        stages = [(out_slice[j], B[j] if j < len(B) else None, False) for j in range(W - 1)]
        top_a = out_slice[W - 1]
        top_b = B[W - 1] if len(B) >= W else None
        _apply_unified_adder(c, stages, cin_wire, top_a, top_b, anc)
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

    # Shift B_hi by constant K_b to minimize active bits in B_hi[0..w-2]
    if w >= 2:
        mask_lo = (1 << (w - 1)) - 1
        best_kb = 0
        best_bits = w
        for kb in range(1 << (w - 1)):
            or_val = 0
            for b in range(N1):
                or_val |= (B_hi[b] - kb) & mask_lo
            nb = _popcount(or_val)
            if nb < best_bits:
                best_bits = nb
                best_kb = kb
                if nb == 0:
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


def _candidate_rhos(U: int, k: int):
    if k == 0 or U == (1 << k):
        return [list(range(U))]
    mod_k = 1 << k
    if mod_k <= 8 and U in (mod_k - 1, mod_k - 2) and mod_k - U <= 2:
        combos = [list(c) for c in itertools.combinations(range(mod_k), U)]
        if len(combos) <= 8:
            return combos
    rhos = [list(range(U)), list(range(mod_k - U, mod_k))]
    if U >= 2:
        rhos.append(list(range(U - 1)) + [mod_k - 1])
    seen = []
    for r in rhos:
        if r not in seen:
            seen.append(r)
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


def _evaluate_split_config(
    n: int,
    w: int,
    z_offset: int,
    expand_info,
    profile_ops,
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

    # Identify purely affine bits of rank on q0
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

    # Identify active bits of B_hi[0..w-2] and affine bits of B_hi/t_reg on q1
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

    # Dummy stages for Part 1 adder cost calculation (only None vs non-None matters)
    active_b_set = set(active_b)
    add1_stages = [(0, 1, True) for _ in range(k)] + [
        (0, 1 if j in active_b_set else None, False) for j in range(w - 1)
    ]
    req_add1, n_st_add1 = _unified_adder_info(add1_stages, None, 0)
    _, req_post = _profile_post_cost(n, profile_ops, 32)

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
    max_anc_useful_s2 = max(pareto_s2[-1][0], pareto_s3[-1][0], n_st_add1)
    max_E = max(
        min_E,
        7 if profile_ops else 0,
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
        t_post, _ = _profile_post_cost(n, profile_ops, E)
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
                    "expand_info": expand_info,
                    "profile_ops": profile_ops,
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

    # Sweep 1: rank_non_aff + out[:w]
    _apply_fwd_plan(c, q0, rank_non_aff + out[:w], temp_s1, cfg["p1"], extra=None)

    # Sweep 2: bt_non_aff + optional out[w-1]
    _apply_fwd_plan(
        c,
        q1,
        bt_non_aff,
        temp_s2,
        cfg["p2"],
        extra=[out[w - 1]] if b_top_nonzero else None,
    )

    # In-place affine setup
    _apply_affine_setup(c, q0, aff0_ops)
    _apply_affine_setup(c, q1, aff1_ops)

    # Build logical wires for Part 1 adder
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

    # Part 1 Adder: out[:w] = (out[:w] + B_hi + carry(rank + t)) mod 2^w
    stages = [(rank_wires[j], t_wires[j], True) for j in range(k)] + [
        (out[j], b_wires[j], False) for j in range(w - 1)
    ]
    _apply_unified_adder(c, stages, None, out[w - 1], None, temp_s2)

    # In-place affine teardown
    _apply_affine_teardown(c, q1, aff1_ops)
    _apply_affine_teardown(c, q0, aff0_ops)

    # Sweep 3: uncompute bt_non_aff
    _apply_bwd_plan(c, q1, bt_non_aff, temp_s2, cfg["p3"])

    # Sweep 4: uncompute rank_non_aff
    _apply_bwd_plan(c, q0, rank_non_aff, temp_s1, cfg["p4"])

    # Expand out[:w] to out[0..7] = (D_hi + Delta(x)) mod 256
    expand_info = cfg["expand_info"]
    if expand_info is not None:
        v0, v1 = expand_info
        for j in range(1, 9 - w):
            if (v0 >> j) & 1:
                c.x(out[w - 1 + j])
            if ((v0 ^ v1) >> j) & 1:
                c.cx(out[w - 1], out[w - 1 + j])
        if v0 & 1:
            c.x(out[w - 1])

    # Part 2: add L(x) mod 256
    _apply_profile_ops(c, addr, out, extra_anc, cfg["profile_ops"])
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

    # Precompute circle alternating-run count & B-run gammas (shared across all profiles)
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
    base_shortlist = part_info[:10]

    # Linear-shift profiles: list of (sign, shift, cin_bit)
    profiles = [
        [],  # direct T_n split
        [(+1, 7, None), (+1, 5, None), (-1, 1, None)],  # 158*x
        [(+1, 7, None), (+1, 5, None), (-1, 1, None), (+1, -2, None)],  # 158*x + (x>>2)
    ]
    if n >= 6:
        profiles.append(
            [
                (+1, 7, None),
                (+1, 5, None),
                (-1, 1, None),
                (+1, -2, None),
                (-1, -5, 9 if n >= 10 else None),
            ]
        )

    best_overall = None

    for ops in profiles:
        L = _profile_L(n, ops)
        W = []
        for i in range(n):
            raw = (V[i] - (L[i] << 24)) & MASK32
            if raw >= (1 << 31):
                raw -= 1 << 32
            W.append(raw)

        if not ops:
            w = 8
            z_offset = D_hi
            expand_info = None
        else:
            pos_sum = sum(wi for wi in W if wi > 0)
            neg_sum = sum(wi for wi in W if wi < 0)
            d_min = (D_lo + neg_sum) // MOD24
            d_max = (D_lo + pos_sum) // MOD24
            span = d_max - d_min
            S_base = (D_hi + d_min) & 0xFF
            w = 8
            z_offset = D_hi
            expand_info = None
            for cand_w in range(1, 8):
                r0 = S_base & ((1 << (cand_w - 1)) - 1)
                if r0 + span < (1 << cand_w):
                    w = cand_w
                    z_offset = r0 - d_min
                    q0 = S_base >> (w - 1)
                    mod_hi = 1 << (9 - w)
                    v0 = q0 & (mod_hi - 1)
                    v1 = (q0 + 1) & (mod_hi - 1)
                    expand_info = (v0, v1)
                    break

        # Also shortlist partitions with small B_hi span for this profile
        b_ranked = []
        for idx, (k_est, m_alt, S0, S1, gammas) in enumerate(part_info):
            b_pos = sum(W[i] for i in S1 if W[i] > 0)
            b_neg = sum(W[i] for i in S1 if W[i] < 0)
            b_span = (b_pos - b_neg) // MOD24 + 1
            b_ranked.append((b_span, k_est, m_alt, idx))
        b_ranked.sort()
        chosen_indices = set(range(len(base_shortlist)))
        for _, _, _, idx in b_ranked[:4]:
            chosen_indices.add(idx)

        for idx in chosen_indices:
            _, _, S0, S1, gammas = part_info[idx]
            # Evaluate candidate gammas and keep the top 2 distinct ones
            g_results = []
            for gamma in gammas:
                res = _compress_residual(D_lo, W, S0, S1, gamma, w, z_offset)
                k, U, n_act_b = res[0], res[1], res[2]
                g_results.append((k, n_act_b, U, gamma, res))
            g_results.sort(key=lambda item: (item[0], item[1], item[2]))
            picked_g = [g_results[0]]
            by_b = min(g_results, key=lambda item: (item[1], item[0], item[2]))
            if by_b[3] != picked_g[0][3]:
                picked_g.append(by_b)

            for k, _, U, _, res in picked_g:
                _, _, _, A_hi, raw_rank, B_hi, theta = res
                for rho in _candidate_rhos(U, k):
                    r_vals = [rho[raw_rank[a]] for a in range(N0)]
                    mod_k = 1 << k
                    t_vals = [0 if theta[b] == U else mod_k - rho[theta[b]] for b in range(N1)]
                    cand = _evaluate_split_config(
                        n,
                        w,
                        z_offset,
                        expand_info,
                        ops,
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
    if n <= 12:
        return _build_split(n)
    return _build_direct_arith(n)
