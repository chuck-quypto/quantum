"""QROM via multi-batch partial-uncomputation temp-output recycling, full-system k1 null-shift reduction, and 1+2-vector quotient-collapse Dickson factorization."""
from itertools import combinations
import random
from qwb.referees.reversible import ReversibleCircuit

DATA = list(bytes.fromhex(
    "dcbe313831ce3d185145e97b79d2a335f7f945ac590d91d88e343585980c16d0"
    "df0da0498cf82c838d17bb77f8034c9418c84ebb16f5501e1e9695ef9d61332a"
    "8446e0fdd1f4b9fd2f9c7d5d729acb80d307cda8a1329b245e677003ac1e6a7a"
    "8a3319df725d7a9d7d374f78886258f4590a776d2112bc0c8b7ecf99e5bba655"
    "71f4bb44c20b64d594bf3228d6b69c47f7313858abb190ee773a49246b6a03fa"
    "b9ef337eb768c286570135a41fcbae60643e503a8126e3f053a9b70cf168fd66"
    "f7b008e07801d867e8823f28524980230d45b3d95556655aaea69d698fa18997"
    "09a47ecc80fe31e41f1301c791116513b66e68ff8430bfc416268fd9360d7469"
    "225febe20d8512b085fc47f7073f5eb47a1c3fecd2cda70806330a3dbc25c5cf"
    "e3e8afb54874c5892b2c4975cbce97d7a147be1590a3b8b4bdef2ae995650c01"
    "ace928c3e5c88af0d6483cc0531c29280c9ee193bb06942cc6bfbfafb9aee94c"
    "3536ef5f42923973e17a94b4bc400978ed75200b6885ccbd745635671d8ff589"
    "b576a08998581d25b4cf186267dfc8140f3443933b59b7a6a9eb45a32b724f9a"
    "aa4060c97ca576a1b32e5561c4f99813a34c7de5d722cabacd3b4a2ad1a2db0b"
    "98f413b27573cefdcc0cbbb95262a7986e390b9b52c77b6c61d50ca1d1b648bb"
    "ca633080c131842fef656a8b3c8e7f313a6f8096e182f4327e48c087b00d8c2d"
    "1d996d8c30fdf834eba2c657b982f29410b3a47aa03e9a06fda04ac729a26f3c"
    "db61f65e38986fa590ac3213c2d3d0725c8b3e3ff960f31cf37d50d211d2e013"
    "5a49913dfbf00703badefd46e5ba11066f579776408df39a51f69940f93827d1"
    "b8ecb90151b41ced8fb625676253d799250e2562bf5764caab9f66dd8b41fe4c"
    "9f2eadfce3874baf7b4a971b8cd5f1787107e5e3f0b2329e00236c4192b340a3"
    "3ff727d4cd7b92577839a785ad1138326357f2625b62968fed6d0a8dc59e81f6"
    "4ac9ff8772710a04176957918ff62896404f0762a9f9cc55fb32b9e1e648a2af"
    "634538bc1830b1f1f99007e9703b243e6a4d1a37ed122470e2bdf992f41bc4aa"
    "3c22b6ef2759be0d3c11691b417eb2be20911417d114dda148c03471bba19993"
    "a62a86bcb5b90cefaa2d1918a0b11576737eabe9639d4adf9c26df7e5b167e63"
    "e205a56d7e486afcbba3b9a57010a51958cd3dde8e53d76b699ca5924f8c52ed"
    "44deaa5c8b79a65d0dbf1aa69e24c1caa3c67d7c6702000a54fae020182936be"
    "9c14f2ee1aa4c2f725065d54e7ff614f3848a02538693dca2d009a117125b5fb"
    "f4a158a28724d60297e761cee8c490a11eeb99b897014068e793d5546603d1f6"
    "238012fb80deaa092d787176b1d1f88ec9efe08103063cf8abb82e96a31efd78"
    "9ed813e75417399d1761ec44b5b88385fb28ad36a3a5e6143c4f2a820ffe1594"
))

_popcount = int.bit_count if hasattr(int, "bit_count") else lambda x: bin(x).count("1")


def _build_anf(n: int, table: list[int]) -> ReversibleCircuit:
    N = 1 << n
    anf = list(table)
    for i in range(n):
        step = 1 << i
        for mask in range(N):
            if mask & step:
                anf[mask] ^= anf[mask ^ step]

    max_deg = 0
    for mask in range(1, N):
        if anf[mask]:
            deg = _popcount(mask)
            if deg > max_deg:
                max_deg = deg
    n_anc = max(0, max_deg - 1)

    c = ReversibleCircuit(n + 8 + n_anc)
    out = list(range(n, n + 8))
    anc = list(range(n + 8, n + 8 + n_anc))

    v0 = anf[0]
    for k in range(8):
        if (v0 >> k) & 1:
            c.x(out[k])

    full_mask = (1 << n) - 1

    def has_nonzero(start_bit: int, mask: int) -> bool:
        if anf[mask]:
            return True
        rem = full_mask ^ ((1 << start_bit) - 1)
        sub = rem
        while sub:
            if anf[mask | sub]:
                return True
            sub = (sub - 1) & rem
        return False

    def dfs(start_bit: int, mask: int, ctrl: int, depth: int) -> None:
        for i in range(start_bit, n):
            nm = mask | (1 << i)
            if not has_nonzero(i + 1, nm):
                continue
            if depth == 0:
                q = i
                val = anf[nm]
                if val:
                    for k in range(8):
                        if (val >> k) & 1:
                            c.cx(q, out[k])
                dfs(i + 1, nm, q, 1)
            else:
                q = anc[depth - 1]
                c.and_compute(ctrl, i, q)
                val = anf[nm]
                if val:
                    for k in range(8):
                        if (val >> k) & 1:
                            c.cx(q, out[k])
                dfs(i + 1, nm, q, depth + 1)
                c.and_uncompute(ctrl, i, q)

    dfs(0, 0, -1, 0)
    return c


def _gf2_rank(vecs: list[int], width: int) -> int:
    piv = [0] * width
    rk = 0
    for v in vecs:
        while v:
            p = v.bit_length() - 1
            b = piv[p]
            if b:
                v ^= b
            else:
                piv[p] = v
                rk += 1
                break
    return rk


def _gf2_rank_le(vecs: list[int], width: int, max_rk: int) -> int:
    piv = [0] * width
    rk = 0
    for v in vecs:
        while v:
            p = v.bit_length() - 1
            b = piv[p]
            if b:
                v ^= b
            else:
                rk += 1
                if rk > max_rk:
                    return rk
                piv[p] = v
                break
    return rk


def _extract_basis(vecs: list[int], width: int) -> list[int]:
    piv = [0] * width
    basis = []
    for orig in vecs:
        v = orig
        while v:
            p = v.bit_length() - 1
            b = piv[p]
            if b:
                v ^= b
            else:
                piv[p] = v
                basis.append(orig)
                break
    return basis


def _build_pivots(vecs: list[int], width: int) -> list[int]:
    piv = [0] * width
    for v in vecs:
        while v:
            p = v.bit_length() - 1
            b = piv[p]
            if b:
                v ^= b
            else:
                piv[p] = v
                break
    return piv


def _basis_mod(vecs: list[int], mod_pivs: list[int], width: int) -> list[int]:
    piv = list(mod_pivs)
    res = []
    for orig in vecs:
        v = orig
        while v:
            p = v.bit_length() - 1
            b = piv[p]
            if b:
                v ^= b
            else:
                piv[p] = v
                res.append(orig)
                break
    return res


def _mat_vec(mat: list[int], x: int) -> int:
    res = 0
    t = x
    while t:
        lsb = t & -t
        res ^= mat[lsb.bit_length() - 1]
        t ^= lsb
    return res


def _comb(basis: list[int], mask: int) -> int:
    res = 0
    t = mask
    while t:
        lsb = t & -t
        res ^= basis[lsb.bit_length() - 1]
        t ^= lsb
    return res


def _analyze_sym_matrix(mat: list[int], M: int):
    rows = list(mat)
    ops = [1 << i for i in range(M)]
    piv_row = 0
    pivot_cols = []
    for col in range(M):
        bit = 1 << col
        found = -1
        for r in range(piv_row, M):
            if rows[r] & bit:
                found = r
                break
        if found == -1:
            continue
        if found != piv_row:
            rows[piv_row], rows[found] = rows[found], rows[piv_row]
            ops[piv_row], ops[found] = ops[found], ops[piv_row]
        pr = rows[piv_row]
        po = ops[piv_row]
        for r in range(M):
            if r != piv_row and (rows[r] & bit):
                rows[r] ^= pr
                ops[r] ^= po
        pivot_cols.append(col)
        piv_row += 1
    rank = piv_row
    return rank, ops[rank:], ops[:rank], pivot_cols


def _solve_sym_rhs(analysis, u: int) -> int:
    rank, _, rref_ops, pcols = analysis
    x = 0
    for i in range(rank):
        if _popcount(rref_ops[i] & u) & 1:
            x |= 1 << pcols[i]
    return x


def _nullspace_basis(vecs: list[int], width: int) -> list[int]:
    rows = []
    piv_cols = []
    for v in vecs:
        for r_val, pcol in zip(rows, piv_cols):
            if (v >> pcol) & 1:
                v ^= r_val
        if v:
            pcol = (v & -v).bit_length() - 1
            bit = 1 << pcol
            for i in range(len(rows)):
                if rows[i] & bit:
                    rows[i] ^= v
            rows.append(v)
            piv_cols.append(pcol)
    piv_set = set(piv_cols)
    basis = []
    for f in range(width):
        if f in piv_set:
            continue
        b = 1 << f
        fbit = 1 << f
        for r_val, pcol in zip(rows, piv_cols):
            if r_val & fbit:
                b |= 1 << pcol
        basis.append(b)
    return basis


def _intersect_subspaces(B1: list[int], B2: list[int], M: int) -> list[int]:
    if not B1 or not B2:
        return []
    piv = [0] * M
    for v in B2:
        while v:
            p = v.bit_length() - 1
            b = piv[p]
            if b:
                v ^= b
            else:
                piv[p] = v
                break
    piv1 = [0] * M
    orig1 = [0] * M
    res = []
    res_piv = [0] * M
    for v in B1:
        r = v
        o = v
        while r:
            p = r.bit_length() - 1
            b = piv[p]
            if b:
                r ^= b
            else:
                b1 = piv1[p]
                if b1:
                    r ^= b1
                    o ^= orig1[p]
                else:
                    piv1[p] = r
                    orig1[p] = o
                    break
        if r == 0 and o:
            w = o
            while w:
                p = w.bit_length() - 1
                b = res_piv[p]
                if b:
                    w ^= b
                else:
                    res_piv[p] = w
                    res.append(o)
                    break
    return res


def _restrict_basis_orth(B: list[int], constraints: list[int]) -> list[int]:
    if not B or not constraints:
        return B
    d = len(B)
    c_rows = []
    for k in constraints:
        row = 0
        for i, bv in enumerate(B):
            if _popcount(k & bv) & 1:
                row |= 1 << i
        if row:
            c_rows.append(row)
    if not c_rows:
        return B
    coeffs = _nullspace_basis(c_rows, d)
    return [_comb(B, mask) for mask in coeffs]


def _restrict_with_preimages(V: list[int], X: list[int], constraints: list[int]):
    if not V or not constraints:
        return V, X
    d = len(V)
    c_rows = []
    for k in constraints:
        row = 0
        for i, bv in enumerate(V):
            if _popcount(k & bv) & 1:
                row |= 1 << i
        if row:
            c_rows.append(row)
    if not c_rows:
        return V, X
    coeffs = _nullspace_basis(c_rows, d)
    return [_comb(V, mask) for mask in coeffs], [_comb(X, mask) for mask in coeffs]


def _image_basis(mat: list[int], vecs: list[int], M: int, constraints: list[int] | None = None) -> list[int]:
    if not vecs:
        return []
    imgs = []
    piv = [0] * M
    for x in vecs:
        y = _mat_vec(mat, x)
        v = y
        while v:
            p = v.bit_length() - 1
            pb = piv[p]
            if pb:
                v ^= pb
            else:
                piv[p] = v
                imgs.append(y)
                break
    if not imgs or not constraints:
        return imgs
    return _restrict_basis_orth(imgs, constraints)


def _image_basis_with_preimages(mat: list[int], vecs: list[int], M: int, constraints: list[int] | None = None):
    if not vecs:
        return [], []
    imgs = []
    pres = []
    piv = [0] * M
    for x in vecs:
        y = _mat_vec(mat, x)
        v = y
        while v:
            p = v.bit_length() - 1
            pb = piv[p]
            if pb:
                v ^= pb
            else:
                piv[p] = v
                imgs.append(y)
                pres.append(x)
                break
    if not imgs or not constraints:
        return imgs, pres
    return _restrict_with_preimages(imgs, pres, constraints)


def _solve_all_ones(m_rows: list[int]):
    piv_rows = []
    piv_rhs = []
    piv_cols = []
    for row in m_rows:
        rhs = 1
        for pr, prhs, pcol in zip(piv_rows, piv_rhs, piv_cols):
            if (row >> pcol) & 1:
                row ^= pr
                rhs ^= prhs
        if row == 0:
            if rhs:
                return None
            continue
        pcol = (row & -row).bit_length() - 1
        bit = 1 << pcol
        for i in range(len(piv_rows)):
            if piv_rows[i] & bit:
                piv_rows[i] ^= row
                piv_rhs[i] ^= rhs
        piv_rows.append(row)
        piv_rhs.append(rhs)
        piv_cols.append(pcol)
    alpha = 0
    for prhs, pcol in zip(piv_rhs, piv_cols):
        if prhs:
            alpha |= 1 << pcol
    return alpha


def _invert_nxn(rows: list[int], n_out: int) -> list[int]:
    r = list(rows)
    inv = [1 << i for i in range(n_out)]
    for col in range(n_out):
        bit = 1 << col
        piv = -1
        for i in range(col, n_out):
            if r[i] & bit:
                piv = i
                break
        if piv != col:
            r[col], r[piv] = r[piv], r[col]
            inv[col], inv[piv] = inv[piv], inv[col]
        rc = r[col]
        ic = inv[col]
        for i in range(n_out):
            if i != col and (r[i] & bit):
                r[i] ^= rc
                inv[i] ^= ic
    return inv


def _apply_uv_mat(mat: list[int], u: int, v: int) -> None:
    t = u
    while t:
        lsb = t & -t
        mat[lsb.bit_length() - 1] ^= v
        t ^= lsb
    t = v
    while t:
        lsb = t & -t
        mat[lsb.bit_length() - 1] ^= u
        t ^= lsb


def _phi_sum(A: list[list[int]], M: int) -> int:
    m = len(A)
    if m == 0:
        return 0
    if m == 1:
        return _gf2_rank(A[0], M)
    if m > 4:
        return _min_rank_basis_locked(A, M, 0)[2]
    num = 1 << m
    combos = [None] * num
    combos[0] = [0] * M
    total = 0
    for mask in range(1, num):
        lsb = mask & -mask
        idx = lsb.bit_length() - 1
        prev = combos[mask ^ lsb]
        Ab = A[idx]
        mat = [prev[r] ^ Ab[r] for r in range(M)]
        combos[mask] = mat
        total += _gf2_rank(mat, M)
    return total


def _build_proj_forms_ans(basis: list[int], target_ans: list) -> list[list[int]]:
    d = len(basis)
    forms = []
    for an in target_ans:
        C = [0] * d
        for p in range(d):
            xp = _solve_sym_rhs(an, basis[p])
            row = 0
            for q in range(p + 1, d):
                if _popcount(xp & basis[q]) & 1:
                    row |= 1 << q
                    C[q] |= 1 << p
            C[p] |= row
        forms.append(C)
    return forms


def _build_preimage_form(V: list[int], X: list[int]) -> list[int]:
    d = len(V)
    C = [0] * d
    for p in range(d):
        xp = X[p]
        row = 0
        for q in range(p + 1, d):
            if _popcount(xp & V[q]) & 1:
                row |= 1 << q
                C[q] |= 1 << p
        C[p] |= row
    return C


def _build_preimage_lookahead(X: list[int], mat_next: list[int]) -> list[int]:
    d = len(X)
    mxs = [_mat_vec(mat_next, x) for x in X]
    C = [0] * d
    for p in range(d):
        mxp = mxs[p]
        row = 0
        for q in range(p + 1, d):
            if _popcount(mxp & X[q]) & 1:
                row |= 1 << q
                C[q] |= 1 << p
        C[p] |= row
    return C


def _build_lookahead_form(basis: list[int], an_cur, mat_next: list[int]) -> list[int]:
    xs = [_solve_sym_rhs(an_cur, b) for b in basis]
    return _build_preimage_lookahead(xs, mat_next)


def _find_uv_from_forms(basis: list[int], forms: list[list[int]], rng: random.Random):
    d = len(basis)
    if d < 2 or not forms:
        return None
    if len(forms) == 1:
        C = forms[0]
        for p in range(d):
            if C[p]:
                q = (C[p] & -C[p]).bit_length() - 1
                u, v = basis[p], basis[q]
                if u and v and u != v:
                    return u, v
        return None
    if d <= 6:
        cands = list(range(1, 1 << d))
    else:
        cands = [1 << i for i in range(d)]
        extra = min(64, (1 << min(d, 12)) - 1)
        for _ in range(extra):
            cands.append(rng.randrange(1, 1 << d))
    for alpha in cands:
        m_rows = []
        ok = True
        for C in forms:
            row = 0
            t = alpha
            while t:
                lsb = t & -t
                row ^= C[lsb.bit_length() - 1]
                t ^= lsb
            if row == 0:
                ok = False
                break
            m_rows.append(row)
        if not ok:
            continue
        beta = _solve_all_ones(m_rows)
        if beta is None or beta == 0 or beta == alpha:
            continue
        u = _comb(basis, alpha)
        v = _comb(basis, beta)
        if u and v and u != v:
            return u, v
    return None


def _find_uv_shielded(B_F: list[int], B_u: list[int], target_ans: list, rng: random.Random):
    du = len(B_u)
    df = len(B_F)
    if du == 0 or df < 2 or not target_ans:
        return None
    R = []
    for an in target_ans:
        rows = []
        for u0 in B_u:
            x = _solve_sym_rhs(an, u0)
            row = 0
            for q, v0 in enumerate(B_F):
                if _popcount(x & v0) & 1:
                    row |= 1 << q
            rows.append(row)
        R.append(rows)
    if du <= 5:
        cands = list(range(1, 1 << du))
    else:
        cands = [1 << i for i in range(du)]
        for _ in range(32):
            cands.append(rng.randrange(1, 1 << du))
    for alpha in cands:
        m_rows = []
        ok = True
        for rows in R:
            row = 0
            t = alpha
            while t:
                lsb = t & -t
                row ^= rows[lsb.bit_length() - 1]
                t ^= lsb
            if row == 0:
                ok = False
                break
            m_rows.append(row)
        if not ok:
            continue
        beta = _solve_all_ones(m_rows)
        if beta is None or beta == 0:
            continue
        u = _comb(B_u, alpha)
        v = _comb(B_F, beta)
        if u and v and u != v:
            return u, v
    return None


def _add_eqs(piv_row: list[int], piv_rhs: list[int], eqs: list[tuple[int, int]]) -> bool:
    added = []
    for eq, rhs in eqs:
        v = eq
        r = rhs
        while v:
            p = v.bit_length() - 1
            pr = piv_row[p]
            if pr:
                v ^= pr
                r ^= piv_rhs[p]
            else:
                piv_row[p] = v
                piv_rhs[p] = r
                added.append(p)
                break
        else:
            if r:
                for p in added:
                    piv_row[p] = 0
                    piv_rhs[p] = 0
                return False
    return True


def _extract_v_sol(piv_row: list[int], piv_rhs: list[int], M_ext: int, avoid_u: int) -> int:
    def solve_with_free(free_mask: int) -> int:
        sol = 0
        for p in range(M_ext):
            pr = piv_row[p]
            if pr:
                if (_popcount((pr ^ (1 << p)) & sol) & 1) ^ piv_rhs[p]:
                    sol |= 1 << p
            elif (free_mask >> p) & 1:
                sol |= 1 << p
        return sol

    sol = solve_with_free(0)
    if sol and sol != avoid_u:
        return sol
    free_bits = [p for p in range(M_ext) if piv_row[p] == 0]
    for f in free_bits[:4]:
        sol = solve_with_free(1 << f)
        if sol and sol != avoid_u:
            return sol
    if len(free_bits) >= 2:
        sol = solve_with_free((1 << free_bits[0]) | (1 << free_bits[1]))
        if sol and sol != avoid_u:
            return sol
    return 0


def _solve_v_given_u(
    u: int,
    hw: list[int],
    an: list,
    M_ext: int,
    forbidden_ker: list[int],
    x_matched: int | None,
    matched_set: set[int],
    must_rep: int | None,
    rep_st: int | None,
    prefer_low_rank: bool = False,
    pipe_cands: list[int] | None = None,
):
    if not u:
        return None
    if forbidden_ker and any(_popcount(u & fk) & 1 for fk in forbidden_ker):
        return None

    in_u = []
    out_u = []
    for s in hw:
        if s in matched_set:
            in_u.append(s)
        elif not any(_popcount(u & k) & 1 for k in an[s][1]):
            in_u.append(s)
        else:
            out_u.append(s)

    if must_rep is not None and must_rep not in in_u:
        return None

    piv_row = [0] * M_ext
    piv_rhs = [0] * M_ext

    if forbidden_ker:
        if not _add_eqs(piv_row, piv_rhs, [(fk, 0) for fk in forbidden_ker]):
            return None

    if x_matched is not None:
        if not _add_eqs(piv_row, piv_rhs, [(x_matched, 1)]):
            return None

    committed = set()
    if must_rep is not None:
        ym = x_matched if must_rep in matched_set else _solve_sym_rhs(an[must_rep], u)
        eqs_m = [(k, 0) for k in an[must_rep][1]] + [(ym, 1)]
        if not _add_eqs(piv_row, piv_rhs, eqs_m):
            return None
        committed.add(must_rep)

    if rep_st is not None and rep_st in out_u:
        eqs_sh0 = [(k, 0) for k in an[rep_st][1]]
        if not _add_eqs(piv_row, piv_rhs, eqs_sh0):
            eqs_sh1 = [(k, _popcount(u & k) & 1) for k in an[rep_st][1]]
            if not _add_eqs(piv_row, piv_rhs, eqs_sh1):
                return None
        committed.add(rep_st)

    rem_items = []
    for s in in_u:
        if s in committed:
            continue
        cost = len(an[s][1]) + (0 if s in matched_set else 1)
        rk_key = an[s][0] if prefer_low_rank else -an[s][0]
        rem_items.append((cost, 0 if s in matched_set else 1, rk_key, s, True))
    for s in out_u:
        if s in committed:
            continue
        cost = len(an[s][1])
        rk_key = an[s][0] if prefer_low_rank else -an[s][0]
        rem_items.append((cost, 0, rk_key, s, False))
    rem_items.sort()

    for _, _, _, s, is_in in rem_items:
        if is_in:
            ys = x_matched if s in matched_set else _solve_sym_rhs(an[s], u)
            eqs = [(k, 0) for k in an[s][1]]
            if s not in matched_set:
                eqs.append((ys, 1))
            _add_eqs(piv_row, piv_rhs, eqs)
        else:
            eqs0 = [(k, 0) for k in an[s][1]]
            if not _add_eqs(piv_row, piv_rhs, eqs0):
                eqs1 = [(k, _popcount(u & k) & 1) for k in an[s][1]]
                _add_eqs(piv_row, piv_rhs, eqs1)

    if pipe_cands:
        for vc in pipe_cands:
            if not vc or vc == u:
                continue
            ok = True
            for p in range(M_ext):
                pr = piv_row[p]
                if pr and ((_popcount(pr & vc) & 1) != piv_rhs[p]):
                    ok = False
                    break
            if ok:
                return vc, True

    v = _extract_v_sol(piv_row, piv_rhs, M_ext, u)
    if not v:
        return None
    return v, False


def _delta_rank_one(an_s, u: int, v: int) -> int:
    rk, ker, _, _ = an_s
    if rk == 0:
        return 2
    u_in = not any(_popcount(u & k) & 1 for k in ker)
    v_in = not any(_popcount(v & k) & 1 for k in ker)
    if u_in and v_in:
        x = _solve_sym_rhs(an_s, u)
        return -2 if (_popcount(x & v) & 1) else 0
    if u_in or v_in:
        return 0
    uv = u ^ v
    if not any(_popcount(uv & k) & 1 for k in ker):
        return 0
    return 2


def _decompose_full_coset(
    A_init: list[list[int]],
    M_ext: int,
    locked_k: int,
    M_base: int,
    mode: str,
    rng: random.Random,
):
    """GL(m, 2)-invariant full-coset Phi-descent with 1-vector and 2-vector quotient-collapse ladder for m <= 4."""
    m = len(A_init)
    lin_orig = [0] * m
    stage_ops = [[] for _ in range(locked_k + 1)]

    if m == 1:
        mat = list(A_init[0])
        while True:
            p = -1
            for i in range(M_ext):
                if mat[i]:
                    p = i
                    break
            if p == -1:
                break
            q = (mat[p] & -mat[p]).bit_length() - 1
            u = mat[p]
            v = mat[q]
            _apply_uv_mat(mat, u, v)
            lin_orig[0] ^= u & v
            stage_ops[0].append((u, v, [0]))
        return stage_ops, lin_orig

    N_S = 1 << m
    C = [None] * N_S
    C[0] = [0] * M_ext
    for s in range(1, N_S):
        lsb = s & -s
        idx = lsb.bit_length() - 1
        prev = C[s ^ lsb]
        Aj = A_init[idx]
        C[s] = [prev[r] ^ Aj[r] for r in range(M_ext)]
    an = [None] + [_analyze_sym_matrix(C[s], M_ext) for s in range(1, N_S)]

    def emit_step(u: int, v: int, W: int, cur_stage: int) -> None:
        for s in range(1, N_S):
            if _popcount(s & W) & 1:
                _apply_uv_mat(C[s], u, v)
                an[s] = _analyze_sym_matrix(C[s], M_ext)
        W_list = [j for j in range(m) if (W >> j) & 1]
        uv_diag = u & v
        for j in W_list:
            lin_orig[j] ^= uv_diag
        stage_ops[cur_stage].append((u, v, W_list))

    def get_quotient_state():
        Z = [0] + [s for s in range(1, N_S) if an[s][0] == 0]
        z_size = len(Z)
        if z_size == N_S:
            return 0, [], [], {}, {}
        dim_z = z_size.bit_length() - 1
        m_eff = m - dim_z
        z_basis = _extract_basis(Z[1:], m)
        allowed_W = [
            W for W in range(1, N_S)
            if all((_popcount(W & zb) & 1) == 0 for zb in z_basis)
        ]
        canon = {}
        reps = []
        for s in range(1, N_S):
            mn = min(s ^ z for z in Z)
            canon[s] = mn
            if mn == s and mn != 0:
                reps.append(s)
        HW_reps = {W: [s for s in reps if _popcount(s & W) & 1] for W in allowed_W}
        return m_eff, reps, allowed_W, canon, HW_reps

    def solve_stage(cur_stage: int, forbidden_ker: list[int], target_bit: int | None) -> None:
        min_phi_ever = sum(an[s][0] for s in range(1, N_S))
        stagnation = 0
        collapse_target = None
        side_steps = 0
        pref_low = (mode == "anchor_phi")

        while True:
            if target_bit is not None and an[1 << target_bit][0] == 0:
                break
            m_eff, reps, allowed_W, canon, HW_reps = get_quotient_state()
            if m_eff == 0:
                break

            rep_st = canon[1 << target_bit] if target_bit is not None else None
            mult = 1 << (m - m_eff)
            cur_phi = sum(an[s][0] for s in reps) * mult
            if cur_phi < min_phi_ever:
                min_phi_ever = cur_phi
                stagnation = 0
                collapse_target = None

            if m_eff == 1:
                s0 = reps[0]
                W0 = allowed_W[0]
                mat = C[s0]
                p = -1
                for i in range(M_ext):
                    if mat[i]:
                        p = i
                        break
                q = (mat[p] & -mat[p]).bit_length() - 1
                emit_step(mat[p], mat[q], W0, cur_stage)
                continue

            if collapse_target is not None and collapse_target not in reps:
                collapse_target = None
                stagnation = 0
                min_phi_ever = cur_phi

            must_rep = rep_st if (target_bit is not None and (mode == "strict_lock" or side_steps >= 6)) else collapse_target

            if m_eff == 2:
                cand_Ws = list(allowed_W)
                if must_rep is not None:
                    cand_Ws = [W for W in cand_Ws if must_rep in HW_reps[W]]
                cand_Ws.sort(key=lambda W: -(an[HW_reps[W][0]][0] + an[HW_reps[W][1]][0]))
                chosen = None
                for W in cand_Ws:
                    a, b = HW_reps[W]
                    c_rep = [s for s in reps if s != a and s != b][0]
                    V, X = _image_basis_with_preimages(C[a], an[c_rep][1], M_ext, forbidden_ker)
                    if len(V) >= 2:
                        F_a = _build_preimage_form(V, X)
                        uv = _find_uv_from_forms(V, [F_a], rng)
                        if uv is not None:
                            chosen = (uv[0], uv[1], W)
                            break
                if chosen is None:
                    for W in cand_Ws:
                        a, b = HW_reps[W]
                        c_rep = [s for s in reps if s != a and s != b][0]
                        B_ab = _nullspace_basis(an[a][1] + an[b][1] + forbidden_ker, M_ext)
                        if len(B_ab) < 2:
                            continue
                        for x in an[c_rep][1]:
                            u = _mat_vec(C[a], x)
                            if not u:
                                continue
                            if forbidden_ker and any(_popcount(u & fk) & 1 for fk in forbidden_ker):
                                continue
                            for v in B_ab:
                                if (_popcount(x & v) & 1) and u != v:
                                    chosen = (u, v, W)
                                    break
                            if chosen is not None:
                                break
                        if chosen is not None:
                            break
                if chosen is None:
                    for W in cand_Ws:
                        a, b = HW_reps[W]
                        B_ab = _nullspace_basis(an[a][1] + an[b][1] + forbidden_ker, M_ext)
                        if len(B_ab) < 2:
                            continue
                        Fa, Fb = _build_proj_forms_ans(B_ab, [an[a], an[b]])
                        uv = None
                        if len(B_ab) >= 5:
                            Fla = _build_lookahead_form(B_ab, an[a], C[b])
                            Flb = _build_lookahead_form(B_ab, an[b], C[a])
                            uv = _find_uv_from_forms(B_ab, [Fa, Fb, Fla, Flb], rng)
                        if uv is None and len(B_ab) >= 4:
                            Flb = _build_lookahead_form(B_ab, an[b], C[a])
                            uv = _find_uv_from_forms(B_ab, [Fa, Fb, Flb], rng)
                        if uv is None:
                            uv = _find_uv_from_forms(B_ab, [Fa, Fb], rng)
                        if uv is not None:
                            chosen = (uv[0], uv[1], W)
                            break
                if chosen is not None:
                    emit_step(chosen[0], chosen[1], chosen[2], cur_stage)
                    continue
                s_fb = rep_st if rep_st is not None else min(reps, key=lambda s: (an[s][0], s))
                W_fb = [W for W in allowed_W if s_fb in HW_reps[W]][0]
                B_fb = _nullspace_basis(an[s_fb][1] + forbidden_ker, M_ext)
                uv = _find_uv_from_forms(B_fb, _build_proj_forms_ans(B_fb, [an[s_fb]]), rng)
                if uv is None:
                    mat = C[s_fb]
                    p = -1
                    for i in range(M_ext):
                        if mat[i]:
                            p = i
                            break
                    q = (mat[p] & -mat[p]).bit_length() - 1
                    uv = (mat[p], mat[q])
                emit_step(uv[0], uv[1], W_fb, cur_stage)
                continue

            # m_eff == 3 or 4: 1-Vector + 2-Vector Universal Quotient-Collapse Ladder + Full-Coset Phi-Descent
            K_common = an[reps[0]][1]
            for sr in reps[1:]:
                if not K_common:
                    break
                K_common = _intersect_subspaces(K_common, an[sr][1], M_ext)
            com_pivs = _build_pivots(K_common, M_ext)

            best_cand = None  # (key, dphi, md, lvl, u, v, W)
            full_drop = -(1 << m)

            def consider(u: int, v: int, W_hint: int, rung_level: int, m_drop: int) -> bool:
                nonlocal best_cand
                if not u or not v or u == v:
                    return False
                if forbidden_ker and any((_popcount(u & fk) & 1) or (_popcount(v & fk) & 1) for fk in forbidden_ker):
                    return False
                deltas = {s: _delta_rank_one(an[s], u, v) for s in reps}
                for W2 in allowed_W:
                    hw2 = HW_reps[W2]
                    if must_rep is not None:
                        if must_rep not in hw2 or deltas[must_rep] != -2:
                            continue
                    elif rep_st is not None:
                        if rep_st in hw2 and deltas[rep_st] > 0:
                            continue
                    dphi = sum(deltas[s] for s in hw2) * mult
                    lvl = rung_level if W2 == W_hint else 0
                    md = m_drop if W2 == W_hint else 0
                    if mode == "collapse_chain":
                        key = (dphi - 6 * md - 4 * lvl, -md, -lvl, dphi)
                    elif mode == "strict_phi":
                        key = (dphi, -md, -lvl, 0)
                    elif mode == "anchor_phi":
                        min_r_hit = min((an[s][0] for s in hw2 if deltas[s] == -2), default=M_ext)
                        key = (dphi - 3 * md - 2 * lvl, min_r_hit, -md, -lvl)
                    else:
                        key = (dphi - 4 * md - 2 * lvl, -md, -lvl, dphi)
                    if rep_st is not None and rep_st in hw2 and deltas[rep_st] == -2:
                        key = (key[0] - 2, key[1], key[2], key[3])
                    if best_cand is None or key < best_cand[0]:
                        best_cand = (key, dphi, md, lvl, u, v, W2)
                return best_cand is not None and best_cand[1] == full_drop and best_cand[2] >= 2

            def do_emit_best() -> None:
                nonlocal side_steps
                u_b, v_b, W_b = best_cand[4], best_cand[5], best_cand[6]
                hit_st = (rep_st is not None) and (rep_st in HW_reps[W_b]) and (_delta_rank_one(an[rep_st], u_b, v_b) == -2)
                emit_step(u_b, v_b, W_b, cur_stage)
                if rep_st is not None:
                    side_steps = 0 if hit_st else (side_steps + 1)

            # RUNG TOP: Full Quotient Collapse (2-vector M_eff -= 2, and 1-vector M_eff -= 1)
            top_hit = False
            top_1vec = []
            for W in allowed_W:
                if must_rep is not None and must_rep not in HW_reps[W]:
                    continue
                U_W = [s for s in reps if (_popcount(s & W) & 1) == 0]
                if m_eff == 3:
                    K_unch = _intersect_subspaces(an[U_W[0]][1], an[U_W[1]][1], M_ext)
                else:
                    t0 = U_W[0]
                    t1 = U_W[1]
                    t2 = next(t for t in U_W[2:] if t != (t0 ^ t1))
                    K_01 = _intersect_subspaces(an[t0][1], an[t1][1], M_ext)
                    K_unch = _intersect_subspaces(K_01, an[t2][1], M_ext) if K_01 else []
                if not K_unch:
                    continue
                K_unch_nc = _basis_mod(K_unch, com_pivs, M_ext)
                if not K_unch_nc:
                    continue
                s0 = HW_reps[W][0]
                if len(K_unch_nc) >= 2:
                    V, X = _image_basis_with_preimages(C[s0], K_unch_nc, M_ext, forbidden_ker)
                    if len(V) >= 2:
                        F0 = _build_preimage_form(V, X)
                        uv = _find_uv_from_forms(V, [F0], rng)
                        if uv is not None:
                            if consider(uv[0], uv[1], W, 4, 2):
                                top_hit = True
                                break
                top_1vec.append((W, s0, U_W, K_unch_nc))

            if top_hit:
                do_emit_best()
                continue

            if top_1vec:
                for W, s0, U_W, K_unch_nc in top_1vec:
                    hw = HW_reps[W]
                    hw_set = set(hw)
                    pipe_cands = []
                    for tu in U_W[:4]:
                        ky = _basis_mod(an[tu][1], com_pivs, M_ext)
                        for y in ky[:2]:
                            vc = _mat_vec(C[s0], y)
                            if vc:
                                pipe_cands.append(vc)
                            if len(pipe_cands) >= 8:
                                break
                        if len(pipe_cands) >= 8:
                            break
                    for x in K_unch_nc[:3]:
                        u = _mat_vec(C[s0], x)
                        res = _solve_v_given_u(
                            u, hw, an, M_ext, forbidden_ker, x, hw_set,
                            must_rep, rep_st, prefer_low_rank=pref_low, pipe_cands=pipe_cands,
                        )
                        if res is not None:
                            v, piped = res
                            consider(u, v, W, 4 if piped else 3, 1)
                            if best_cand is not None and best_cand[1] == full_drop and best_cand[2] >= 1:
                                break
                    if best_cand is not None and best_cand[1] == full_drop and best_cand[2] >= 1:
                        break
                if best_cand is not None and best_cand[1] == full_drop and best_cand[2] >= 1:
                    do_emit_best()
                    continue

            # RUNG MID:
            # - m_eff == 4: 2D unchanged subspaces U_2 = (t1, t2, t3) -> promote to Rung 3
            # - m_eff == 3: 1D unchanged matrices t in U_W -> promote to Rung Top
            if m_eff == 4:
                subs_2d = []
                seen_2d = set()
                for ia in range(len(reps)):
                    t1 = reps[ia]
                    if not an[t1][1]:
                        continue
                    for ib in range(ia + 1, len(reps)):
                        t2 = reps[ib]
                        if not an[t2][1]:
                            continue
                        t3 = t1 ^ t2
                        key2d = tuple(sorted((t1, t2, t3)))
                        if key2d in seen_2d:
                            continue
                        seen_2d.add(key2d)
                        K_U = _intersect_subspaces(an[t1][1], an[t2][1], M_ext)
                        if not K_U:
                            continue
                        K_U_nc = _basis_mod(K_U, com_pivs, M_ext)
                        if K_U_nc:
                            subs_2d.append((len(K_U_nc), t1, t2, t3, K_U_nc))
                subs_2d.sort(key=lambda item: -item[0])

                # 2-vector Level Mid on subspaces with dim >= 2
                for _, t1, t2, t3, K_U_nc in [it for it in subs_2d if it[0] >= 2][:6]:
                    for W in allowed_W:
                        if (_popcount(W & t1) & 1) or (_popcount(W & t2) & 1):
                            continue
                        if must_rep is not None and must_rep not in HW_reps[W]:
                            continue
                        hw = HW_reps[W]
                        s0 = hw[0]
                        coset0 = {s0, s0 ^ t1, s0 ^ t2, s0 ^ t3}
                        s1 = next(s for s in hw if s not in coset0)
                        coset1_list = [s for s in hw if s not in coset0]
                        coset0_list = [s for s in hw if s in coset0]
                        for rep_a, other_list in ((s0, coset1_list), (s1, coset0_list)):
                            V, X = _image_basis_with_preimages(C[rep_a], K_U_nc, M_ext, forbidden_ker)
                            if len(V) < 2:
                                continue
                            other_sorted = sorted(other_list, key=lambda s: -an[s][0])
                            V_cur, X_cur = V, X
                            extra_s = []
                            for os in other_sorted:
                                Vn, Xn = _restrict_with_preimages(V_cur, X_cur, an[os][1])
                                if len(Vn) >= len(extra_s) + 3:
                                    V_cur, X_cur = Vn, Xn
                                    extra_s.append(os)
                            F_a = _build_preimage_form(V_cur, X_cur)
                            extra_forms = _build_proj_forms_ans(V_cur, [an[os] for os in extra_s])
                            uv = None
                            if len(V_cur) >= len(extra_s) + 3:
                                F_look = _build_preimage_lookahead(X_cur, C[other_list[0]])
                                uv = _find_uv_from_forms(V_cur, [F_a] + extra_forms + [F_look], rng)
                            if uv is None:
                                uv = _find_uv_from_forms(V_cur, [F_a] + extra_forms, rng)
                            if uv is None and extra_s:
                                F_a0 = _build_preimage_form(V, X)
                                F_look0 = _build_preimage_lookahead(X, C[other_list[0]])
                                uv = _find_uv_from_forms(V, [F_a0, F_look0], rng)
                                if uv is None:
                                    uv = _find_uv_from_forms(V, [F_a0], rng)
                            if uv is not None:
                                consider(uv[0], uv[1], W, 3, 0)

                # 1-vector Rung 2 -> 3 on subspaces with dim >= 1
                mid_full = False
                for _, t1, t2, t3, K_U_nc in subs_2d[:10]:
                    for W in allowed_W:
                        if (_popcount(W & t1) & 1) or (_popcount(W & t2) & 1):
                            continue
                        if must_rep is not None and must_rep not in HW_reps[W]:
                            continue
                        hw = HW_reps[W]
                        s0 = hw[0]
                        coset0 = {s0, s0 ^ t1, s0 ^ t2, s0 ^ t3}
                        s1 = next(s for s in hw if s not in coset0)
                        coset1 = {s for s in hw if s not in coset0}
                        for x in K_U_nc[:2]:
                            for rep_a, c_a in ((s0, coset0), (s1, coset1)):
                                u = _mat_vec(C[rep_a], x)
                                res = _solve_v_given_u(
                                    u, hw, an, M_ext, forbidden_ker, x, c_a,
                                    must_rep, rep_st, prefer_low_rank=pref_low,
                                )
                                if res is not None:
                                    consider(u, res[0], W, 2, 0)
                                    if best_cand is not None and best_cand[1] == full_drop and best_cand[3] >= 2:
                                        mid_full = True
                                        break
                            if mid_full:
                                break
                        if mid_full:
                            break
                    if mid_full:
                        break

                if best_cand is not None and best_cand[1] == full_drop and best_cand[3] >= 2:
                    do_emit_best()
                    continue

                # RUNG 1 -> 2 for m_eff == 4
                # 1a. Double-Both absorption on high-nullity anchors
                top_anchors = sorted(
                    [s for s in reps if len(an[s][1]) >= 4 and an[s][0] >= 2],
                    key=lambda s: -len(an[s][1]),
                )[:4]
                for t in top_anchors:
                    K_t = an[t][1]
                    if 2 * len(K_t) < M_ext + 2:
                        continue
                    for W in allowed_W:
                        if _popcount(W & t) & 1:
                            continue
                        if must_rep is not None and must_rep not in HW_reps[W]:
                            continue
                        hw = HW_reps[W]
                        seen_p = set()
                        pairs = []
                        for s in hw:
                            if s in seen_p:
                                continue
                            sp = s ^ t
                            seen_p.add(s)
                            seen_p.add(sp)
                            pairs.append((s, sp))
                        imgs_p = [_image_basis(C[s0], K_t, M_ext, forbidden_ker) for s0, _ in pairs]
                        for ia in range(len(pairs)):
                            if len(imgs_p[ia]) < 2:
                                continue
                            for ib in range(ia + 1, len(pairs)):
                                if len(imgs_p[ib]) < 2:
                                    continue
                                W_ab = _intersect_subspaces(imgs_p[ia], imgs_p[ib], M_ext)
                                if len(W_ab) >= 2:
                                    sa, sb = pairs[ia][0], pairs[ib][0]
                                    uv = _find_uv_from_forms(
                                        W_ab, _build_proj_forms_ans(W_ab, [an[sa], an[sb]]), rng
                                    )
                                    if uv is not None:
                                        consider(uv[0], uv[1], W, 2, 0)

                # 1b. Fast-filtered 1-vector Rung 1 -> 2
                if best_cand is None or best_cand[1] > full_drop or best_cand[3] < 2:
                    t_cands = []
                    for t in reps:
                        K_t_nc = _basis_mod(an[t][1], com_pivs, M_ext)
                        if K_t_nc:
                            t_cands.append((len(K_t_nc), t, K_t_nc))
                    t_cands.sort(key=lambda item: -item[0])
                    r1_cands = []
                    r1_full = False
                    full_tries = 0
                    for _, t, K_t_nc in t_cands[:8]:
                        for W in allowed_W:
                            if _popcount(W & t) & 1:
                                continue
                            if must_rep is not None and must_rep not in HW_reps[W]:
                                continue
                            hw = HW_reps[W]
                            seen_p = set()
                            pairs = []
                            for s in hw:
                                if s in seen_p:
                                    continue
                                sp = s ^ t
                                seen_p.add(s)
                                seen_p.add(sp)
                                pairs.append((s, sp))
                            for x in K_t_nc[:2]:
                                for s0, sp in pairs:
                                    u = _mat_vec(C[s0], x)
                                    if not u:
                                        continue
                                    if forbidden_ker and any(_popcount(u & fk) & 1 for fk in forbidden_ker):
                                        continue
                                    hits = 0
                                    for os in hw:
                                        if os == s0 or os == sp:
                                            continue
                                        if not any(_popcount(u & k) & 1 for k in an[os][1]):
                                            hits += 1
                                    if hits == 6:
                                        full_tries += 1
                                        res = _solve_v_given_u(
                                            u, hw, an, M_ext, forbidden_ker, x, {s0, sp},
                                            must_rep, rep_st, prefer_low_rank=pref_low,
                                        )
                                        if res is not None:
                                            consider(u, res[0], W, 1, 0)
                                            if best_cand is not None and best_cand[1] == full_drop and best_cand[3] >= 1:
                                                r1_full = True
                                                break
                                        if full_tries >= 4:
                                            break
                                    else:
                                        r1_cands.append((hits, W, s0, sp, x, u))
                                if r1_full or full_tries >= 4:
                                    break
                            if r1_full or full_tries >= 4:
                                break
                        if r1_full or full_tries >= 4:
                            break
                    if not r1_full and r1_cands:
                        r1_cands.sort(key=lambda item: -item[0])
                        for _, W, s0, sp, x, u in r1_cands[:8]:
                            res = _solve_v_given_u(
                                u, HW_reps[W], an, M_ext, forbidden_ker, x, {s0, sp},
                                must_rep, rep_st, prefer_low_rank=pref_low,
                            )
                            if res is not None:
                                consider(u, res[0], W, 1, 0)
                                if best_cand is not None and best_cand[1] == full_drop and best_cand[3] >= 1:
                                    break
                if best_cand is not None and best_cand[1] == full_drop and best_cand[3] >= 1:
                    do_emit_best()
                    continue

            else:
                # m_eff == 3: RUNG 1 -> 2 (2-vector and 1-vector)
                m3_full = False
                for W in allowed_W:
                    if must_rep is not None and must_rep not in HW_reps[W]:
                        continue
                    hw = HW_reps[W]
                    U_W = [s for s in reps if (_popcount(s & W) & 1) == 0]
                    U_W.sort(key=lambda s: -len(an[s][1]))
                    for t in U_W:
                        K_t_nc = _basis_mod(an[t][1], com_pivs, M_ext)
                        if not K_t_nc:
                            continue
                        s0 = hw[0]
                        s0_p = canon[s0 ^ t]
                        s1 = next(s for s in hw if s != s0 and s != s0_p)
                        s1_p = canon[s1 ^ t]
                        if len(K_t_nc) >= 2:
                            for ra, rb, rbp in ((s0, s1, s1_p), (s1, s0, s0_p)):
                                V, X = _image_basis_with_preimages(C[ra], K_t_nc, M_ext, forbidden_ker)
                                if len(V) < 2:
                                    continue
                                V2, X2 = _restrict_with_preimages(V, X, an[rb][1] + an[rbp][1])
                                uv = None
                                if len(V2) >= 4:
                                    F_a = _build_preimage_form(V2, X2)
                                    F_b, F_bp = _build_proj_forms_ans(V2, [an[rb], an[rbp]])
                                    if len(V2) >= 5:
                                        F_look = _build_preimage_lookahead(X2, C[rb])
                                        uv = _find_uv_from_forms(V2, [F_a, F_b, F_bp, F_look], rng)
                                    if uv is None:
                                        uv = _find_uv_from_forms(V2, [F_a, F_b, F_bp], rng)
                                if uv is not None:
                                    consider(uv[0], uv[1], W, 3, 0)
                                    continue
                                for r_inc, r_sh in ((rb, rbp), (rbp, rb)):
                                    V1, X1 = _restrict_with_preimages(V, X, an[r_inc][1])
                                    if len(V1) >= 3:
                                        V_u = _restrict_basis_orth(V1, an[r_sh][1])
                                        if V_u:
                                            uv = _find_uv_shielded(V1, V_u, [an[ra], an[r_inc]], rng)
                                        if uv is None:
                                            F_a = _build_preimage_form(V1, X1)
                                            F_i = _build_proj_forms_ans(V1, [an[r_inc]])[0]
                                            if len(V1) >= 4:
                                                F_look = _build_preimage_lookahead(X1, C[r_sh])
                                                uv = _find_uv_from_forms(V1, [F_a, F_i, F_look], rng)
                                            if uv is None:
                                                uv = _find_uv_from_forms(V1, [F_a, F_i], rng)
                                        if uv is not None:
                                            consider(uv[0], uv[1], W, 2, 0)
                                            break
                                if uv is None:
                                    F_a = _build_preimage_form(V, X)
                                    F_look = _build_preimage_lookahead(X, C[rb])
                                    uv = _find_uv_from_forms(V, [F_a, F_look], rng)
                                    if uv is None:
                                        uv = _find_uv_from_forms(V, [F_a], rng)
                                    if uv is not None:
                                        consider(uv[0], uv[1], W, 2, 0)
                        for x in K_t_nc[:3]:
                            for ra, pair_a in ((s0, {s0, s0_p}), (s1, {s1, s1_p})):
                                u = _mat_vec(C[ra], x)
                                res = _solve_v_given_u(
                                    u, hw, an, M_ext, forbidden_ker, x, pair_a,
                                    must_rep, rep_st, prefer_low_rank=pref_low,
                                )
                                if res is not None:
                                    consider(u, res[0], W, 2, 0)
                                    if best_cand is not None and best_cand[1] == full_drop and best_cand[3] >= 2:
                                        m3_full = True
                                        break
                            if m3_full:
                                break
                        if m3_full:
                            break
                    if m3_full:
                        break
                if best_cand is not None and best_cand[1] == full_drop and best_cand[3] >= 2:
                    do_emit_best()
                    continue

            # LEVEL 0: Pure Phi-maximizing hyperplane descent + exact linear-v dual shielding
            if best_cand is None or best_cand[1] > full_drop:
                cand_Ws = [W for W in allowed_W if must_rep is None or must_rep in HW_reps[W]]
                if mode == "anchor_phi":
                    cand_Ws.sort(key=lambda W: min(an[s][0] for s in HW_reps[W]))
                else:
                    cand_Ws.sort(key=lambda W: -sum(an[s][0] for s in HW_reps[W]))

                w_limit = 15 if m_eff == 4 else 7
                for W in cand_Ws[:w_limit]:
                    hw = HW_reps[W]
                    if mode == "anchor_phi":
                        ordered = sorted(hw, key=lambda s: (an[s][0], s))
                    else:
                        ordered = sorted(hw, key=lambda s: (-an[s][0], s))
                    if must_rep is not None and must_rep in ordered:
                        ordered.remove(must_rep)
                        ordered.insert(0, must_rep)
                    elif rep_st is not None and rep_st in ordered:
                        ordered.remove(rep_st)
                        ordered.insert(0, rep_st)

                    B_cur = _nullspace_basis(forbidden_ker, M_ext) if forbidden_ker else [1 << i for i in range(M_ext)]
                    F_sel = []
                    rem = []
                    for s in ordered:
                        B_next = _restrict_basis_orth(B_cur, an[s][1])
                        need = len(F_sel) + 2
                        if len(B_next) >= need:
                            B_cur = B_next
                            F_sel.append(s)
                        else:
                            rem.append(s)
                    if not F_sel:
                        continue
                    target_ans = [an[s] for s in F_sel]
                    uv = None
                    B_u = B_cur
                    if rem and len(B_cur) >= len(F_sel) + 1:
                        rem_sorted = sorted(rem, key=lambda s: -an[s][0])
                        shielded = False
                        for s_sh in rem_sorted:
                            B_n = _restrict_basis_orth(B_u, an[s_sh][1])
                            if len(B_n) >= 1:
                                B_u = B_n
                                shielded = True
                                if len(B_u) <= 2:
                                    break
                        if shielded:
                            uv = _find_uv_shielded(B_cur, B_u, target_ans, rng)
                    if uv is None:
                        uv = _find_uv_from_forms(B_cur, _build_proj_forms_ans(B_cur, target_ans), rng)
                    if uv is not None:
                        consider(uv[0], uv[1], W, 0, 0)
                        if best_cand is not None and best_cand[1] == full_drop:
                            break
                    if rem and B_u:
                        for u_cand in B_u[:2]:
                            res = _solve_v_given_u(
                                u_cand, hw, an, M_ext, forbidden_ker, None, set(),
                                must_rep, rep_st, prefer_low_rank=pref_low,
                            )
                            if res is not None:
                                consider(u_cand, res[0], W, 0, 0)
                                if best_cand is not None and best_cand[1] == full_drop:
                                    break
                        if best_cand is not None and best_cand[1] == full_drop:
                            break

            # Accept best candidate or trigger guaranteed-termination collapse
            if best_cand is not None:
                dphi = best_cand[1]
                if target_bit is not None:
                    do_emit_best()
                    continue
                if collapse_target is not None:
                    do_emit_best()
                    continue
                if dphi < 0 and (cur_phi + dphi < min_phi_ever or stagnation < 6):
                    do_emit_best()
                    if cur_phi + dphi >= min_phi_ever:
                        stagnation += 1
                    continue
                collapse_target = min(reps, key=lambda s: (an[s][0], s))
                if collapse_target in HW_reps[best_cand[6]] and _delta_rank_one(an[collapse_target], best_cand[4], best_cand[5]) == -2:
                    do_emit_best()
                    continue
                continue

            # Absolute fallback: single-matrix Dickson step on target_bit or lowest-rank matrix
            s_fb = rep_st if rep_st is not None else (
                collapse_target if collapse_target is not None else min(reps, key=lambda s: (an[s][0], s))
            )
            W_cands = [W for W in allowed_W if s_fb in HW_reps[W]]
            mat = C[s_fb]
            B_fb = _nullspace_basis(an[s_fb][1] + forbidden_ker, M_ext)
            uv = _find_uv_from_forms(B_fb, _build_proj_forms_ans(B_fb, [an[s_fb]]), rng) if len(B_fb) >= 2 else None
            if uv is None:
                p = -1
                for i in range(M_ext):
                    if mat[i]:
                        p = i
                        break
                q = (mat[p] & -mat[p]).bit_length() - 1
                uv = (mat[p], mat[q])
            deltas = {s: _delta_rank_one(an[s], uv[0], uv[1]) for s in reps}
            W_best = min(W_cands, key=lambda W: sum(deltas[s] for s in HW_reps[W]))
            emit_step(uv[0], uv[1], W_best, cur_stage)
            side_steps = 0

    for st in range(locked_k):
        forb_st = [1 << (M_base + r) for r in range(st, locked_k)]
        solve_stage(st, forb_st, st)

    solve_stage(locked_k, [], None)
    return stage_ops, lin_orig


def _min_rank_basis_locked(A: list[list[int]], M_ext: int, locked_k: int):
    n_out = len(A)
    orig_ranks = [_gf2_rank(A[j], M_ext) for j in range(n_out)]
    orig_sum = sum(orig_ranks)
    act = [j for j in range(n_out) if orig_ranks[j] > 0]
    unlocked_act = [j for j in act if j >= locked_k]
    if len(unlocked_act) <= 1 and not (unlocked_act and any(j < locked_k for j in act)):
        return None, None, orig_sum

    na = len(act)
    num_m = 1 << na
    combos = [None] * num_m
    combos[0] = [0] * M_ext
    ranks = [0] * num_m
    for mask in range(1, num_m):
        lsb = mask & -mask
        idx = lsb.bit_length() - 1
        prev = combos[mask ^ lsb]
        Ab = A[act[idx]]
        mat = [prev[r] ^ Ab[r] for r in range(M_ext)]
        combos[mask] = mat
        ranks[mask] = _gf2_rank(mat, M_ext)

    full_masks = [0] * num_m
    for mask in range(1, num_m):
        lsb = mask & -mask
        idx = lsb.bit_length() - 1
        full_masks[mask] = full_masks[mask ^ lsb] ^ (1 << act[idx])

    piv = [0] * n_out
    basis_masks = [0] * n_out
    new_A = [None] * n_out
    fixed_set = set()
    for r in range(n_out):
        if r < locked_k or orig_ranks[r] == 0:
            fixed_set.add(r)
            basis_masks[r] = 1 << r
            new_A[r] = list(A[r])
            piv[r] = 1 << r

    order = sorted(range(1, num_m), key=lambda m: (ranks[m], _popcount(m)))
    chosen_sub = []
    need = len(unlocked_act)
    for mask in order:
        fm = full_masks[mask]
        v = fm
        while v:
            p = v.bit_length() - 1
            b = piv[p]
            if b:
                v ^= b
            else:
                piv[p] = v
                chosen_sub.append(mask)
                break
        if len(chosen_sub) == need:
            break

    if len(chosen_sub) < need:
        return None, None, orig_sum

    new_sum = sum(orig_ranks[r] for r in fixed_set) + sum(ranks[m] for m in chosen_sub)
    if new_sum < orig_sum:
        for r, mask in zip(unlocked_act, chosen_sub):
            basis_masks[r] = full_masks[mask]
            new_A[r] = list(combos[mask])
        return new_A, basis_masks, new_sum
    return None, None, orig_sum


def _collect_extra_combos(A: list[list[int]], analyses, M_ext: int, max_keep: int = 8):
    n_out = len(A)
    act = [j for j in range(n_out) if analyses[j][0] > 0]
    na = len(act)
    if na < 3:
        return []
    num_m = 1 << na
    combos = [None] * num_m
    combos[0] = [0] * M_ext
    full_masks = [0] * num_m
    max_rks = [0] * num_m
    cands = []
    for mask in range(1, num_m):
        lsb = mask & -mask
        idx = lsb.bit_length() - 1
        prev_m = mask ^ lsb
        aj = act[idx]
        prev = combos[prev_m]
        Ab = A[aj]
        mat = [prev[r] ^ Ab[r] for r in range(M_ext)]
        combos[mask] = mat
        fm = full_masks[prev_m] ^ (1 << aj)
        full_masks[mask] = fm
        mr = max(max_rks[prev_m], analyses[aj][0])
        max_rks[mask] = mr
        if _popcount(mask) >= 3:
            rk = _gf2_rank(mat, M_ext)
            if rk > 0 and rk - mr <= 4:
                cands.append((rk - mr, rk, fm, mat))
    if not cands:
        return []
    cands.sort(key=lambda item: (item[0], item[1], item[2]))
    out = []
    for _, _, fm, mat in cands[:max_keep]:
        out.append([fm, list(mat), _analyze_sym_matrix(mat, M_ext)])
    return out


def _find_uv_for_analyses(basis: list[int], target_ans: list, rng: random.Random, bonus_ans=None):
    d = len(basis)
    if d < 2:
        return None
    forms = _build_proj_forms_ans(basis, target_ans)
    if d <= 6:
        cands = list(range(1, 1 << d))
    else:
        cands = [1 << i for i in range(d)]
        extra = min(80, (1 << min(d, 12)) - 1)
        for _ in range(extra):
            cands.append(rng.randrange(1, 1 << d))

    check_bonus = bool(bonus_ans)
    best_uv = None
    best_bonus = -1
    found_cnt = 0
    max_found = 6 if d <= 10 else 4

    for alpha in cands:
        m_rows = []
        ok = True
        for C in forms:
            row = 0
            t = alpha
            while t:
                lsb = t & -t
                row ^= C[lsb.bit_length() - 1]
                t ^= lsb
            if row == 0:
                ok = False
                break
            m_rows.append(row)
        if not ok:
            continue
        beta = _solve_all_ones(m_rows)
        if beta is None or beta == 0 or beta == alpha:
            continue
        u = _comb(basis, alpha)
        v = _comb(basis, beta)
        if not u or not v or u == v:
            continue
        if not check_bonus:
            return u, v
        bonus = 0
        for an_k in bonus_ans:
            ker_k = an_k[1]
            if any((_popcount(u & kv) & 1) or (_popcount(v & kv) & 1) for kv in ker_k):
                continue
            xk = _solve_sym_rhs(an_k, u)
            if _popcount(xk & v) & 1:
                bonus += 1
        if bonus > best_bonus:
            best_bonus = bonus
            best_uv = (u, v)
        found_cnt += 1
        if found_cnt >= max_found or bonus >= len(bonus_ans):
            break
    return best_uv


def _decompose_matrices(
    A_init: list[list[int]],
    M_ext: int,
    locked_k: int,
    M_base: int,
    init_rebase: bool,
    min_m_first: int,
    high_m_mode: str,
    m2_mode: str,
    use_coset_pump: bool,
    pump_mode: str,
    rebase_period: int,
    unlock_stage: bool,
    rng: random.Random,
):
    n_out = len(A_init)
    A = [list(mat) for mat in A_init]
    cur_inv = [1 << i for i in range(n_out)]
    lin_orig = [0] * n_out
    stage_ops = [[] for _ in range(locked_k + 1)]

    analyses = [_analyze_sym_matrix(A[j], M_ext) for j in range(n_out)]
    P_mat = [[None] * n_out for _ in range(n_out)]
    P_an = [[None] * n_out for _ in range(n_out)]
    extra_mats = []
    in_final_stage = (locked_k == 0)

    def rebuild_pairs() -> None:
        for a in range(n_out):
            if analyses[a][0] == 0:
                for b in range(a + 1, n_out):
                    P_mat[a][b] = None
                    P_an[a][b] = None
                continue
            Aa = A[a]
            for b in range(a + 1, n_out):
                if analyses[b][0] == 0:
                    P_mat[a][b] = None
                    P_an[a][b] = None
                    continue
                Ab = A[b]
                pm = [Aa[r] ^ Ab[r] for r in range(M_ext)]
                P_mat[a][b] = pm
                P_an[a][b] = _analyze_sym_matrix(pm, M_ext)
        if in_final_stage and use_coset_pump:
            extra_mats[:] = _collect_extra_combos(A, analyses, M_ext, max_keep=8)
        else:
            extra_mats.clear()

    def rebase_if_better() -> bool:
        nonlocal A, cur_inv, analyses
        new_A, basis_masks, _ = _min_rank_basis_locked(A, M_ext, locked_k)
        if new_A is None:
            return False
        inv_step = _invert_nxn(basis_masks, n_out)
        new_cur_inv = []
        for j in range(n_out):
            val = 0
            t = cur_inv[j]
            while t:
                lsb = t & -t
                val ^= inv_step[lsb.bit_length() - 1]
                t ^= lsb
            new_cur_inv.append(val)
        A = new_A
        cur_inv = new_cur_inv
        analyses = [_analyze_sym_matrix(A[j], M_ext) for j in range(n_out)]
        rebuild_pairs()
        return True

    if init_rebase:
        if not rebase_if_better():
            rebuild_pairs()
    else:
        rebuild_pairs()

    def emit_step(u: int, v: int, W_in: list[int], active: list[int], cur_stage: int) -> None:
        W = list(W_in)
        w_set = set(W)
        for k in active:
            if k in w_set:
                continue
            ker_k = analyses[k][1]
            if any((_popcount(u & kv) & 1) or (_popcount(v & kv) & 1) for kv in ker_k):
                continue
            xk = _solve_sym_rhs(analyses[k], u)
            if _popcount(xk & v) & 1:
                W.append(k)
                w_set.add(k)
        for j in W:
            _apply_uv_mat(A[j], u, v)
            analyses[j] = _analyze_sym_matrix(A[j], M_ext)
        for a in range(n_out):
            if analyses[a][0] == 0:
                for b in range(a + 1, n_out):
                    P_mat[a][b] = None
                    P_an[a][b] = None
                continue
            in_a = a in w_set
            for b in range(a + 1, n_out):
                if analyses[b][0] == 0:
                    P_mat[a][b] = None
                    P_an[a][b] = None
                    continue
                if in_a != (b in w_set):
                    pm = P_mat[a][b]
                    if pm is None:
                        Aa = A[a]
                        Ab = A[b]
                        pm = [Aa[r] ^ Ab[r] for r in range(M_ext)]
                        P_mat[a][b] = pm
                    else:
                        _apply_uv_mat(pm, u, v)
                    P_an[a][b] = _analyze_sym_matrix(pm, M_ext)
        w_cur = 0
        for j in W:
            w_cur |= 1 << j
        if extra_mats:
            for item in extra_mats:
                if _popcount(item[0] & w_cur) & 1:
                    _apply_uv_mat(item[1], u, v)
                    item[2] = _analyze_sym_matrix(item[1], M_ext)
        W_orig = [j for j in range(n_out) if _popcount(cur_inv[j] & w_cur) & 1]
        uv_diag = u & v
        for j in W_orig:
            lin_orig[j] ^= uv_diag
        stage_ops[cur_stage].append((u, v, W_orig))

    def find_uv_pumped(B_init: list[int], W: list[int], active: list[int]):
        if len(B_init) < 2:
            return None
        w_set = set(W)
        target_ans = [analyses[j] for j in W]
        bonus_ans = [analyses[k] for k in active if k not in w_set] if (len(W) >= 3 and len(W) < len(active)) else None

        if use_coset_pump and len(B_init) > len(W) + 1:
            w_mask = 0
            for j in W:
                w_mask |= 1 << j
            pump_cands = []
            for a in W:
                ra = analyses[a][0]
                for b in active:
                    if b in w_set:
                        continue
                    lo, hi = (a, b) if a < b else (b, a)
                    an_p = P_an[lo][hi]
                    if an_p is not None and an_p[0] > 0:
                        rk = an_p[0]
                        gap = rk - (ra if ra >= analyses[b][0] else analyses[b][0])
                        if pump_mode == "gap":
                            pump_cands.append((gap, rk, lo, hi, an_p))
                        else:
                            pump_cands.append((rk, gap, lo, hi, an_p))
            if extra_mats:
                for fmask, _, ean in extra_mats:
                    if ean[0] > 0 and (_popcount(fmask & w_mask) & 1):
                        mr = 0
                        t = fmask
                        while t:
                            lsb = t & -t
                            r_j = analyses[lsb.bit_length() - 1][0]
                            if r_j > mr:
                                mr = r_j
                            t ^= lsb
                        if mr > 0:
                            rk = ean[0]
                            gap = rk - mr
                            if pump_mode == "gap":
                                pump_cands.append((gap, rk, 100, fmask, ean))
                            else:
                                pump_cands.append((rk, gap, 100, fmask, ean))
            if pump_cands:
                pump_cands.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
                B_cur = B_init
                extra_ans = []
                for _, _, _, _, an_p in pump_cands:
                    B_next = _restrict_basis_orth(B_cur, an_p[1])
                    new_cnt = len(W) + len(extra_ans) + 1
                    if len(B_next) >= new_cnt + 2:
                        B_cur = B_next
                        extra_ans.append(an_p)
                        if len(extra_ans) >= 10 or len(B_cur) <= new_cnt + 2:
                            break
                if extra_ans:
                    res = _find_uv_for_analyses(B_cur, target_ans + extra_ans, rng, bonus_ans)
                    if res is not None:
                        return res

        return _find_uv_for_analyses(B_init, target_ans, rng, bonus_ans)

    def find_uv_high_m(W: list[int], forbidden_ker: list[int], active: list[int]):
        ker_vecs = list(forbidden_ker)
        for j in W:
            ker_vecs.extend(analyses[j][1])
        B_w = _nullspace_basis(ker_vecs, M_ext)
        if len(B_w) < 2:
            return None
        need_dim = len(W) + 1
        if len(B_w) >= need_dim:
            best_pair = None
            best_d = 0
            for ia in range(len(W)):
                a = W[ia]
                for ib in range(ia + 1, len(W)):
                    b = W[ib]
                    lo, hi = (a, b) if a < b else (b, a)
                    an_ab = P_an[lo][hi]
                    if an_ab is not None and an_ab[0] > 0:
                        dm = M_ext - an_ab[0]
                        if dm > best_d:
                            best_d = dm
                            best_pair = (a, b, an_ab[1])
            if best_pair is not None and best_d >= need_dim:
                a, b, ker_ab = best_pair
                cons = list(forbidden_ker)
                for j in W:
                    if j != a and j != b:
                        cons.extend(analyses[j][1])
                M_ab_W = _image_basis(A[a], ker_ab, M_ext, cons)
                if len(M_ab_W) >= need_dim:
                    res = find_uv_pumped(M_ab_W, W, active)
                    if res is not None:
                        return res

            w_set = set(W)
            outs = [t for t in active if t not in w_set and analyses[t][0] >= 4]
            if outs:
                outs.sort(key=lambda t: analyses[t][0])
                t = outs[0]
                if M_ext - analyses[t][0] >= need_dim:
                    for x in W[:3]:
                        cons = list(forbidden_ker)
                        for j in W:
                            if j != x:
                                cons.extend(analyses[j][1])
                        U_xt_W = _image_basis(A[x], analyses[t][1], M_ext, cons)
                        if len(U_xt_W) >= need_dim:
                            res = find_uv_pumped(U_xt_W, W, active)
                            if res is not None:
                                return res

        return find_uv_pumped(B_w, W, active)

    def try_pair_matched_or_fallback(a: int, b: int, forbidden_ker: list[int], active: list[int]):
        lo, hi = (a, b) if a < b else (b, a)
        an_ab = P_an[lo][hi]
        ker_ab = an_ab[1] if an_ab is not None else []
        if ker_ab:
            M_ab = _image_basis(A[a], ker_ab, M_ext, forbidden_ker)
            if len(M_ab) >= 2:
                res = find_uv_pumped(M_ab, [a, b], active)
                if res is not None:
                    return res
            B_ab = _nullspace_basis(analyses[a][1] + analyses[b][1] + forbidden_ker, M_ext)
            if len(B_ab) >= 2:
                for x in ker_ab:
                    u = _mat_vec(A[a], x)
                    if not u:
                        continue
                    if forbidden_ker and any(_popcount(u & fk) & 1 for fk in forbidden_ker):
                        continue
                    for v in B_ab:
                        if _popcount(x & v) & 1:
                            return u, v
        B_ab = _nullspace_basis(analyses[a][1] + analyses[b][1] + forbidden_ker, M_ext)
        return find_uv_pumped(B_ab, [a, b], active)

    def try_m2_step(active: list[int], forbidden_ker: list[int], must_include: int | None):
        nullity = [M_ext - analyses[j][0] for j in range(n_out)]
        pair_dim = [[0] * n_out for _ in range(n_out)]
        active_pairs = []
        for ia in range(len(active)):
            a = active[ia]
            ka = analyses[a][1]
            for ib in range(ia + 1, len(active)):
                b = active[ib]
                dim_ab = M_ext - _gf2_rank(ka + analyses[b][1] + forbidden_ker, M_ext)
                pair_dim[a][b] = dim_ab
                pair_dim[b][a] = dim_ab
                if dim_ab >= 2:
                    if must_include is None or a == must_include or b == must_include:
                        active_pairs.append((a, b, dim_ab))
        if not active_pairs:
            return None

        dm_cands = []
        for a, b, dim_ab in active_pairs:
            lo, hi = (a, b) if a < b else (b, a)
            an_ab = P_an[lo][hi]
            if an_ab is None:
                continue
            ov_ab = nullity[a] + nullity[b] - (M_ext - dim_ab)
            d_match = (M_ext - an_ab[0]) - max(0, ov_ab)
            if d_match >= 2:
                dm_cands.append((-d_match, -(nullity[a] + nullity[b]), -dim_ab, a, b))
        dm_cands.sort()
        for _, _, _, a, b in dm_cands[:8]:
            lo, hi = (a, b) if a < b else (b, a)
            M_ab = _image_basis(A[a], P_an[lo][hi][1], M_ext, forbidden_ker)
            if len(M_ab) >= 2:
                res = find_uv_pumped(M_ab, [a, b], active)
                if res is not None:
                    return res[0], res[1], [a, b]

        p0b_cands = []
        for a, b, dim_ab in active_pairs:
            ov_ab = nullity[a] + nullity[b] - (M_ext - dim_ab)
            rhs_ab = M_ext - ov_ab + 2
            for t in active:
                if t == a or t == b:
                    continue
                img_a_est = (M_ext - pair_dim[a][t]) - nullity[a]
                img_b_est = (M_ext - pair_dim[b][t]) - nullity[b]
                if img_a_est + img_b_est >= rhs_ab:
                    dead_pen = 1 if analyses[t][0] <= 2 else 0
                    p0b_cands.append((dead_pen, -(img_a_est + img_b_est), nullity[a] + nullity[b], a, b, t))
        p0b_cands.sort()
        for _, _, _, a, b, t in p0b_cands[:10]:
            Ua = _image_basis(A[a], analyses[t][1], M_ext, forbidden_ker)
            if len(Ua) >= 2:
                Ub = _image_basis(A[b], analyses[t][1], M_ext, forbidden_ker)
                if len(Ub) >= 2:
                    W_ab = _intersect_subspaces(Ua, Ub, M_ext)
                    if len(W_ab) >= 2:
                        res = find_uv_pumped(W_ab, [a, b], active)
                        if res is not None:
                            return res[0], res[1], [a, b]

        if m2_mode == "anchor_cascade" and must_include is None and len(active) >= 3:
            healthy = [t for t in active if analyses[t][0] >= 4]
            if healthy:
                max_null = max(nullity[t] for t in healthy)
                if max_null < (M_ext // 2 + 1):
                    anchor = max(healthy, key=lambda t: (nullity[t], -t))
                    anch_pairs = [
                        (-(nullity[a] + nullity[b]), -dim_ab, a, b)
                        for a, b, dim_ab in active_pairs
                        if a == anchor or b == anchor
                    ]
                    anch_pairs.sort()
                    for _, _, a, b in anch_pairs[:4]:
                        res = try_pair_matched_or_fallback(a, b, forbidden_ker, active)
                        if res is not None:
                            return res[0], res[1], [a, b]

        p1_cands = []
        for a, b, dim_ab in active_pairs:
            for x, y in ((a, b), (b, a)):
                for t in active:
                    if t == a or t == b:
                        continue
                    dim_xt = pair_dim[x][t]
                    if dim_xt >= 2 and dim_ab - dim_xt >= 2:
                        dead_pen = 1 if analyses[t][0] <= 2 else 0
                        p1_cands.append(
                            (dead_pen, nullity[a] + nullity[b], -nullity[t], -(dim_ab - dim_xt), x, y, t)
                        )
        p1_cands.sort()
        for _, _, _, _, x, y, t in p1_cands[:12]:
            U_xt = _image_basis(A[x], analyses[t][1], M_ext, analyses[y][1] + forbidden_ker)
            if len(U_xt) >= 2:
                res = find_uv_pumped(U_xt, [x, y], active)
                if res is not None:
                    return res[0], res[1], [x, y]

        if must_include is not None:
            active_pairs.sort(key=lambda item: (-item[2], analyses[item[0]][0] + analyses[item[1]][0]))
        else:
            active_pairs.sort(key=lambda item: (-(nullity[item[0]] + nullity[item[1]]), -item[2]))
        for a, b, _ in active_pairs:
            res = try_pair_matched_or_fallback(a, b, forbidden_ker, active)
            if res is not None:
                return res[0], res[1], [a, b]
        return None

    for stage in range(locked_k):
        forbidden_ker = [1 << (M_base + r) for r in range(stage, locked_k)]
        steps_since_rb = 0
        while analyses[stage][0] > 0:
            active = [j for j in range(n_out) if analyses[j][0] > 0]
            step = None

            if len(active) >= min_m_first:
                others = [j for j in active if j != stage]
                for m_sz in range(len(active), min_m_first - 1, -1):
                    cands = []
                    for sub in combinations(others, m_sz - 1):
                        W = (stage,) + sub
                        ker_vecs = list(forbidden_ker)
                        for j in W:
                            ker_vecs.extend(analyses[j][1])
                        dim_b = M_ext - _gf2_rank(ker_vecs, M_ext)
                        if dim_b >= 2:
                            sum_rk = sum(analyses[j][0] for j in W)
                            cands.append((dim_b, sum_rk, W))
                    if not cands:
                        continue
                    cands.sort(key=lambda item: (-item[0], -item[1]))
                    for _, _, W in cands[:12]:
                        res = find_uv_high_m(list(W), forbidden_ker, active)
                        if res is not None:
                            step = (res[0], res[1], list(W))
                            break
                    if step is not None:
                        break

            if step is None and unlock_stage and len(active) >= 3:
                others = [j for j in active if j != stage]
                if len(others) >= min_m_first:
                    for m_sz in range(len(others), min_m_first - 1, -1):
                        cands = []
                        for W in combinations(others, m_sz):
                            ker_vecs = list(forbidden_ker)
                            for j in W:
                                ker_vecs.extend(analyses[j][1])
                            dim_b = M_ext - _gf2_rank(ker_vecs, M_ext)
                            if dim_b >= 2:
                                sum_rk = sum(analyses[j][0] for j in W)
                                cands.append((dim_b, sum_rk, W))
                        if not cands:
                            continue
                        cands.sort(key=lambda item: (-item[0], -item[1]))
                        for _, _, W in cands[:10]:
                            res = find_uv_high_m(list(W), forbidden_ker, active)
                            if res is not None:
                                step = (res[0], res[1], list(W))
                                break
                        if step is not None:
                            break

            if step is None and len(active) >= 2:
                step = try_m2_step(active, forbidden_ker, stage)

            if step is not None:
                emit_step(step[0], step[1], step[2], active, stage)
                steps_since_rb += 1
                if rebase_period > 0 and steps_since_rb >= rebase_period:
                    steps_since_rb = 0
                    rebase_if_better()
                continue

            if rebase_if_better():
                steps_since_rb = 0
                continue

            B_st = _nullspace_basis(analyses[stage][1] + forbidden_ker, M_ext)
            res = find_uv_pumped(B_st, [stage], active) if (use_coset_pump and len(active) >= 2) else None
            if res is not None:
                emit_step(res[0], res[1], [stage], active, stage)
            else:
                mat = A[stage]
                p = -1
                for i in range(M_ext):
                    if mat[i]:
                        p = i
                        break
                q = (mat[p] & -mat[p]).bit_length() - 1
                emit_step(mat[p], mat[q], [stage], active, stage)

    in_final_stage = True
    if use_coset_pump:
        extra_mats[:] = _collect_extra_combos(A, analyses, M_ext, max_keep=8)
    steps_since_rb = 0
    while True:
        while True:
            active = [j for j in range(n_out) if analyses[j][0] > 0]
            if len(active) < min_m_first:
                break
            step = None
            for m_sz in range(len(active), min_m_first - 1, -1):
                cands = []
                for W in combinations(active, m_sz):
                    ker_vecs = []
                    for j in W:
                        ker_vecs.extend(analyses[j][1])
                    dim_b = M_ext - _gf2_rank(ker_vecs, M_ext)
                    if dim_b >= 2:
                        sum_rk = sum(analyses[j][0] for j in W)
                        cands.append((dim_b, sum_rk, W))
                if not cands:
                    continue
                if high_m_mode == "balanced":
                    cands.sort(key=lambda item: (-item[0], -item[1]))
                else:
                    cands.sort(key=lambda item: (item[1], item[0]))
                for _, _, W in cands[:16]:
                    res = find_uv_high_m(list(W), [], active)
                    if res is not None:
                        step = (res[0], res[1], list(W))
                        break
                if step is not None:
                    break
            if step is None:
                break
            emit_step(step[0], step[1], step[2], active, locked_k)
            steps_since_rb += 1
            if rebase_period > 0 and steps_since_rb >= rebase_period:
                steps_since_rb = 0
                rebase_if_better()

        if rebase_period > 0 and rebase_if_better():
            steps_since_rb = 0
            continue

        rebased_mid = False
        while True:
            active = [j for j in range(n_out) if analyses[j][0] > 0]
            if len(active) < 2:
                break
            step = try_m2_step(active, [], None)
            if step is None:
                break
            emit_step(step[0], step[1], step[2], active, locked_k)
            steps_since_rb += 1
            if rebase_period > 0 and steps_since_rb >= rebase_period:
                steps_since_rb = 0
                if rebase_if_better():
                    rebased_mid = True
                    break

        if rebased_mid:
            continue
        if not rebase_if_better():
            break

    for j in range(n_out):
        mat = A[j]
        while True:
            p = -1
            for i in range(M_ext):
                if mat[i]:
                    p = i
                    break
            if p == -1:
                break
            q = (mat[p] & -mat[p]).bit_length() - 1
            u = mat[p]
            v = mat[q]
            _apply_uv_mat(mat, u, v)
            W_orig = [oj for oj in range(n_out) if (cur_inv[oj] >> j) & 1]
            uv_diag = u & v
            for oj in W_orig:
                lin_orig[oj] ^= uv_diag
            stage_ops[locked_k].append((u, v, W_orig))

    return stage_ops, lin_orig


def _pick_subspace(S: int, M: int, forb: list[tuple[int, int]], rng: random.Random) -> list[int]:
    if M >= S:
        return [1 << i for i in range(S)]
    c = S - M
    best_H = None
    best_hits = 10**9
    for _ in range(60):
        H = []
        piv = [0] * S
        while len(H) < c:
            h = rng.randrange(1, 1 << S)
            v = h
            while v:
                p = v.bit_length() - 1
                b = piv[p]
                if b:
                    v ^= b
                else:
                    piv[p] = v
                    H.append(h)
                    break
        hits = 0
        for p_mask, q_mask in forb:
            inside = True
            for h in H:
                if (_popcount(p_mask & h) & 1) or (_popcount(q_mask & h) & 1):
                    inside = False
                    break
            if inside:
                hits += 1
                if hits >= best_hits:
                    break
        if hits < best_hits:
            best_hits = hits
            best_H = H
            if hits == 0:
                break
    return _nullspace_basis(best_H, S)


def _extend_basis(
    G_sub: list[int],
    S: int,
    target_dim: int,
    forb: list[tuple[int, int]],
    rng: random.Random,
) -> list[int]:
    G = list(G_sub)
    piv = [0] * S
    for v in G:
        t = v
        while t:
            p = t.bit_length() - 1
            b = piv[p]
            if b:
                t ^= b
            else:
                piv[p] = t
                break
    while len(G) < target_dim:
        best_v = None
        best_hits = 10**9
        cands = [rng.randrange(1, 1 << S) for _ in range(24)] + [1 << i for i in range(S)]
        for cand in cands:
            t = cand
            while t:
                p = t.bit_length() - 1
                b = piv[p]
                if b:
                    t ^= b
                else:
                    break
            if t == 0:
                continue
            if len(G) + 1 == S:
                best_v = cand
                break
            H = _nullspace_basis(G + [cand], S)
            hits = 0
            for pm, qm in forb:
                inside = True
                for h in H:
                    if (_popcount(pm & h) & 1) or (_popcount(qm & h) & 1):
                        inside = False
                        break
                if inside:
                    hits += 1
                    if hits >= best_hits:
                        break
            if hits < best_hits:
                best_hits = hits
                best_v = cand
                if hits == 0:
                    break
        G.append(best_v)
        t = best_v
        while t:
            p = t.bit_length() - 1
            b = piv[p]
            if b:
                t ^= b
            else:
                piv[p] = t
                break
    return G


def _span_pivots(tt: list[int], N: int) -> tuple[list[int], int]:
    all_ones = (1 << N) - 1
    piv = [0] * N
    dim = 0

    def add(val: int) -> None:
        nonlocal dim
        v = val
        while v:
            p = v.bit_length() - 1
            b = piv[p]
            if not b:
                piv[p] = v
                dim += 1
                return
            v ^= b

    add(all_ones)
    S = len(tt)
    for i in range(S):
        add(tt[i])
    for i in range(S):
        ti = tt[i]
        for j in range(i + 1, S):
            add(ti & tt[j])
    return piv, dim


def _try_projection_targets(
    f_tt: list[int],
    G: list[int],
    N: int,
    target_tts: list[int],
    require_full: bool = False,
    max_nulls: int = 20,
):
    S_cur = len(f_tt)
    M = len(G)
    all_ones = (1 << N) - 1
    g_tt = [_comb(f_tt, mask) for mask in G]

    pivots = [0] * N
    combos = [0] * N
    terms = []
    null_rels = []
    dim = 0

    def add_term(val: int, desc) -> bool:
        nonlocal dim
        v = val
        m = 0
        while v:
            p = v.bit_length() - 1
            b = pivots[p]
            if not b:
                idx = len(terms)
                terms.append(desc)
                pivots[p] = v
                combos[p] = m ^ (1 << idx)
                dim += 1
                return True
            v ^= b
            m ^= combos[p]
        if desc[0] >= 0 and len(null_rels) < max_nulls:
            z_mat = [0] * M
            a, b = desc
            z_mat[a] ^= 1 << b
            z_mat[b] ^= 1 << a
            z_lin = 0
            z_const = 0
            t = m
            while t:
                lsb = t & -t
                idx = lsb.bit_length() - 1
                t ^= lsb
                ta, tb = terms[idx]
                if ta == -1 and tb == -1:
                    z_const ^= 1
                elif ta == -1:
                    z_lin ^= 1 << tb
                else:
                    z_mat[ta] ^= 1 << tb
                    z_mat[tb] ^= 1 << ta
            null_rels.append((z_mat, z_lin, z_const))
        return False

    add_term(all_ones, (-1, -1))
    for i in range(S_cur):
        add_term(f_tt[i], (-1, i))
    for a in range(M):
        ga = g_tt[a]
        for b in range(a + 1, M):
            add_term(ga & g_tt[b], (a, b))
            if dim == N and len(null_rels) >= max_nulls:
                break
        if dim == N and len(null_rels) >= max_nulls:
            break

    if require_full and dim < N:
        return None

    A = []
    lin_S = []
    const = []
    for target in target_tts:
        v = target
        mask = 0
        while v:
            p = v.bit_length() - 1
            b = pivots[p]
            if not b:
                return None
            v ^= b
            mask ^= combos[p]
        mat = [0] * M
        lm = 0
        cb = 0
        t = mask
        while t:
            lsb = t & -t
            idx = lsb.bit_length() - 1
            t ^= lsb
            a, b = terms[idx]
            if a == -1 and b == -1:
                cb ^= 1
            elif a == -1:
                lm ^= 1 << b
            else:
                mat[a] ^= 1 << b
                mat[b] ^= 1 << a
        A.append(mat)
        lin_S.append(lm)
        const.append(cb)
    return A, lin_S, const, null_rels


def _optimize_null_shifts(
    A: list[list[int]],
    lin_S: list[int],
    const: list[int],
    null_rels: list[tuple[list[int], int, int]],
    M: int,
    max_bits: int = 12,
    early_rk: int | None = None,
) -> None:
    d = len(null_rels)
    if d == 0:
        return
    b = min(d, max_bits)
    limit = 1 << b
    z_mats = [nr[0] for nr in null_rels[:b]]
    if early_rk is None:
        early_rk = max(0, (M - 5) if (M & 1) else (M - 4))
    for j in range(len(A)):
        cur = list(A[j])
        best_rk = _gf2_rank(cur, M)
        if best_rk <= early_rk:
            continue
        best_c = 0
        c = 0
        for step in range(1, limit):
            bit = (step & -step).bit_length() - 1
            c ^= 1 << bit
            zm = z_mats[bit]
            for r in range(M):
                cur[r] ^= zm[r]
            target_rk = best_rk - 2
            rk = _gf2_rank_le(cur, M, target_rk)
            if rk <= target_rk:
                best_rk = rk
                best_c = c
                if best_rk <= early_rk:
                    break
        if best_c:
            t = best_c
            while t:
                lsb = t & -t
                idx = lsb.bit_length() - 1
                t ^= lsb
                zm, zl, zc = null_rels[idx]
                for r in range(M):
                    A[j][r] ^= zm[r]
                lin_S[j] ^= zl
                const[j] ^= zc


def _optimize_null_shifts_joint(
    A: list[list[int]],
    lin_S: list[int],
    const: list[int],
    null_rels: list[tuple[list[int], int, int]],
    M: int,
    max_bits: int = 12,
    joint_bits: int = 9,
    early_rk: int | None = None,
) -> None:
    _optimize_null_shifts(A, lin_S, const, null_rels, M, max_bits=max_bits, early_rk=early_rk)
    m = len(A)
    d = len(null_rels)
    if d == 0 or m < 2 or m > 4 or joint_bits <= 0:
        return

    b = min(d, joint_bits)
    limit = 1 << b
    z_mats = [nr[0] for nr in null_rels[:b]]
    N_S = 1 << m

    C = [None] * N_S
    C[0] = [0] * M
    rks = [0] * N_S
    for s in range(1, N_S):
        lsb = s & -s
        idx = lsb.bit_length() - 1
        prev = C[s ^ lsb]
        Aj = A[idx]
        mat = [prev[r] ^ Aj[r] for r in range(M)]
        C[s] = mat
        rks[s] = _gf2_rank(mat, M)

    passes = 2 if m <= 3 else 1
    for _ in range(passes):
        improved = False
        for j in range(m):
            aff = [s for s in range(1, N_S) if (s >> j) & 1]
            cur_mats = [list(C[s]) for s in aff]
            best_sum = sum(rks[s] for s in aff)
            best_c = 0
            c = 0
            for step in range(1, limit):
                bit = (step & -step).bit_length() - 1
                c ^= 1 << bit
                zm = z_mats[bit]
                tot = 0
                for mat in cur_mats:
                    for r in range(M):
                        mat[r] ^= zm[r]
                    tot += _gf2_rank(mat, M)
                if tot < best_sum:
                    best_sum = tot
                    best_c = c
            if best_c:
                improved = True
                z_acc = [0] * M
                t = best_c
                while t:
                    lsb = t & -t
                    idx = lsb.bit_length() - 1
                    t ^= lsb
                    zm, zl, zc = null_rels[idx]
                    for r in range(M):
                        z_acc[r] ^= zm[r]
                    lin_S[j] ^= zl
                    const[j] ^= zc
                for r in range(M):
                    A[j][r] ^= z_acc[r]
                for s in aff:
                    mat = C[s]
                    for r in range(M):
                        mat[r] ^= z_acc[r]
                    rks[s] = _gf2_rank(mat, M)
        if not improved:
            break


def _embed_mat(mat: list[int], idx_map: list[int], M_ext: int) -> list[int]:
    out_mat = [0] * M_ext
    for a, ga in enumerate(idx_map):
        row = mat[a]
        new_row = 0
        t = row
        while t:
            lsb = t & -t
            b = lsb.bit_length() - 1
            new_row |= 1 << idx_map[b]
            t ^= lsb
        out_mat[ga] = new_row
    return out_mat


def _optimize_null_shifts_k1(
    A0_ext: list[int],
    A1_l: list[list[int]],
    lin1_l: list[int],
    c1_l: list[int],
    null_rels: list[tuple[list[int], int, int]],
    idx_map_1: list[int],
    M_base: int,
    M_ext: int,
    max_bits: int = 12,
    joint_bits: int = 9,
) -> list[list[int]]:
    _optimize_null_shifts(A1_l, lin1_l, c1_l, null_rels, M_base, max_bits=max_bits)
    A1_ext = [_embed_mat(mat, idx_map_1, M_ext) for mat in A1_l]
    m1 = len(A1_ext)
    d = len(null_rels)
    if d == 0 or m1 == 0 or (1 + m1) > 4 or joint_bits <= 0:
        return A1_ext

    b = min(d, joint_bits)
    limit = 1 << b
    z_mats_ext = [_embed_mat(nr[0], idx_map_1, M_ext) for nr in null_rels[:b]]

    A_all = [A0_ext] + A1_ext
    m = 1 + m1
    N_S = 1 << m
    C = [None] * N_S
    C[0] = [0] * M_ext
    rks = [0] * N_S
    for s in range(1, N_S):
        lsb = s & -s
        idx = lsb.bit_length() - 1
        prev = C[s ^ lsb]
        Aj = A_all[idx]
        mat = [prev[r] ^ Aj[r] for r in range(M_ext)]
        C[s] = mat
        rks[s] = _gf2_rank(mat, M_ext)

    passes = 2 if m <= 3 else 1
    for _ in range(passes):
        improved = False
        for j1 in range(m1):
            j = j1 + 1
            aff = [s for s in range(1, N_S) if (s >> j) & 1]
            cur_mats = [list(C[s]) for s in aff]
            best_sum = sum(rks[s] for s in aff)
            best_c = 0
            c = 0
            for step in range(1, limit):
                bit = (step & -step).bit_length() - 1
                c ^= 1 << bit
                zm = z_mats_ext[bit]
                tot = 0
                for mat in cur_mats:
                    for r in range(M_ext):
                        mat[r] ^= zm[r]
                    tot += _gf2_rank(mat, M_ext)
                if tot < best_sum:
                    best_sum = tot
                    best_c = c
            if best_c:
                improved = True
                z_acc = [0] * M_ext
                t = best_c
                while t:
                    lsb = t & -t
                    idx = lsb.bit_length() - 1
                    t ^= lsb
                    zm_ext = z_mats_ext[idx]
                    _, zl, zc = null_rels[idx]
                    for r in range(M_ext):
                        z_acc[r] ^= zm_ext[r]
                    lin1_l[j1] ^= zl
                    c1_l[j1] ^= zc
                for r in range(M_ext):
                    A1_ext[j1][r] ^= z_acc[r]
                for s in aff:
                    mat = C[s]
                    for r in range(M_ext):
                        mat[r] ^= z_acc[r]
                    rks[s] = _gf2_rank(mat, M_ext)
        if not improved:
            break
    return A1_ext


def _complete_basis_masks(chosen: list[int], width: int) -> list[int]:
    masks = []
    piv = [0] * width
    for orig in chosen:
        v = orig
        while v:
            p = v.bit_length() - 1
            b = piv[p]
            if b:
                v ^= b
            else:
                piv[p] = v
                masks.append(orig)
                break
    for bit in range(width):
        v = 1 << bit
        t = v
        while t:
            p = t.bit_length() - 1
            b = piv[p]
            if b:
                t ^= b
            else:
                piv[p] = t
                masks.append(v)
                break
    return masks


def _find_in_span_masks(target_tts: list[int], pivots: list[int]) -> list[int]:
    m = len(target_tts)
    res = []
    for target in target_tts:
        v = target
        while v:
            p = v.bit_length() - 1
            b = pivots[p]
            if not b:
                break
            v ^= b
        res.append(v)
    num = 1 << m
    res_xor = [0] * num
    valid = []
    for mask in range(1, num):
        lsb = mask & -mask
        bit = lsb.bit_length() - 1
        rv = res_xor[mask ^ lsb] ^ res[bit]
        res_xor[mask] = rv
        if rv == 0:
            valid.append(mask)
    return valid


def _build_basis_steps(
    n: int,
    target_S: int | None,
    rng: random.Random,
    init_state=None,
):
    N = 1 << n
    all_ones = (1 << N) - 1

    if init_state is None:
        tt = []
        for i in range(n):
            v = 0
            for x in range(N):
                if (x >> i) & 1:
                    v |= 1 << x
            tt.append(v)
        pivots = [0] * N
        dim = 0

        def add_span(val: int) -> bool:
            nonlocal dim
            v = val
            while v:
                p = v.bit_length() - 1
                b = pivots[p]
                if not b:
                    pivots[p] = v
                    dim += 1
                    return True
                v ^= b
            return False

        add_span(all_ones)
        for i in range(n):
            add_span(tt[i])
        for i in range(n):
            for j in range(i + 1, n):
                add_span(tt[i] & tt[j])
        build_ops = []
    else:
        tt, build_ops, pivots, dim = init_state
        tt = list(tt)
        build_ops = list(build_ops)
        pivots = list(pivots)

        def add_span(val: int) -> bool:
            nonlocal dim
            v = val
            while v:
                p = v.bit_length() - 1
                b = pivots[p]
                if not b:
                    pivots[p] = v
                    dim += 1
                    return True
                v ^= b
            return False

    while dim < N and (target_S is None or len(tt) < target_S):
        S = len(tt)
        target_gain = min(S - 2, N - dim)
        best = None
        best_gain = -1
        tries = 0
        max_tries = 64
        while tries < max_tries or best_gain <= 0:
            tries += 1
            a_mask = rng.randrange(1, 1 << S)
            b_mask = rng.randrange(1, 1 << S)
            if a_mask == b_mask:
                continue
            a_const = rng.getrandbits(1)
            b_const = rng.getrandbits(1)

            a_val = all_ones if a_const else 0
            t = a_mask
            while t:
                lsb = t & -t
                a_val ^= tt[lsb.bit_length() - 1]
                t ^= lsb

            b_val = all_ones if b_const else 0
            t = b_mask
            while t:
                lsb = t & -t
                b_val ^= tt[lsb.bit_length() - 1]
                t ^= lsb

            f_new = a_val & b_val
            if f_new == 0 or f_new == all_ones:
                continue

            local_piv = {}
            gain = 0
            for j in range(S):
                v = tt[j] & f_new
                while v:
                    p = v.bit_length() - 1
                    b = pivots[p]
                    if not b:
                        b = local_piv.get(p)
                        if b is None:
                            local_piv[p] = v
                            gain += 1
                            break
                    v ^= b

            if gain > best_gain:
                best_gain = gain
                best = (a_mask, a_const, b_mask, b_const, f_new)
                if gain >= target_gain:
                    break

        a_mask, a_const, b_mask, b_const, f_new = best
        k = len(tt)
        tt.append(f_new)
        build_ops.append((a_mask, a_const, b_mask, b_const))
        for j in range(k):
            add_span(tt[j] & f_new)

    return tt, build_ops, pivots, dim


def _make_forb(n: int, build_ops: list) -> list[tuple[int, int]]:
    forb = []
    for idx, (a_mask, _, b_mask, _) in enumerate(build_ops):
        ek = 1 << (n + idx)
        forb.append((a_mask, b_mask))
        forb.append((a_mask, ek))
        forb.append((b_mask, ek))
    return forb


def _prepare_pair(c: ReversibleCircuit, f_q: list[int], a_mask: int, a_const: int, b_mask: int, b_const: int):
    if (a_mask & ~b_mask) == 0:
        a_mask, a_const, b_mask, b_const = b_mask, b_const, a_mask, a_const
    diff = a_mask & ~b_mask
    p = (diff & -diff).bit_length() - 1
    q = (b_mask & -b_mask).bit_length() - 1

    a_others = []
    t = a_mask ^ (1 << p)
    while t:
        lsb = t & -t
        a_others.append(f_q[lsb.bit_length() - 1])
        t ^= lsb

    b_others = []
    t = b_mask ^ (1 << q)
    while t:
        lsb = t & -t
        b_others.append(f_q[lsb.bit_length() - 1])
        t ^= lsb

    qp, qq = f_q[p], f_q[q]
    for qi in a_others:
        c.cx(qi, qp)
    if a_const:
        c.x(qp)
    for qj in b_others:
        c.cx(qj, qq)
    if b_const:
        c.x(qq)
    return qp, qq, a_others, a_const, b_others, b_const


def _unprepare_pair(c: ReversibleCircuit, qp: int, qq: int, a_others: list[int], a_const: int, b_others: list[int], b_const: int) -> None:
    if b_const:
        c.x(qq)
    for qj in b_others:
        c.cx(qj, qq)
    if a_const:
        c.x(qp)
    for qi in a_others:
        c.cx(qi, qp)


def _emit_out_unmix(c: ReversibleCircuit, out: list[int], out_masks: list[int]) -> None:
    rows = list(out_masks)
    for col in range(8):
        bit = 1 << col
        piv = -1
        for r in range(col, 8):
            if rows[r] & bit:
                piv = r
                break
        if piv != col:
            rows[col], rows[piv] = rows[piv], rows[col]
            c.cx(out[col], out[piv])
            c.cx(out[piv], out[col])
            c.cx(out[col], out[piv])
        rc = rows[col]
        for r in range(8):
            if r != col and (rows[r] & bit):
                rows[r] ^= rc
                c.cx(out[col], out[r])


def _emit_circuit_multibatch(n: int, sol) -> ReversibleCircuit:
    B, r_seq, build_ops, batch_packs, final_out_masks = sol
    r_max = r_seq[0]
    n_qubits = n + 8 + B
    c = ReversibleCircuit(n_qubits)
    out = list(range(n, n + 8))
    anc = list(range(n + 8, n + 8 + B))
    f_q_build = list(range(n)) + anc + out[:r_max]

    for idx, (a_mask, a_const, b_mask, b_const) in enumerate(build_ops):
        st = _prepare_pair(c, f_q_build, a_mask, a_const, b_mask, b_const)
        c.and_compute(st[0], st[1], f_q_build[n + idx])
        _unprepare_pair(c, *st)

    def emit_batch(f_q_base: list[int], out_batch: list[int], pack) -> None:
        locked_k, G_ext, lin_S, const, stage_ops, lin_M = pack
        n_out = len(out_batch)
        ext_q = f_q_base + [out_batch[i] for i in range(locked_k)]

        def emit_ops(ops):
            for u_M, v_M, W in ops:
                u_S = _comb(G_ext, u_M)
                v_S = _comb(G_ext, v_M)
                st = _prepare_pair(c, ext_q, u_S, 0, v_S, 0)
                if len(W) == 1:
                    c.ccx(st[0], st[1], out_batch[W[0]])
                else:
                    t0 = out_batch[W[0]]
                    for j in W[1:]:
                        c.cx(t0, out_batch[j])
                    c.ccx(st[0], st[1], t0)
                    for j in W[1:]:
                        c.cx(t0, out_batch[j])
                _unprepare_pair(c, *st)

        for stage in range(locked_k):
            emit_ops(stage_ops[stage])
            if const[stage]:
                c.x(out_batch[stage])
            lm = lin_S[stage] ^ _comb(G_ext, lin_M[stage])
            t = lm
            while t:
                lsb = t & -t
                c.cx(ext_q[lsb.bit_length() - 1], out_batch[stage])
                t ^= lsb

        emit_ops(stage_ops[locked_k])
        for j in range(locked_k, n_out):
            if const[j]:
                c.x(out_batch[j])
            lm = lin_S[j] ^ _comb(G_ext, lin_M[j])
            t = lm
            while t:
                lsb = t & -t
                c.cx(ext_q[lsb.bit_length() - 1], out_batch[j])
                t ^= lsb

    prev_r = 8
    for p_idx, cur_r in enumerate(r_seq):
        if p_idx > 0:
            for idx in range(B + prev_r - 1, B + cur_r - 1, -1):
                a_mask, a_const, b_mask, b_const = build_ops[idx]
                st = _prepare_pair(c, f_q_build, a_mask, a_const, b_mask, b_const)
                c.and_uncompute(st[0], st[1], f_q_build[n + idx])
                _unprepare_pair(c, *st)
        f_q_cur = list(range(n)) + anc + out[:cur_r] + out[prev_r:]
        emit_batch(f_q_cur, out[cur_r:prev_r], batch_packs[p_idx])
        prev_r = cur_r

    if final_out_masks is not None:
        _emit_out_unmix(c, out, final_out_masks)

    for idx in range(B - 1, -1, -1):
        a_mask, a_const, b_mask, b_const = build_ops[idx]
        st = _prepare_pair(c, f_q_build, a_mask, a_const, b_mask, b_const)
        c.and_uncompute(st[0], st[1], f_q_build[n + idx])
        _unprepare_pair(c, *st)

    return c


def _solve_best_decomposition(
    A: list[list[int]],
    M_ext: int,
    locked_k: int,
    M_base: int,
    legacy_strategies,
    seed_base: int,
):
    n_out = len(A)
    best_q = 10**9
    best_ops = None
    best_lin = None

    if n_out <= 4:
        fc_modes = ("ladder_phi", "collapse_chain", "strict_phi", "anchor_phi")
        if locked_k > 0 and n_out >= 3:
            fc_modes = ("ladder_phi", "collapse_chain", "strict_phi", "anchor_phi", "strict_lock")
        if n_out <= 2:
            fc_modes = ("ladder_phi", "strict_phi")
        for m_idx, mode in enumerate(fc_modes):
            s_rng = random.Random(seed_base + m_idx * 13)
            s_ops, lin_M = _decompose_full_coset(A, M_ext, locked_k, M_base, mode, s_rng)
            q = sum(len(ops) for ops in s_ops)
            if q < best_q:
                best_q = q
                best_ops = s_ops
                best_lin = lin_M

    if n_out >= 3 and legacy_strategies:
        for s_idx, (init_rb, min_m, hm_mode, m2_mode, use_cp, p_mode, rb_per, ul_st) in enumerate(legacy_strategies):
            s_rng = random.Random(seed_base + 500 + s_idx * 17)
            s_ops, lin_M = _decompose_matrices(
                A, M_ext, locked_k, M_base, init_rb, min_m, hm_mode, m2_mode, use_cp, p_mode, rb_per, ul_st, s_rng
            )
            q = sum(len(ops) for ops in s_ops)
            if q < best_q:
                best_q = q
                best_ops = s_ops
                best_lin = lin_M

    return best_q, best_ops, best_lin


def _eval_k0_sub(
    tt: list[int],
    forb: list[tuple[int, int]],
    N: int,
    target_tts: list[int],
    legacy_strategies,
    n_proj: int,
    shift_bits: int,
    joint_bits: int,
    rng: random.Random,
    eval_all_projs: bool = False,
    try_extra_m: bool = False,
    eval_top: int = 1,
):
    S = len(tt)
    n_out = len(target_tts)
    M_min = 2
    while 1 + S + M_min * (M_min - 1) // 2 < N:
        M_min += 1
    if M_min > S:
        M_min = S

    projections = []
    if N == 64 and n_out == 1 and M_min > 3:
        M_sub = M_min - 1
        for _ in range(16):
            G = _pick_subspace(S, M_sub, forb, rng)
            res = _try_projection_targets(tt, G, N, target_tts, require_full=False)
            if res is not None:
                A, lin_S, const, null_rels = res
                _optimize_null_shifts(A, lin_S, const, null_rels, M_sub, max_bits=shift_bits, early_rk=4)
                projections.append((M_sub, G, A, lin_S, const))
                if len(projections) >= 3:
                    break

    m_stop = min(S, M_min + 1) if try_extra_m else S
    got_any = False
    for M_try in range(M_min, S + 1):
        if M_try == S:
            G = [1 << i for i in range(S)]
            res = _try_projection_targets(tt, G, N, target_tts, require_full=(n_out > 1))
            if res is not None:
                A, lin_S, const, null_rels = res
                erk = 4 if (n_out == 1 and N == 64) else (6 if (N == 64 and M_try >= 12) else None)
                _optimize_null_shifts_joint(
                    A, lin_S, const, null_rels, M_try,
                    max_bits=shift_bits, joint_bits=joint_bits, early_rk=erk,
                )
                projections.append((M_try, G, A, lin_S, const))
                got_any = True
            break
        max_attempts = n_proj + 4
        got_this_m = 0
        for _ in range(max_attempts):
            G = _pick_subspace(S, M_try, forb, rng)
            res = _try_projection_targets(tt, G, N, target_tts, require_full=(n_out > 1))
            if res is not None:
                A, lin_S, const, null_rels = res
                erk = 4 if (n_out == 1 and N == 64) else None
                _optimize_null_shifts_joint(
                    A, lin_S, const, null_rels, M_try,
                    max_bits=shift_bits, joint_bits=joint_bits, early_rk=erk,
                )
                projections.append((M_try, G, A, lin_S, const))
                got_this_m += 1
                got_any = True
                if got_this_m >= n_proj:
                    break
        if got_any and (not try_extra_m or M_try >= m_stop):
            break

    if not projections:
        return None

    if eval_all_projs:
        eval_projs = projections
    else:
        projections.sort(key=lambda pr: _phi_sum(pr[2], pr[0]))
        eval_projs = projections[:eval_top]

    best_q = 10**9
    best_pack = None
    for proj_idx, (M, G, A, lin_S, const) in enumerate(eval_projs):
        leg = legacy_strategies if (proj_idx == 0 or n_out > 4) else None
        q, s_ops, lin_M = _solve_best_decomposition(
            A, M, 0, M, leg, 1000 + proj_idx * 41
        )
        if q < best_q:
            best_q = q
            best_pack = (0, G, lin_S, const, s_ops, lin_M)
    return best_q, best_pack


def _eval_k1_sub(
    tt: list[int],
    forb: list[tuple[int, int]],
    pivots: list[int],
    N: int,
    target_tts: list[int],
    legacy_strategies,
    n_proj: int,
    shift_bits: int,
    joint_bits: int,
    rng: random.Random,
    eval_all_projs: bool = False,
    eval_top: int = 1,
):
    S = len(tt)
    n_out = len(target_tts)
    valid_m0 = _find_in_span_masks(target_tts, pivots)
    if not valid_m0:
        return None

    M_min = 2
    while 1 + (S + 1) + M_min * (M_min - 1) // 2 < N:
        M_min += 1
    if M_min > S:
        M_min = S

    cand_m0 = valid_m0[:12]
    candidates = []
    for M_base in range(M_min, S + 1):
        M_ext = M_base + 1
        idx_map_0 = list(range(M_base))
        idx_map_1 = list(range(M_base - 1)) + [M_base]
        early_rk0 = max(0, (M_base - 5) if (M_base & 1) else (M_base - 4))

        for _ in range(n_proj + 3):
            G_sub = _pick_subspace(S, M_base - 1, forb, rng)
            G_0 = _extend_basis(G_sub, S, M_base, forb, rng)
            G_1 = G_sub + [1 << S]
            G_ext = G_0 + [1 << S]

            screened = []
            for m0 in cand_m0:
                E0_tt = _comb(target_tts, m0)
                res0 = _try_projection_targets(tt, G_0, N, [E0_tt], require_full=False)
                if res0 is None:
                    continue
                A0_l, lin0_l, c0_l, nr0 = res0
                _optimize_null_shifts(A0_l, lin0_l, c0_l, nr0, M_base, max_bits=min(13, shift_bits + 1))
                rk0 = _gf2_rank(A0_l[0], M_base)
                screened.append((rk0, m0, E0_tt, A0_l, lin0_l, c0_l))
                if rk0 <= early_rk0 - 2:
                    break
            if not screened:
                continue
            screened.sort(key=lambda item: item[0])

            best_m0_pack = None
            best_m0_metric = 10**9
            for rk0, m0, E0_tt, A0_l, lin0_l, c0_l in screened[:2]:
                sub_masks = _complete_basis_masks([m0], n_out)
                E_rest_tt = [_comb(target_tts, sm) for sm in sub_masks[1:]]
                res1 = _try_projection_targets(tt + [E0_tt], G_1, N, E_rest_tt, require_full=True)
                if res1 is None:
                    continue
                A1_l, lin1_l, c1_l, nr1 = res1
                A0_ext = _embed_mat(A0_l[0], idx_map_0, M_ext)
                A1_ext = _optimize_null_shifts_k1(
                    A0_ext, A1_l, lin1_l, c1_l, nr1, idx_map_1,
                    M_base, M_ext, max_bits=shift_bits, joint_bits=joint_bits,
                )
                A_ext = [A0_ext] + A1_ext
                lin_S_ext = lin0_l + lin1_l
                const_ext = c0_l + c1_l
                metric = rk0 * (1 << (n_out - 1)) + _phi_sum(A_ext, M_ext)
                if metric < best_m0_metric:
                    best_m0_metric = metric
                    best_m0_pack = (M_base, M_ext, G_ext, A_ext, lin_S_ext, const_ext, sub_masks, metric)
            if best_m0_pack is not None:
                candidates.append(best_m0_pack)
                if len(candidates) >= n_proj:
                    break
        if candidates:
            break

    if not candidates:
        return None

    if eval_all_projs:
        eval_projs = candidates
    else:
        candidates.sort(key=lambda item: item[7])
        eval_projs = candidates[:eval_top]

    best_q = 10**9
    best_res = None
    for proj_idx, (M_base, M_ext, G_ext, A_ext, lin_S_ext, const_ext, sub_masks, _) in enumerate(eval_projs):
        leg = legacy_strategies if proj_idx == 0 else None
        q, s_ops, lin_M = _solve_best_decomposition(
            A_ext, M_ext, 1, M_base, leg, 2000 + proj_idx * 41
        )
        if q < best_q:
            best_q = q
            best_res = (q, (1, G_ext, lin_S_ext, const_ext, s_ops, lin_M), sub_masks)
    return best_res


def _eval_n6(D_tt: list[int]) -> ReversibleCircuit:
    n = 6
    N = 64
    legacy_sub = [(True, 3, "balanced", "absorb_first", True, "gap", 4, True)]

    best_score = 10**18
    best_sol = None

    S1 = 11
    M_base = 11
    M_ext = 13
    idx_map_0 = list(range(11))
    idx_map_1 = list(range(10)) + [11]
    idx_map_2 = list(range(9)) + [11, 12]

    seed_packs = []
    for seed in range(1, 350):
        rng = random.Random(7000 + seed)
        tt11, build_ops, pivots, _ = _build_basis_steps(n, S1, rng)
        valid_m0 = _find_in_span_masks(D_tt, pivots)
        if not valid_m0:
            continue

        forb = _make_forb(n, build_ops)
        G_sub2 = _pick_subspace(S1, 9, forb, rng)
        G_sub = _extend_basis(G_sub2, S1, 10, forb, rng)
        G_0 = _extend_basis(G_sub, S1, 11, forb, rng)
        G_1 = G_sub + [1 << S1]
        G_2 = G_sub2 + [1 << S1, 1 << (S1 + 1)]
        G_ext = G_0 + [1 << S1, 1 << (S1 + 1)]

        best_m0_data = None
        for m0 in valid_m0[:4]:
            E0_tt = _comb(D_tt, m0)
            res0 = _try_projection_targets(tt11, G_0, N, [E0_tt], require_full=False)
            if res0 is None:
                continue
            A0_l, lin0_l, c0_l, nr0 = res0
            _optimize_null_shifts(A0_l, lin0_l, c0_l, nr0, M_base, max_bits=12, early_rk=4)
            rk0 = _gf2_rank(A0_l[0], M_base)
            if best_m0_data is None or rk0 < best_m0_data[0]:
                best_m0_data = (rk0, m0, E0_tt, A0_l, lin0_l, c0_l)
            if rk0 <= 4:
                break
        if best_m0_data is None:
            continue

        rk0, m0, E0_tt, A0_l, lin0_l, c0_l = best_m0_data
        piv1 = list(pivots)
        for j in range(S1):
            v = tt11[j] & E0_tt
            while v:
                p = v.bit_length() - 1
                b = piv1[p]
                if not b:
                    piv1[p] = v
                    break
                v ^= b
        valid_m1 = [m for m in _find_in_span_masks(D_tt, piv1) if m != m0]
        if not valid_m1:
            continue

        best_pack_for_seed = None
        best_metric = 10**9
        for m1 in valid_m1[:8]:
            E1_tt = _comb(D_tt, m1)
            res1 = _try_projection_targets(tt11 + [E0_tt], G_1, N, [E1_tt], require_full=False)
            if res1 is None:
                continue
            A1_l, lin1_l, c1_l, nr1 = res1
            _optimize_null_shifts(A1_l, lin1_l, c1_l, nr1, M_base, max_bits=12, early_rk=4)
            rk1 = _gf2_rank(A1_l[0], M_base)
            if rk0 + rk1 >= best_metric:
                continue

            all_masks = _complete_basis_masks([m0, m1], 8)
            E_rest_tt = [_comb(D_tt, m) for m in all_masks[2:]]
            res2 = _try_projection_targets(tt11 + [E0_tt, E1_tt], G_2, N, E_rest_tt, require_full=True)
            if res2 is None:
                continue
            A2_l, lin2_l, c2_l, nr2 = res2
            _optimize_null_shifts(A2_l, lin2_l, c2_l, nr2, M_base, max_bits=12, early_rk=4)

            rks2 = [_gf2_rank(A2_l[i], M_base) for i in range(6)]
            order6 = sorted(range(6), key=lambda idx: rks2[idx])
            metric = rk0 + rk1 + rks2[order6[0]]
            if metric < best_metric:
                best_metric = metric
                all_masks_ord = all_masks[:2] + [all_masks[2 + i] for i in order6]
                A2_es = [_embed_mat(A2_l[i], idx_map_2, M_ext) for i in order6]
                lin2s = [lin2_l[i] for i in order6]
                c2s = [c2_l[i] for i in order6]
                best_pack_for_seed = (
                    metric, tt11, build_ops, G_ext, all_masks_ord,
                    _embed_mat(A0_l[0], idx_map_0, M_ext), lin0_l[0], c0_l[0],
                    _embed_mat(A1_l[0], idx_map_1, M_ext), lin1_l[0], c1_l[0],
                    A2_es, lin2s, c2s,
                )

        if best_pack_for_seed is not None:
            seed_packs.append(best_pack_for_seed)
            if len(seed_packs) >= 12:
                break

    seed_packs.sort(key=lambda item: item[0])

    for sp_idx, sp in enumerate(seed_packs[:8]):
        (
            _, tt11, build_ops, G_ext1, all_masks,
            A0_e, lin0, c0, A1_e, lin1, c1, A2_es, lin2s, c2s,
        ) = sp

        # 1. Zero-ancilla Q = 14 (B = 0, r_1 = 5): 3+2+3 and 3+3+2
        masks_b1_3 = all_masks[:3]
        rem5 = all_masks[3:]
        A_ext1_3 = [A0_e, A1_e, A2_es[0]]
        lin_S1_3 = [lin0, lin1, lin2s[0]]
        const1_3 = [c0, c1, c2s[0]]
        q1_3, s_ops1_3, lin_M1_3 = _solve_best_decomposition(
            A_ext1_3, M_ext, 2, M_base, legacy_sub, 3100 + sp_idx * 97
        )
        b1_pack_3 = (2, G_ext1, lin_S1_3, const1_3, s_ops1_3, lin_M1_3)
        E_b1_3_tt = [_comb(D_tt, m) for m in masks_b1_3]

        # 1a. Q = 14, 3 + 2 + 3: out[5..7], out[3..4], out[0..2]
        tt2_a = tt11[:9] + E_b1_3_tt
        forb2_a = _make_forb(n, build_ops[:3])
        splits_23 = [
            (rem5[0:2], rem5[2:5]),
            (rem5[1:3], [rem5[0], rem5[3], rem5[4]]),
            (rem5[3:5], rem5[0:3]),
        ]
        for s_idx, (masks_b2, masks_b3) in enumerate(splits_23[:2 if sp_idx >= 3 else 3]):
            b_rng = random.Random(4100 + sp_idx * 97 + s_idx * 19)
            b2_res = _eval_k0_sub(
                tt2_a, forb2_a, N, [_comb(D_tt, m) for m in masks_b2], legacy_sub,
                n_proj=2, shift_bits=12, joint_bits=11, rng=b_rng, eval_all_projs=True, try_extra_m=True,
            )
            if b2_res is None:
                continue
            q2, b2_pack = b2_res
            E_b2_tt = [_comb(D_tt, m) for m in masks_b2]
            tt3 = tt11[:6] + E_b2_tt + E_b1_3_tt
            piv3, dim3 = _span_pivots(tt3, N)
            b3_res = None
            actual_masks_b3 = masks_b3
            if dim3 == N:
                b3_res = _eval_k0_sub(
                    tt3, [], N, [_comb(D_tt, m) for m in masks_b3], legacy_sub,
                    n_proj=2, shift_bits=12, joint_bits=10, rng=b_rng, eval_all_projs=True, try_extra_m=True,
                )
            else:
                k1_r = _eval_k1_sub(
                    tt3, [], piv3, N, [_comb(D_tt, m) for m in masks_b3], legacy_sub,
                    n_proj=2, shift_bits=11, joint_bits=10, rng=b_rng, eval_all_projs=True,
                )
                if k1_r is not None:
                    q3, b3_pack, sub_m3 = k1_r
                    b3_res = (q3, b3_pack)
                    actual_masks_b3 = [_comb(masks_b3, sm) for sm in sub_m3]
            if b3_res is not None:
                q3, b3_pack = b3_res
                sc = (5 + q1_3 + q2 + q3) * 14
                if sc < best_score:
                    best_score = sc
                    final_m = actual_masks_b3 + masks_b2 + masks_b1_3
                    best_sol = (0, [5, 3, 0], build_ops, [b1_pack_3, b2_pack, b3_pack], final_m)

        # 1b. Q = 14, 3 + 3 + 2: out[5..7], out[2..4], out[0..1]
        tt2_b = tt11[:8] + E_b1_3_tt
        forb2_b = _make_forb(n, build_ops[:2])
        piv2, dim2 = _span_pivots(tt2_b, N)
        valid_splits_32 = []
        if dim2 == N:
            valid_splits_32.append((rem5[:3], rem5[3:]))
            valid_splits_32.append(([rem5[0], rem5[2], rem5[4]], [rem5[1], rem5[3]]))
        else:
            for idxs in combinations(range(5), 3):
                cand_b2 = [rem5[i] for i in idxs]
                if _find_in_span_masks([_comb(D_tt, m) for m in cand_b2], piv2):
                    cand_b3 = [rem5[i] for i in range(5) if i not in idxs]
                    valid_splits_32.append((cand_b2, cand_b3))
                    if len(valid_splits_32) >= 2:
                        break
        for s_idx, (masks_b2, masks_b3) in enumerate(valid_splits_32):
            b_rng = random.Random(4200 + sp_idx * 97 + s_idx * 23)
            b2_res = None
            actual_masks_b2 = masks_b2
            if dim2 == N:
                b2_res = _eval_k0_sub(
                    tt2_b, forb2_b, N, [_comb(D_tt, m) for m in masks_b2], legacy_sub,
                    n_proj=2, shift_bits=12, joint_bits=10, rng=b_rng, eval_all_projs=True, try_extra_m=True,
                )
            else:
                k1_r = _eval_k1_sub(
                    tt2_b, forb2_b, piv2, N, [_comb(D_tt, m) for m in masks_b2], legacy_sub,
                    n_proj=2, shift_bits=11, joint_bits=10, rng=b_rng, eval_all_projs=True,
                )
                if k1_r is not None:
                    q2, b2_pack, sub_m2 = k1_r
                    b2_res = (q2, b2_pack)
                    actual_masks_b2 = [_comb(masks_b2, sm) for sm in sub_m2]
            if b2_res is not None:
                q2, b2_pack = b2_res
                E_b2_tt = [_comb(D_tt, m) for m in actual_masks_b2]
                tt3 = tt11[:6] + E_b2_tt + E_b1_3_tt
                b3_res = _eval_k0_sub(
                    tt3, [], N, [_comb(D_tt, m) for m in masks_b3], legacy_sub,
                    n_proj=2, shift_bits=13, joint_bits=12, rng=b_rng, eval_all_projs=True, try_extra_m=True,
                )
                if b3_res is not None:
                    q3, b3_pack = b3_res
                    sc = (5 + q1_3 + q2 + q3) * 14
                    if sc < best_score:
                        best_score = sc
                        final_m = masks_b3 + actual_masks_b2 + masks_b1_3
                        best_sol = (0, [5, 2, 0], build_ops, [b1_pack_3, b2_pack, b3_pack], final_m)

        # 2. One-ancilla Q = 15 (B = 1, r = 4): 2-batch 4 + 4 (on top 4 seeds)
        if sp_idx < 4:
            B = 1
            Q = 15
            masks_b1 = all_masks[:4]
            masks_b2 = all_masks[4:]
            A_ext1 = [A0_e, A1_e, A2_es[0], A2_es[1]]
            lin_S1 = [lin0, lin1, lin2s[0], lin2s[1]]
            const1 = [c0, c1, c2s[0], c2s[1]]
            q1, s_ops1, lin_M1 = _solve_best_decomposition(
                A_ext1, M_ext, 2, M_base, legacy_sub, 3300 + sp_idx * 97
            )
            b1_pack = (2, G_ext1, lin_S1, const1, s_ops1, lin_M1)
            E_b1_tt = [_comb(D_tt, m) for m in masks_b1]
            tt2 = tt11[:n + B] + E_b1_tt
            forb2 = _make_forb(n, build_ops[:B])
            b2_rng = random.Random(4300 + sp_idx * 97)
            piv2_4, dim2_4 = _span_pivots(tt2, N)
            b2_res = None
            actual_masks_b2 = masks_b2
            if dim2_4 == N:
                b2_res = _eval_k0_sub(
                    tt2, forb2, N, [_comb(D_tt, m) for m in masks_b2], legacy_sub,
                    n_proj=2, shift_bits=11, joint_bits=9, rng=b2_rng, eval_all_projs=True, try_extra_m=True,
                )
            else:
                k1_r = _eval_k1_sub(
                    tt2, forb2, piv2_4, N, [_comb(D_tt, m) for m in masks_b2], legacy_sub,
                    n_proj=2, shift_bits=11, joint_bits=9, rng=b2_rng, eval_all_projs=True,
                )
                if k1_r is not None:
                    q2, b2_pack, sub_m2 = k1_r
                    b2_res = (q2, b2_pack)
                    actual_masks_b2 = [_comb(masks_b2, sm) for sm in sub_m2]
            if b2_res is not None:
                q2, b2_pack = b2_res
                sc = (5 + q1 + q2) * Q
                if sc < best_score:
                    best_score = sc
                    best_sol = (B, [4, 0], build_ops, [b1_pack, b2_pack], actual_masks_b2 + masks_b1)

    if best_sol is None:
        rng = random.Random(42)
        tt13, ops13, _, _ = _build_basis_steps(n, None, rng)
        r0 = _eval_k0_sub(
            tt13, _make_forb(n, ops13), N, D_tt, legacy_sub,
            n_proj=2, shift_bits=10, joint_bits=0, rng=rng, eval_all_projs=True,
        )
        _, pack0 = r0
        best_sol = (len(ops13), [0], ops13, [pack0], None)

    return _emit_circuit_multibatch(n, best_sol)


def _eval_n10(D_tt: list[int]) -> ReversibleCircuit:
    n = 10
    N = 1024
    legacy_sub = [(True, 3, "balanced", "absorb_first", True, "gap", 4, True)]
    legacy_k0 = [(True, 3, "balanced", "absorb_first", True, "gap", 4, False)]

    best_score = 10**18
    best_sol = None

    bases_47 = []
    for seed in (42, 137, 271, 503, 733, 911, 1231, 1607):
        b_rng = random.Random(seed)
        tt47, ops47, piv47, dim47 = _build_basis_steps(n, 47, b_rng)
        valid_m0 = _find_in_span_masks(D_tt, piv47)
        if valid_m0:
            v_basis = _extract_basis(valid_m0, 8)
            bases_47.append((seed, tt47, ops47, piv47, dim47, v_basis))
            if len(bases_47) >= 3:
                break

    for b_idx, (seed, tt47, ops47, piv47, dim47, v_basis) in enumerate(bases_47):
        all_masks = _complete_basis_masks(v_basis, 8)

        # 1. Q = 51 (B = 33), 2-batch 4 + 4: r_seq = [4, 0]
        sub_rng = random.Random(seed * 31 + 101)
        masks_b1 = all_masks[:4]
        masks_b2 = all_masks[4:]
        b1_res = _eval_k1_sub(
            tt47, _make_forb(n, ops47), piv47, N, [_comb(D_tt, m) for m in masks_b1], legacy_sub,
            n_proj=3, shift_bits=12, joint_bits=9, rng=sub_rng, eval_all_projs=False, eval_top=2,
        )
        if b1_res is not None:
            q1, b1_pack, sub_m1 = b1_res
            actual_masks_b1 = [_comb(masks_b1, sm) for sm in sub_m1]
            E_b1_tt = [_comb(D_tt, m) for m in actual_masks_b1]
            tt2 = tt47[:43] + E_b1_tt
            b2_res = _eval_k0_sub(
                tt2, _make_forb(n, ops47[:33]), N, [_comb(D_tt, m) for m in masks_b2], legacy_k0,
                n_proj=3, shift_bits=12, joint_bits=9, rng=sub_rng, eval_all_projs=False, eval_top=2,
            )
            if b2_res is not None:
                q2, b2_pack = b2_res
                sc = (37 + q1 + q2) * 51
                if sc < best_score:
                    best_score = sc
                    best_sol = (33, [4, 0], ops47, [b1_pack, b2_pack], masks_b2 + actual_masks_b1)

        # 2. Q = 50 (B = 32), 3-batch 3 + 2 + 3 and 3 + 3 + 2 (sharing Batch 1, on first 2 bases)
        if b_idx < 2:
            sub_rng = random.Random(seed * 31 + 202)
            masks_b1_3 = all_masks[:3]
            b1_res3 = _eval_k1_sub(
                tt47, _make_forb(n, ops47), piv47, N, [_comb(D_tt, m) for m in masks_b1_3], legacy_sub,
                n_proj=2, shift_bits=12, joint_bits=10, rng=sub_rng, eval_all_projs=False, eval_top=1,
            )
            if b1_res3 is not None:
                q1, b1_pack, sub_m1 = b1_res3
                actual_masks_b1 = [_comb(masks_b1_3, sm) for sm in sub_m1]
                E_b1_tt = [_comb(D_tt, m) for m in actual_masks_b1]

                # 2a. 3 + 2 + 3: r_seq = [5, 3, 0]
                masks_b2_a = all_masks[3:5]
                masks_b3_a = all_masks[5:8]
                tt2_a = tt47[:45] + E_b1_tt
                b2_res_a = _eval_k0_sub(
                    tt2_a, _make_forb(n, ops47[:35]), N, [_comb(D_tt, m) for m in masks_b2_a], None,
                    n_proj=2, shift_bits=12, joint_bits=11, rng=sub_rng, eval_all_projs=False, eval_top=1,
                )
                if b2_res_a is not None:
                    q2, b2_pack = b2_res_a
                    E_b2_tt = [_comb(D_tt, m) for m in masks_b2_a]
                    tt3_a = tt47[:42] + E_b2_tt + E_b1_tt
                    forb3_a = _make_forb(n, ops47[:32])
                    b3_res_a = _eval_k0_sub(
                        tt3_a, forb3_a, N, [_comb(D_tt, m) for m in masks_b3_a], legacy_k0,
                        n_proj=2, shift_bits=12, joint_bits=10, rng=sub_rng, eval_all_projs=False, eval_top=1,
                    )
                    actual_masks_b3 = masks_b3_a
                    if b3_res_a is None:
                        piv3, _ = _span_pivots(tt3_a, N)
                        k1_r = _eval_k1_sub(
                            tt3_a, forb3_a, piv3, N, [_comb(D_tt, m) for m in masks_b3_a], legacy_sub,
                            n_proj=1, shift_bits=11, joint_bits=9, rng=sub_rng, eval_all_projs=False, eval_top=1,
                        )
                        if k1_r is not None:
                            b3_res_a = (k1_r[0], k1_r[1])
                            actual_masks_b3 = [_comb(masks_b3_a, sm) for sm in k1_r[2]]
                    if b3_res_a is not None:
                        q3, b3_pack = b3_res_a
                        sc = (37 + q1 + q2 + q3) * 50
                        if sc < best_score:
                            best_score = sc
                            final_m = actual_masks_b3 + masks_b2_a + actual_masks_b1
                            best_sol = (32, [5, 3, 0], ops47, [b1_pack, b2_pack, b3_pack], final_m)

                # 2b. 3 + 3 + 2: r_seq = [5, 2, 0]
                masks_b2_b = all_masks[3:6]
                masks_b3_b = all_masks[6:8]
                tt2_b = tt47[:44] + E_b1_tt
                forb2_b = _make_forb(n, ops47[:34])
                b2_res_b = _eval_k0_sub(
                    tt2_b, forb2_b, N, [_comb(D_tt, m) for m in masks_b2_b], legacy_k0,
                    n_proj=2, shift_bits=12, joint_bits=10, rng=sub_rng, eval_all_projs=False, eval_top=1,
                )
                actual_masks_b2 = masks_b2_b
                if b2_res_b is None:
                    piv2, _ = _span_pivots(tt2_b, N)
                    k1_r = _eval_k1_sub(
                        tt2_b, forb2_b, piv2, N, [_comb(D_tt, m) for m in masks_b2_b], legacy_sub,
                        n_proj=1, shift_bits=11, joint_bits=9, rng=sub_rng, eval_all_projs=False, eval_top=1,
                    )
                    if k1_r is not None:
                        b2_res_b = (k1_r[0], k1_r[1])
                        actual_masks_b2 = [_comb(masks_b2_b, sm) for sm in k1_r[2]]
                if b2_res_b is not None:
                    q2, b2_pack = b2_res_b
                    E_b2_tt = [_comb(D_tt, m) for m in actual_masks_b2]
                    tt3_b = tt47[:42] + E_b2_tt + E_b1_tt
                    b3_res_b = _eval_k0_sub(
                        tt3_b, _make_forb(n, ops47[:32]), N, [_comb(D_tt, m) for m in masks_b3_b], None,
                        n_proj=2, shift_bits=12, joint_bits=11, rng=sub_rng, eval_all_projs=False, eval_top=1,
                    )
                    if b3_res_b is not None:
                        q3, b3_pack = b3_res_b
                        sc = (37 + q1 + q2 + q3) * 50
                        if sc < best_score:
                            best_score = sc
                            final_m = masks_b3_b + actual_masks_b2 + actual_masks_b1
                            best_sol = (32, [5, 2, 0], ops47, [b1_pack, b2_pack, b3_pack], final_m)

        # 3. Q = 52 (B = 34), 2-batch 4 + 4 with S = 48 (both k = 0, M = 45, no lock) on first 2 bases
        if b_idx < 2:
            ext_rng = random.Random(seed * 97 + 7)
            tt48, ops48, _, _ = _build_basis_steps(n, 48, ext_rng, init_state=(tt47, ops47, piv47, dim47))
            if len(ops48) == 38:
                sub_rng = random.Random(seed * 31 + 303)
                r1 = _eval_k0_sub(
                    tt48, _make_forb(n, ops48), N, D_tt[4:8], legacy_k0,
                    n_proj=3, shift_bits=12, joint_bits=9, rng=sub_rng, eval_all_projs=False, eval_top=2,
                )
                if r1 is not None:
                    q1, p1 = r1
                    tt2_48 = tt48[:44] + D_tt[4:8]
                    r2 = _eval_k0_sub(
                        tt2_48, _make_forb(n, ops48[:34]), N, D_tt[0:4], legacy_k0,
                        n_proj=3, shift_bits=12, joint_bits=9, rng=sub_rng, eval_all_projs=False, eval_top=2,
                    )
                    if r2 is not None:
                        q2, p2 = r2
                        sc = (38 + q1 + q2) * 52
                        if sc < best_score:
                            best_score = sc
                            best_sol = (34, [4, 0], ops48, [p1, p2], None)

    if best_sol is None:
        rng0 = random.Random(42)
        tt48, ops48, _, _ = _build_basis_steps(n, None, rng0)
        r0 = _eval_k0_sub(
            tt48, _make_forb(n, ops48), N, D_tt, legacy_k0,
            n_proj=1, shift_bits=10, joint_bits=0, rng=rng0, eval_all_projs=False,
        )
        _, pack0 = r0
        best_sol = (len(ops48), [0], ops48, [pack0], None)

    return _emit_circuit_multibatch(n, best_sol)


def _build_dickson(n: int, table: list[int]) -> ReversibleCircuit:
    N = 1 << n
    D_tt = []
    for bit in range(8):
        v = 0
        for x in range(N):
            if (table[x] >> bit) & 1:
                v |= 1 << x
        D_tt.append(v)

    if n == 6:
        return _eval_n6(D_tt)
    if n == 10:
        return _eval_n10(D_tt)

    rng = random.Random(42)
    tt, ops, _, _ = _build_basis_steps(n, None, rng)
    fast_strategies = [(True, 3, "balanced", "absorb_first", True, "gap", 6, False)]
    _, pack0 = _eval_k0_sub(
        tt, _make_forb(n, ops), N, D_tt, fast_strategies,
        n_proj=1, shift_bits=6, joint_bits=0, rng=rng, eval_all_projs=False,
    )
    return _emit_circuit_multibatch(n, (len(ops), [0], ops, [pack0], None))


def build(n: int) -> ReversibleCircuit:
    table = DATA[: 1 << n]
    if len(table) < (1 << n):
        table = table + [0] * ((1 << n) - len(table))
    if n <= 5:
        return _build_anf(n, table)
    return _build_dickson(n, table)
