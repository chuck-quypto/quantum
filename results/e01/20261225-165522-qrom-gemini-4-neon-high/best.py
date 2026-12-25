"""QROM via multi-batch partial-uncomputation temp-output recycling, exact pair/triple/4-paired null-shift optimization, locked and unlocked pair-split & fast-collapse Dickson factorization with tight existence thresholds."""
from itertools import combinations
import random
import time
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


def _solve_linear_rhs(rows: list[int], rhs: list[int]):
    piv_rows = []
    piv_rhs = []
    piv_cols = []
    for row, rbit in zip(rows, rhs):
        for pr, prhs, pcol in zip(piv_rows, piv_rhs, piv_cols):
            if (row >> pcol) & 1:
                row ^= pr
                rbit ^= prhs
        if row == 0:
            if rbit:
                return None
            continue
        pcol = (row & -row).bit_length() - 1
        bit = 1 << pcol
        for i in range(len(piv_rows)):
            if piv_rows[i] & bit:
                piv_rows[i] ^= row
                piv_rhs[i] ^= rbit
        piv_rows.append(row)
        piv_rhs.append(rbit)
        piv_cols.append(pcol)
    x = 0
    for prhs, pcol in zip(piv_rhs, piv_cols):
        if prhs:
            x |= 1 << pcol
    return x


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
        return sum(_gf2_rank(mat, M) for mat in A)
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


def _min_psi_4(A: list[list[int]], M: int) -> tuple[int, int]:
    """Return (min complementary 2+2 Psi, Phi_4) for m == 4."""
    combos = [None] * 16
    combos[0] = [0] * M
    rks = [0] * 16
    for s in range(1, 16):
        lsb = s & -s
        idx = lsb.bit_length() - 1
        prev = combos[s ^ lsb]
        Aj = A[idx]
        mat = [prev[r] ^ Aj[r] for r in range(M)]
        combos[s] = mat
        rks[s] = _gf2_rank(mat, M)
    subs_2d = []
    seen = set()
    for a in range(1, 16):
        for b in range(a + 1, 16):
            c = a ^ b
            if c > b:
                key = (a, b, c)
                if key not in seen:
                    seen.add(key)
                    subs_2d.append((rks[a] + rks[b] + rks[c], a, b, c))
    subs_2d.sort()
    best_psi = 10**9
    for i in range(len(subs_2d)):
        p1, a1, b1, c1 = subs_2d[i]
        if p1 * 2 >= best_psi:
            break
        s1 = {a1, b1, c1}
        for j in range(i + 1, len(subs_2d)):
            p2, a2, b2, c2 = subs_2d[j]
            if p1 + p2 >= best_psi:
                break
            if a2 not in s1 and b2 not in s1 and c2 not in s1:
                best_psi = p1 + p2
                break
    return best_psi, sum(rks[1:])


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


def _find_uv_3way(B_u: list[int], B_v: list[int], K_w: list[int], target_ans: list, rng: random.Random):
    du = len(B_u)
    dv = len(B_v)
    if du == 0 or dv == 0 or not target_ans:
        return None
    R = []
    for an in target_ans:
        rows = []
        for u0 in B_u:
            x = _solve_sym_rhs(an, u0)
            row = 0
            for q, v0 in enumerate(B_v):
                if _popcount(x & v0) & 1:
                    row |= 1 << q
            rows.append(row)
        R.append(rows)

    lu_rows = []
    lv_rows = []
    for kv in K_w:
        ru = 0
        for i, u0 in enumerate(B_u):
            if _popcount(kv & u0) & 1:
                ru |= 1 << i
        rv = 0
        for q, v0 in enumerate(B_v):
            if _popcount(kv & v0) & 1:
                rv |= 1 << q
        if ru or rv:
            lu_rows.append(ru)
            lv_rows.append(rv)

    piv_v = []
    piv_u = []
    piv_c = []
    alpha_cons = []
    for ru, rv in zip(lu_rows, lv_rows):
        for pv, pu, pc in zip(piv_v, piv_u, piv_c):
            if (rv >> pc) & 1:
                rv ^= pv
                ru ^= pu
        if rv == 0:
            if ru:
                alpha_cons.append(ru)
            continue
        pc = (rv & -rv).bit_length() - 1
        bit = 1 << pc
        for idx in range(len(piv_v)):
            if piv_v[idx] & bit:
                piv_v[idx] ^= rv
                piv_u[idx] ^= ru
        piv_v.append(rv)
        piv_u.append(ru)
        piv_c.append(pc)

    A_basis = _nullspace_basis(alpha_cons, du) if alpha_cons else [1 << i for i in range(du)]
    da = len(A_basis)
    if da == 0:
        return None

    if da <= 5:
        cands = [_comb(A_basis, mask) for mask in range(1, 1 << da)]
    else:
        cands = list(A_basis)
        for _ in range(40):
            cands.append(_comb(A_basis, rng.randrange(1, 1 << da)))

    ones_rhs = [1] * len(target_ans)
    for alpha in cands:
        b_rows = []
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
            b_rows.append(row)
        if not ok:
            continue
        all_rows = piv_v + b_rows
        all_rhs = [_popcount(pu & alpha) & 1 for pu in piv_u] + ones_rhs
        beta = _solve_linear_rhs(all_rows, all_rhs)
        if beta is None or beta == 0:
            continue
        u = _comb(B_u, alpha)
        v = _comb(B_v, beta)
        if u and v and u != v:
            return u, v
    return None


def _level0_find_uv(B_cur: list[int], target_ans: list, rem_kers: list[list[int]], rng: random.Random):
    if len(B_cur) < 2 or not target_ans:
        return None
    k_t = len(target_ans)
    min_v = max(2, (k_t + 2) // 2)
    if rem_kers and len(B_cur) >= min_v:
        B_u = B_cur
        B_v = B_cur
        u_sh = False
        v_sh = False
        unshielded_kers = []
        for ker in rem_kers:
            Bu_n = _restrict_basis_orth(B_u, ker)
            Bv_n = _restrict_basis_orth(B_v, ker)
            ok_u = len(Bu_n) >= 1
            ok_v = len(Bv_n) >= min_v
            if ok_u and ok_v:
                if len(Bv_n) - min_v >= len(Bu_n) - 1:
                    B_v = Bv_n
                    v_sh = True
                else:
                    B_u = Bu_n
                    u_sh = True
            elif ok_v:
                B_v = Bv_n
                v_sh = True
            elif ok_u:
                B_u = Bu_n
                u_sh = True
            else:
                unshielded_kers.append(ker)

        if unshielded_kers:
            kw_cur = []
            max_kw = len(B_u) + len(B_v) - min_v - 1
            for ker in unshielded_kers:
                if len(kw_cur) + len(ker) <= max_kw:
                    kw_cur.extend(ker)
                if len(kw_cur) >= max_kw:
                    break
            if kw_cur:
                uv = _find_uv_3way(B_u, B_v, kw_cur, target_ans, rng)
                if uv is not None:
                    return uv

        if u_sh or v_sh:
            if len(B_v) >= len(B_u) and len(B_v) >= 2:
                uv = _find_uv_shielded(B_v, B_u, target_ans, rng)
            elif len(B_u) >= 2:
                uv = _find_uv_shielded(B_u, B_v, target_ans, rng)
            else:
                uv = None
            if uv is not None:
                return uv
            if u_sh and v_sh:
                uv = _find_uv_shielded(B_cur, B_u, target_ans, rng)
                if uv is not None:
                    return uv
                uv = _find_uv_shielded(B_cur, B_v, target_ans, rng)
                if uv is not None:
                    return uv

    return _find_uv_from_forms(B_cur, _build_proj_forms_ans(B_cur, target_ans), rng)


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


def _verify_decomp(A: list[list[int]], M_ext: int, locked_k: int, M_base: int, stage_ops, lin_M: list[int]) -> bool:
    m = len(A)
    if len(stage_ops) != locked_k + 1 or len(lin_M) != m:
        return False
    rec = [[0] * M_ext for _ in range(m)]
    lrec = [0] * m
    for st, ops in enumerate(stage_ops):
        forb_mask = 0
        if st < locked_k:
            for r in range(st, locked_k):
                forb_mask |= 1 << (M_base + r)
        for u, v, W in ops:
            if not u or not v or u == v:
                return False
            if (u & forb_mask) or (v & forb_mask):
                return False
            uv = u & v
            for j in W:
                if j < st or j >= m:
                    return False
                _apply_uv_mat(rec[j], u, v)
                lrec[j] ^= uv
        if st < locked_k and rec[st] != A[st]:
            return False
    return rec == A and lrec == lin_M


def _decompose_full_coset(
    A_init: list[list[int]],
    M_ext: int,
    locked_k: int,
    M_base: int,
    mode: str,
    rng: random.Random,
):
    """GL(m, 2)-invariant full-coset Phi-descent with tight existence thresholds, 3-way shielding, fast 3+1 collapse, and quotient-collapse ladder for m <= 4."""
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

    def emit_step(u: int, v: int, W: int, cur_stage: int, reps: list[int], canon: dict) -> None:
        for s in reps:
            if _popcount(s & W) & 1:
                _apply_uv_mat(C[s], u, v)
                an[s] = _analyze_sym_matrix(C[s], M_ext)
        if len(reps) < N_S - 1:
            for s in range(1, N_S):
                cs = canon[s]
                if cs != 0 and cs != s:
                    an[s] = an[cs]
                    C[s] = C[cs]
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
        locked_now = mode in ("strict_lock", "protected_lock")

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
                emit_step(mat[p], mat[q], W0, cur_stage, reps, canon)
                continue

            if collapse_target is not None and collapse_target not in reps:
                collapse_target = None
                stagnation = 0
                min_phi_ever = cur_phi

            must_rep = (
                rep_st
                if (target_bit is not None and (locked_now or side_steps >= 4))
                else collapse_target
            )

            # Exact optimal 2-matrix solver when m_eff == 2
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
                    emit_step(chosen[0], chosen[1], chosen[2], cur_stage, reps, canon)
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
                emit_step(uv[0], uv[1], W_fb, cur_stage, reps, canon)
                continue

            # m_eff == 3 or 4
            W_star = None
            H_prot = None
            full_h_drop = -(1 << (m - 1))
            if must_rep is not None:
                W_must = [W for W in allowed_W if must_rep in HW_reps[W]]
                W_star = min(W_must, key=lambda W: sum(an[s][0] for s in reps if s not in HW_reps[W]))
                H_prot = {s for s in reps if s not in HW_reps[W_star]}

            best_cand = None
            full_drop = -(1 << m)

            def consider(u: int, v: int, W_hint: int, bonus_level: int) -> bool:
                nonlocal best_cand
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
                    lvl = bonus_level if W2 == W_hint else 0
                    if must_rep is not None:
                        dphi_h = sum(deltas[s] for s in hw2 if s in H_prot) * mult
                        key = (dphi_h, dphi - 2 * lvl, -lvl)
                    elif mode == "ladder_first":
                        key = (dphi - 4 * lvl, dphi, -lvl)
                    elif mode == "anchor_phi":
                        min_r_hit = min((an[s][0] for s in hw2 if deltas[s] == -2), default=M_ext)
                        key = (dphi - 2 * lvl, min_r_hit, -lvl)
                    elif mode == "balanced_phi":
                        max_r_hit = max((an[s][0] for s in hw2 if deltas[s] == -2), default=0)
                        key = (dphi - lvl, -max_r_hit, -lvl)
                    else:
                        key = (dphi - 2 * lvl, -lvl, dphi)
                    if rep_st is not None and must_rep is None and rep_st in hw2 and deltas[rep_st] == -2:
                        key = (key[0] - 2, key[1], key[2])
                    if best_cand is None or key < best_cand[0]:
                        best_cand = (key, dphi, u, v, W2)
                return best_cand is not None and best_cand[1] == full_drop and bonus_level >= 3

            # LEVEL TOP (k = m_eff - 1): Full Quotient Collapse
            top_hit = False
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
                    K_unch = _intersect_subspaces(K_01, an[t2][1], M_ext) if len(K_01) >= 2 else []
                if len(K_unch) < 2:
                    continue
                s0 = HW_reps[W][0]
                V, X = _image_basis_with_preimages(C[s0], K_unch, M_ext, forbidden_ker)
                if len(V) < 2:
                    continue
                F0 = _build_preimage_form(V, X)
                uv = _find_uv_from_forms(V, [F0], rng)
                if uv is not None:
                    if consider(uv[0], uv[1], W, 3):
                        top_hit = True
                        break
            if top_hit:
                emit_step(best_cand[2], best_cand[3], best_cand[4], cur_stage, reps, canon)
                if rep_st is not None and (rep_st not in HW_reps[best_cand[4]]):
                    side_steps += 1
                else:
                    side_steps = 0
                continue

            # LEVEL MID & LEVEL 1
            if m_eff == 4:
                subs_2d = []
                seen_2d = set()
                for ia in range(len(reps)):
                    t1 = reps[ia]
                    if len(an[t1][1]) < 2:
                        continue
                    for ib in range(ia + 1, len(reps)):
                        t2 = reps[ib]
                        if len(an[t2][1]) < 2:
                            continue
                        t3 = t1 ^ t2
                        key2d = tuple(sorted((t1, t2, t3)))
                        if key2d in seen_2d:
                            continue
                        seen_2d.add(key2d)
                        K_U = _intersect_subspaces(an[t1][1], an[t2][1], M_ext)
                        if len(K_U) >= 2:
                            subs_2d.append((len(K_U), t1, t2, t3, K_U))
                subs_2d.sort(key=lambda item: -item[0])

                for _, t1, t2, t3, K_U in subs_2d[:5]:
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
                            V, X = _image_basis_with_preimages(C[rep_a], K_U, M_ext, forbidden_ker)
                            if len(V) < 2:
                                continue
                            other_sorted = sorted(other_list, key=lambda s: -an[s][0])
                            V_cur, X_cur = V, X
                            extra_s = []
                            for os in other_sorted:
                                Vn, Xn = _restrict_with_preimages(V_cur, X_cur, an[os][1])
                                if len(Vn) >= max(2, (len(extra_s) + 4) // 2):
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
                                consider(uv[0], uv[1], W, 2)

                top_anchors = sorted(
                    [s for s in reps if len(an[s][1]) >= 6 and an[s][0] >= 2],
                    key=lambda s: -len(an[s][1]),
                )[:2]
                for t in top_anchors:
                    K_t = an[t][1]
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
                        if 2 * len(K_t) >= M_ext + 2:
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
                                            consider(uv[0], uv[1], W, 2)
                        s0 = pairs[0][0]
                        if must_rep is not None:
                            for pa, pb in pairs:
                                if must_rep == pa or must_rep == pb:
                                    s0 = pa
                                    break
                        V, X = _image_basis_with_preimages(C[s0], K_t, M_ext, forbidden_ker)
                        if len(V) >= 2:
                            others = sorted(
                                [s for s in hw if s != s0 and s != (s0 ^ t)],
                                key=lambda s: -an[s][0],
                            )
                            V_cur, X_cur = V, X
                            extra_s = []
                            for os in others:
                                Vn, Xn = _restrict_with_preimages(V_cur, X_cur, an[os][1])
                                if len(Vn) >= max(2, (len(extra_s) + 4) // 2):
                                    V_cur, X_cur = Vn, Xn
                                    extra_s.append(os)
                            F0 = _build_preimage_form(V_cur, X_cur)
                            ef = _build_proj_forms_ans(V_cur, [an[os] for os in extra_s])
                            uv = _find_uv_from_forms(V_cur, [F0] + ef, rng)
                            if uv is None and extra_s:
                                uv = _find_uv_from_forms(V, [_build_preimage_form(V, X)], rng)
                            if uv is not None:
                                consider(uv[0], uv[1], W, 1)

            else:
                # m_eff == 3: LEVEL 1 using single unchanged matrix t in U_W
                for W in allowed_W:
                    if must_rep is not None and must_rep not in HW_reps[W]:
                        continue
                    hw = HW_reps[W]
                    U_W = [s for s in reps if (_popcount(s & W) & 1) == 0]
                    U_W.sort(key=lambda s: -len(an[s][1]))
                    for t in U_W:
                        K_t = an[t][1]
                        if len(K_t) < 2:
                            continue
                        s0 = hw[0]
                        s0_p = canon[s0 ^ t]
                        s1 = next(s for s in hw if s != s0 and s != s0_p)
                        s1_p = canon[s1 ^ t]
                        for ra, rb, rbp in ((s0, s1, s1_p), (s1, s0, s0_p)):
                            V, X = _image_basis_with_preimages(C[ra], K_t, M_ext, forbidden_ker)
                            if len(V) < 2:
                                continue
                            V2, X2 = _restrict_with_preimages(V, X, an[rb][1] + an[rbp][1])
                            uv = None
                            if len(V2) >= 3:
                                F_a = _build_preimage_form(V2, X2)
                                F_b, F_bp = _build_proj_forms_ans(V2, [an[rb], an[rbp]])
                                if len(V2) >= 5:
                                    F_look = _build_preimage_lookahead(X2, C[rb])
                                    uv = _find_uv_from_forms(V2, [F_a, F_b, F_bp, F_look], rng)
                                if uv is None:
                                    uv = _find_uv_from_forms(V2, [F_a, F_b, F_bp], rng)
                            if uv is not None:
                                consider(uv[0], uv[1], W, 2)
                                continue
                            for r_inc, r_sh in ((rb, rbp), (rbp, rb)):
                                V1, X1 = _restrict_with_preimages(V, X, an[r_inc][1])
                                if len(V1) >= 2:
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
                                        consider(uv[0], uv[1], W, 2)
                                        break
                            if uv is None:
                                F_a = _build_preimage_form(V, X)
                                F_look = _build_preimage_lookahead(X, C[rb])
                                uv = _find_uv_from_forms(V, [F_a, F_look], rng)
                                if uv is None:
                                    uv = _find_uv_from_forms(V, [F_a], rng)
                                if uv is not None:
                                    consider(uv[0], uv[1], W, 2)

            # LEVEL 0: 3-Way Shielded Hyperplane Descent with tight existence thresholds
            need_l0 = (
                best_cand is None
                or (must_rep is None and best_cand[1] > full_drop)
                or (must_rep is not None and best_cand[0][0] > full_h_drop)
            )
            if need_l0:
                if must_rep is not None:
                    B_st = _nullspace_basis(an[must_rep][1] + forbidden_ker, M_ext)
                    if len(B_st) >= 2:
                        uv_st = _find_uv_from_forms(B_st, _build_proj_forms_ans(B_st, [an[must_rep]]), rng)
                        if uv_st is not None:
                            consider(uv_st[0], uv_st[1], W_star, 0)

                cand_Ws = [W for W in allowed_W if must_rep is None or (must_rep in HW_reps[W] and W != W_star)]
                if must_rep is not None:
                    cand_Ws.sort(key=lambda W: -sum(an[s][0] for s in HW_reps[W] if s in H_prot))
                elif mode == "anchor_phi":
                    cand_Ws.sort(key=lambda W: min(an[s][0] for s in HW_reps[W]))
                else:
                    cand_Ws.sort(key=lambda W: -sum(an[s][0] for s in HW_reps[W]))

                w_limit = 9 if m_eff == 4 else 7
                for W in cand_Ws[:w_limit]:
                    hw = HW_reps[W]
                    if must_rep is not None:
                        ordered = [must_rep] + sorted(
                            [s for s in hw if s in H_prot],
                            key=lambda s: (-an[s][0], s),
                        )
                    else:
                        if mode == "anchor_phi":
                            ordered = sorted(hw, key=lambda s: (an[s][0], s))
                        else:
                            ordered = sorted(hw, key=lambda s: (-an[s][0], s))
                        if rep_st is not None and rep_st in ordered:
                            ordered.remove(rep_st)
                            ordered.insert(0, rep_st)

                    B_cur = None
                    F_sel = []
                    rem = []
                    chain = []
                    for s in ordered:
                        if B_cur is None:
                            B_next = _nullspace_basis(an[s][1] + forbidden_ker, M_ext)
                        else:
                            B_next = _restrict_basis_orth(B_cur, an[s][1])
                        k_new = len(F_sel) + 1
                        need = max(2, (k_new + 2) // 2)
                        if len(B_next) >= need:
                            B_cur = B_next
                            F_sel.append(s)
                            chain.append((B_cur, list(F_sel)))
                        else:
                            rem.append(s)
                    if not chain:
                        continue

                    tried_ok = 0
                    for idx_c in range(len(chain) - 1, max(-1, len(chain) - 4), -1):
                        Bc, Fc = chain[idx_c]
                        fc_set = set(Fc)
                        rem_c = sorted([s for s in ordered if s not in fc_set], key=lambda s: -an[s][0])
                        uv = _level0_find_uv(Bc, [an[s] for s in Fc], [an[s][1] for s in rem_c], rng)
                        if uv is not None:
                            consider(uv[0], uv[1], W, 0)
                            tried_ok += 1
                            if tried_ok >= 2 or not rem_c:
                                break

                    if must_rep is None and best_cand is not None and best_cand[1] == full_drop:
                        break
                    if must_rep is not None and best_cand is not None and best_cand[0][0] == full_h_drop:
                        break

            # Accept best candidate or trigger guaranteed-termination protected collapse
            if best_cand is not None:
                _, dphi, u, v, W_best = best_cand
                if target_bit is not None:
                    if mode == "fast_collapse" and not locked_now:
                        thresh = -10 if m_eff == 4 else -6
                        if dphi > thresh:
                            locked_now = True
                            continue
                    emit_step(u, v, W_best, cur_stage, reps, canon)
                    if rep_st not in HW_reps[W_best] or _delta_rank_one(an[rep_st], u, v) == 0:
                        side_steps += 1
                    else:
                        side_steps = 0
                    continue
                if collapse_target is not None:
                    emit_step(u, v, W_best, cur_stage, reps, canon)
                    continue
                if mode == "fast_collapse" and m_eff == 4 and dphi > -10:
                    collapse_target = min(reps, key=lambda s: (an[s][0], s))
                    continue
                if dphi < 0 and (cur_phi + dphi < min_phi_ever or stagnation < 5):
                    emit_step(u, v, W_best, cur_stage, reps, canon)
                    if cur_phi + dphi >= min_phi_ever:
                        stagnation += 1
                    continue
                collapse_target = min(reps, key=lambda s: (an[s][0], s))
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
            W_best = min(W_cands, key=lambda W: sum(an[s][0] for s in reps if s not in HW_reps[W]))
            emit_step(uv[0], uv[1], W_best, cur_stage, reps, canon)
            side_steps = 0

    for st in range(locked_k):
        forb_st = [1 << (M_base + r) for r in range(st, locked_k)]
        solve_stage(st, forb_st, st)

    solve_stage(locked_k, [], None)
    return stage_ops, lin_orig


def _pair_split_phase_a_step(G1, an1, G2, an2, M_ext: int, forb_ker: list[int], rng: random.Random):
    """Find best joint -8 or -6 step across G1 and G2 respecting forb_ker."""
    w_hits = {1: (0, 2), 2: (1, 2), 3: (0, 1)}
    combos9 = []
    for W1, (i0, i1) in w_hits.items():
        if an1[i0][0] == 0 or an1[i1][0] == 0:
            continue
        r1 = an1[i0][0] + an1[i1][0]
        for W2, (j0, j1) in w_hits.items():
            if an2[j0][0] == 0 or an2[j1][0] == 0:
                continue
            combos9.append((-(r1 + an2[j0][0] + an2[j1][0]), W1, i0, i1, W2, j0, j1))
    if not combos9:
        return None
    combos9.sort()

    # First try all-4 drop (-8 on Psi), with tight threshold d >= 2 and common-kernel preference
    for _, W1, i0, i1, W2, j0, j1 in combos9:
        B4 = _nullspace_basis(an1[i0][1] + an1[i1][1] + an2[j0][1] + an2[j1][1] + forb_ker, M_ext)
        if len(B4) >= 2:
            uv = None
            if len(B4) >= 5:
                unch1 = 3 - i0 - i1
                V1 = _image_basis(G1[i0], an1[unch1][1], M_ext, an2[j0][1] + an2[j1][1] + forb_ker)
                if V1:
                    cand = _find_uv_shielded(B4, V1, [an1[i0], an2[j0], an2[j1]], rng)
                    if cand is not None:
                        u0, v0 = cand
                        if (
                            _delta_rank_one(an1[i0], u0, v0)
                            + _delta_rank_one(an1[i1], u0, v0)
                            + _delta_rank_one(an2[j0], u0, v0)
                            + _delta_rank_one(an2[j1], u0, v0)
                        ) == -8:
                            uv = cand
            if uv is None:
                ans4 = [an1[i0], an1[i1], an2[j0], an2[j1]]
                uv = _find_uv_from_forms(B4, _build_proj_forms_ans(B4, ans4), rng)
            if uv is not None:
                return uv[0], uv[1], W1, i0, i1, W2, j0, j1

    # Next try 3-drop + 1-shield (-6 on Psi) across all 9 pairs
    for _, W1, i0, i1, W2, j0, j1 in combos9:
        four = [(an1[i0][0], an1[i0]), (an1[i1][0], an1[i1]), (an2[j0][0], an2[j0]), (an2[j1][0], an2[j1])]
        four.sort(key=lambda item: -item[0])
        for sh_idx in (3, 2):
            t_ans = [four[k][1] for k in range(4) if k != sh_idx]
            sh_ker = four[sh_idx][1][1]
            B3 = _nullspace_basis(t_ans[0][1] + t_ans[1][1] + t_ans[2][1] + forb_ker, M_ext)
            if len(B3) >= 2:
                uv = _level0_find_uv(B3, t_ans, [sh_ker], rng)
                if uv is not None:
                    u, v = uv
                    d_psi = (
                        _delta_rank_one(an1[i0], u, v)
                        + _delta_rank_one(an1[i1], u, v)
                        + _delta_rank_one(an2[j0], u, v)
                        + _delta_rank_one(an2[j1], u, v)
                    )
                    if d_psi <= -6:
                        return u, v, W1, i0, i1, W2, j0, j1
    return None


def _decompose_pair_split(
    A_init: list[list[int]],
    M_ext: int,
    init_phi_steps: int,
    rng: random.Random,
):
    """For m = 4, k = 0: optional Phi_4 warmup, then optimal 2+2 complementary subspace split with tight-threshold joint -8/-6 Psi steps followed by exact m = 2 solves."""
    N_S = 16
    C = [None] * N_S
    C[0] = [0] * M_ext
    for s in range(1, N_S):
        lsb = s & -s
        idx = lsb.bit_length() - 1
        prev = C[s ^ lsb]
        Aj = A_init[idx]
        C[s] = [prev[r] ^ Aj[r] for r in range(M_ext)]
    an = [None] + [_analyze_sym_matrix(C[s], M_ext) for s in range(1, N_S)]

    ops = []
    lin_orig = [0, 0, 0, 0]

    hw_map = {W: [s for s in range(1, N_S) if _popcount(s & W) & 1] for W in range(1, N_S)}
    for _ in range(init_phi_steps):
        best = None
        Ws = sorted(range(1, N_S), key=lambda W: -sum(an[s][0] for s in hw_map[W]))
        for W in Ws[:8]:
            ordered = sorted(hw_map[W], key=lambda s: (-an[s][0], s))
            B_cur = None
            F_sel = []
            chain = []
            for s in ordered:
                B_next = _nullspace_basis(an[s][1], M_ext) if B_cur is None else _restrict_basis_orth(B_cur, an[s][1])
                k_new = len(F_sel) + 1
                if len(B_next) >= max(2, (k_new + 2) // 2):
                    B_cur = B_next
                    F_sel.append(s)
                    chain.append((B_cur, list(F_sel)))
            if not chain:
                continue
            for idx_c in range(len(chain) - 1, max(-1, len(chain) - 3), -1):
                Bc, Fc = chain[idx_c]
                fc_set = set(Fc)
                rem_s = sorted([s for s in ordered if s not in fc_set], key=lambda s: -an[s][0])
                uv = _level0_find_uv(Bc, [an[s] for s in Fc], [an[s][1] for s in rem_s], rng)
                if uv is None:
                    continue
                u, v = uv
                deltas = {s: _delta_rank_one(an[s], u, v) for s in range(1, N_S)}
                for W2 in range(1, N_S):
                    dphi = sum(deltas[s] for s in hw_map[W2])
                    if best is None or dphi < best[0]:
                        best = (dphi, u, v, W2)
                break
            if best is not None and best[0] == -16:
                break
        if best is None or best[0] > -10:
            break
        _, u, v, W_best = best
        for s in range(1, N_S):
            if _popcount(s & W_best) & 1:
                _apply_uv_mat(C[s], u, v)
                an[s] = _analyze_sym_matrix(C[s], M_ext)
        W_list = [j for j in range(4) if (W_best >> j) & 1]
        uv_d = u & v
        for j in W_list:
            lin_orig[j] ^= uv_d
        ops.append((u, v, W_list))

    subs_2d = []
    seen = set()
    for a in range(1, 16):
        for b in range(a + 1, 16):
            c = a ^ b
            if c > b:
                key = (a, b, c)
                if key not in seen:
                    seen.add(key)
                    subs_2d.append((an[a][0] + an[b][0] + an[c][0], a, b, c))
    subs_2d.sort()

    best_pair = None
    best_psi = 10**9
    for i in range(len(subs_2d)):
        p1, a1, b1, c1 = subs_2d[i]
        if p1 * 2 >= best_psi:
            break
        s1 = {a1, b1, c1}
        for j in range(i + 1, len(subs_2d)):
            p2, a2, b2, c2 = subs_2d[j]
            if p1 + p2 >= best_psi:
                break
            if a2 not in s1 and b2 not in s1 and c2 not in s1:
                best_psi = p1 + p2
                best_pair = (a1, b1, c1, a2, b2, c2)
                break

    a1, b1, c1, a2, b2, c2 = best_pair
    T_inv = _invert_nxn([a1, b1, a2, b2], 4)

    G1 = [list(C[a1]), list(C[b1]), list(C[c1])]
    an1 = [an[a1], an[b1], an[c1]]
    G2 = [list(C[a2]), list(C[b2]), list(C[c2])]
    an2 = [an[a2], an[b2], an[c2]]

    while True:
        chosen = _pair_split_phase_a_step(G1, an1, G2, an2, M_ext, [], rng)
        if chosen is None:
            break
        u, v, W1, i0, i1, W2, j0, j1 = chosen
        _apply_uv_mat(G1[i0], u, v)
        _apply_uv_mat(G1[i1], u, v)
        an1[i0] = _analyze_sym_matrix(G1[i0], M_ext)
        an1[i1] = _analyze_sym_matrix(G1[i1], M_ext)
        _apply_uv_mat(G2[j0], u, v)
        _apply_uv_mat(G2[j1], u, v)
        an2[j0] = _analyze_sym_matrix(G2[j0], M_ext)
        an2[j1] = _analyze_sym_matrix(G2[j1], M_ext)

        w_cur = W1 | (W2 << 2)
        W_orig = [j for j in range(4) if _popcount(T_inv[j] & w_cur) & 1]
        uv_d = u & v
        for j in W_orig:
            lin_orig[j] ^= uv_d
        ops.append((u, v, W_orig))

    s_ops1, _ = _decompose_full_coset([G1[0], G1[1]], M_ext, 0, M_ext, "phi_ladder", rng)
    for u, v, wl in s_ops1[0]:
        w_cur = 0
        for idx in wl:
            w_cur |= 1 << idx
        W_orig = [j for j in range(4) if _popcount(T_inv[j] & w_cur) & 1]
        uv_d = u & v
        for j in W_orig:
            lin_orig[j] ^= uv_d
        ops.append((u, v, W_orig))

    s_ops2, _ = _decompose_full_coset([G2[0], G2[1]], M_ext, 0, M_ext, "phi_ladder", rng)
    for u, v, wl in s_ops2[0]:
        w_cur = 0
        for idx in wl:
            w_cur |= 1 << (2 + idx)
        W_orig = [j for j in range(4) if _popcount(T_inv[j] & w_cur) & 1]
        uv_d = u & v
        for j in W_orig:
            lin_orig[j] ^= uv_d
        ops.append((u, v, W_orig))

    return [ops], lin_orig


def _decompose_pair_split_locked(
    A_init: list[list[int]],
    M_ext: int,
    M_base: int,
    partner_p: int,
    rng: random.Random,
):
    """For m = 4, locked_k = 1: joint Phase A in Stage 0 (respecting forb_ker), exact m=2 finish of A0, then optimal m=3 or 1+2 Stage 1."""
    p = partner_p
    others = [j for j in (1, 2, 3) if j != p]
    q, r = others[0], others[1]

    G1 = [list(A_init[0]), list(A_init[p]), [A_init[0][k] ^ A_init[p][k] for k in range(M_ext)]]
    an1 = [_analyze_sym_matrix(G1[k], M_ext) for k in range(3)]
    G2 = [list(A_init[q]), list(A_init[r]), [A_init[q][k] ^ A_init[r][k] for k in range(M_ext)]]
    an2 = [_analyze_sym_matrix(G2[k], M_ext) for k in range(3)]

    forb_ker = [1 << M_base]
    ops0 = []
    ops1 = []
    lin_orig = [0, 0, 0, 0]

    def map_w(W1: int, W2: int) -> list[int]:
        res = []
        if W1 & 1:
            res.append(0)
        if W1 & 2:
            res.append(p)
        if W2 & 1:
            res.append(q)
        if W2 & 2:
            res.append(r)
        return res

    # Stage 0 Phase A: joint -8 and -6 steps respecting forb_ker
    while an1[0][0] > 0:
        chosen = _pair_split_phase_a_step(G1, an1, G2, an2, M_ext, forb_ker, rng)
        if chosen is None:
            break
        u, v, W1, i0, i1, W2, j0, j1 = chosen
        _apply_uv_mat(G1[i0], u, v)
        _apply_uv_mat(G1[i1], u, v)
        an1[i0] = _analyze_sym_matrix(G1[i0], M_ext)
        an1[i1] = _analyze_sym_matrix(G1[i1], M_ext)
        _apply_uv_mat(G2[j0], u, v)
        _apply_uv_mat(G2[j1], u, v)
        an2[j0] = _analyze_sym_matrix(G2[j0], M_ext)
        an2[j1] = _analyze_sym_matrix(G2[j1], M_ext)
        W_orig = map_w(W1, W2)
        uv_d = u & v
        for j in W_orig:
            lin_orig[j] ^= uv_d
        ops0.append((u, v, W_orig))

    # Stage 0 Phase B: finish G1[0] (A0) to 0 using exact m=2 steps on G1 with W1 in (1, 3)
    while an1[0][0] > 0:
        w_cands = [(1, 0, 2, 1), (3, 0, 1, 2)]
        w_cands.sort(key=lambda item: -an1[item[2]][0])
        step_uv = None
        step_item = None

        for item in w_cands:
            W1, a, b, c_idx = item
            if an1[b][0] == 0:
                continue
            V, X = _image_basis_with_preimages(G1[a], an1[c_idx][1], M_ext, forb_ker)
            if len(V) >= 2:
                uv = _find_uv_from_forms(V, [_build_preimage_form(V, X)], rng)
                if uv is not None:
                    step_uv, step_item = uv, item
                    break

        if step_uv is None:
            for item in w_cands:
                W1, a, b, c_idx = item
                if an1[b][0] == 0:
                    continue
                B_ab = _nullspace_basis(an1[a][1] + an1[b][1] + forb_ker, M_ext)
                if len(B_ab) < 2:
                    continue
                for x in an1[c_idx][1]:
                    u = _mat_vec(G1[a], x)
                    if not u or (u & (1 << M_base)):
                        continue
                    for v in B_ab:
                        if (_popcount(x & v) & 1) and u != v:
                            step_uv, step_item = (u, v), item
                            break
                    if step_uv is not None:
                        break
                if step_uv is not None:
                    break

        if step_uv is None:
            for item in w_cands:
                W1, a, b, _ = item
                if an1[b][0] == 0:
                    continue
                B_ab = _nullspace_basis(an1[a][1] + an1[b][1] + forb_ker, M_ext)
                if len(B_ab) < 2:
                    continue
                Fa, Fb = _build_proj_forms_ans(B_ab, [an1[a], an1[b]])
                uv = None
                if len(B_ab) >= 5:
                    Fla = _build_lookahead_form(B_ab, an1[a], G1[b])
                    Flb = _build_lookahead_form(B_ab, an1[b], G1[a])
                    uv = _find_uv_from_forms(B_ab, [Fa, Fb, Fla, Flb], rng)
                if uv is None and len(B_ab) >= 4:
                    Flb = _build_lookahead_form(B_ab, an1[b], G1[a])
                    uv = _find_uv_from_forms(B_ab, [Fa, Fb, Flb], rng)
                if uv is None:
                    uv = _find_uv_from_forms(B_ab, [Fa, Fb], rng)
                if uv is not None:
                    step_uv, step_item = uv, item
                    break

        if step_uv is None:
            item = w_cands[0]
            mat0 = G1[0]
            pi = -1
            for i in range(M_ext):
                if mat0[i]:
                    pi = i
                    break
            qi = (mat0[pi] & -mat0[pi]).bit_length() - 1
            step_uv = (mat0[pi], mat0[qi])
            step_item = item

        W1, a, b, _ = step_item
        u, v = step_uv
        _apply_uv_mat(G1[a], u, v)
        _apply_uv_mat(G1[b], u, v)
        an1[a] = _analyze_sym_matrix(G1[a], M_ext)
        an1[b] = _analyze_sym_matrix(G1[b], M_ext)
        W_orig = map_w(W1, 0)
        uv_d = u & v
        for j in W_orig:
            lin_orig[j] ^= uv_d
        ops0.append((u, v, W_orig))

    # Stage 1: A0 == 0, coordinate M_base unlocked! Solve residual (Ap, Aq, Ar).
    idx3 = [p, q, r]
    # Option 1: separate Dickson on Ap + exact m=2 on G2
    opt1_ops = []
    mat_p = list(G1[1])
    while True:
        pi = -1
        for i in range(M_ext):
            if mat_p[i]:
                pi = i
                break
        if pi == -1:
            break
        qi = (mat_p[pi] & -mat_p[pi]).bit_length() - 1
        u, v = mat_p[pi], mat_p[qi]
        _apply_uv_mat(mat_p, u, v)
        opt1_ops.append((u, v, [p]))
    s2_ops, _ = _decompose_full_coset([G2[0], G2[1]], M_ext, 0, M_ext, "phi_ladder", rng)
    for u, v, wl in s2_ops[0]:
        opt1_ops.append((u, v, [q if idx == 0 else r for idx in wl]))

    best_s1_ops = opt1_ops
    # Option 2: full-coset m=3 on (Ap, Aq, Ar)
    for mode_s1 in ("phi_ladder", "anchor_phi"):
        s3_ops, _ = _decompose_full_coset([G1[1], G2[0], G2[1]], M_ext, 0, M_ext, mode_s1, rng)
        if len(s3_ops[0]) < len(best_s1_ops):
            best_s1_ops = [(u, v, [idx3[idx] for idx in wl]) for u, v, wl in s3_ops[0]]

    for u, v, W_orig in best_s1_ops:
        uv_d = u & v
        for j in W_orig:
            lin_orig[j] ^= uv_d
        ops1.append((u, v, W_orig))

    return [ops0, ops1], lin_orig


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


def _apply_null_mask(
    A: list[list[int]],
    lin_S: list[int],
    const: list[int],
    null_rels: list[tuple[list[int], int, int]],
    j: int,
    mask: int,
    idx_map: list[int] | None,
    M: int,
) -> None:
    t = mask
    while t:
        lsb = t & -t
        bit = lsb.bit_length() - 1
        t ^= lsb
        idx = bit if idx_map is None else idx_map[bit]
        zm, zl, zc = null_rels[idx]
        Aj = A[j]
        for r in range(M):
            Aj[r] ^= zm[r]
        lin_S[j] ^= zl
        const[j] ^= zc


def _scan_low_rank_shifts(
    mat: list[int],
    z_mats: list[list[int]],
    M: int,
    max_bits: int,
    keep_best: int = 32,
):
    b = min(len(z_mats), max_bits)
    if b == 0:
        return [(_gf2_rank(mat, M), 0, list(mat))]
    limit = 1 << b
    cur = list(mat)
    min_rk = _gf2_rank(cur, M)
    best_cs = [0]
    near_cs = []
    c = 0
    for step in range(1, limit):
        bit = (step & -step).bit_length() - 1
        c ^= 1 << bit
        zm = z_mats[bit]
        for r in range(M):
            cur[r] ^= zm[r]
        lim = min_rk if len(best_cs) >= keep_best else (min_rk + 2)
        rk = _gf2_rank_le(cur, M, lim)
        if rk < min_rk:
            near_cs = best_cs[:20] if rk == min_rk - 2 else []
            min_rk = rk
            best_cs = [c]
        elif rk == min_rk:
            if len(best_cs) < keep_best:
                best_cs.append(c)
        elif rk == min_rk + 2:
            if len(near_cs) < 20:
                near_cs.append(c)

    cs = [(min_rk, mask) for mask in best_cs[:keep_best]]
    if len(cs) < 12:
        cs.extend((min_rk + 2, mask) for mask in near_cs[: 16 - len(cs)])
    mats = []
    for rk_c, mask in cs:
        m_mat = list(mat)
        t = mask
        while t:
            lsb = t & -t
            zm = z_mats[lsb.bit_length() - 1]
            for r in range(M):
                m_mat[r] ^= zm[r]
            t ^= lsb
        mats.append((rk_c, mask, m_mat))
    return mats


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
            _apply_null_mask(A, lin_S, const, null_rels, j, best_c, None, M)


def _optimize_null_shifts_m2(
    A: list[list[int]],
    lin_S: list[int],
    const: list[int],
    null_rels: list[tuple[list[int], int, int]],
    M: int,
    max_bits: int = 13,
) -> None:
    """Exact pair-table null-shift search for m = 2 minimizing rank(A0) + rank(A1) + rank(A0+A1)."""
    d = len(null_rels)
    if d == 0 or len(A) != 2:
        return
    b = min(d, max_bits)
    z_mats = [nr[0] for nr in null_rels[:b]]
    list0 = _scan_low_rank_shifts(A[0], z_mats, M, b, keep_best=36)
    list1 = _scan_low_rank_shifts(A[1], z_mats, M, b, keep_best=36)

    best_sum = 10**9
    best_c0 = 0
    best_c1 = 0
    for r0, c0, m0 in list0:
        for r1, c1, m1 in list1:
            lim_rk = best_sum - r0 - r1 - 2
            if lim_rk < 0:
                continue
            m01 = [m0[r] ^ m1[r] for r in range(M)]
            rk01 = _gf2_rank_le(m01, M, lim_rk)
            if rk01 <= lim_rk:
                best_sum = r0 + r1 + rk01
                best_c0 = c0
                best_c1 = c1

    if best_c0:
        _apply_null_mask(A, lin_S, const, null_rels, 0, best_c0, None, M)
    if best_c1:
        _apply_null_mask(A, lin_S, const, null_rels, 1, best_c1, None, M)

    if d > b:
        hi_idx = list(range(b, min(d, b + 8)))
        bh = len(hi_idx)
        lim_h = 1 << bh
        zh_mats = [null_rels[i][0] for i in hi_idx]
        A01 = [A[0][r] ^ A[1][r] for r in range(M)]
        rks = [_gf2_rank(A[0], M), _gf2_rank(A[1], M), _gf2_rank(A01, M)]
        for j in range(2):
            cur_j = list(A[j])
            cur_01 = list(A01)
            best_sub = rks[j] + rks[2]
            best_c = 0
            c = 0
            for step in range(1, lim_h):
                bit = (step & -step).bit_length() - 1
                c ^= 1 << bit
                zm = zh_mats[bit]
                for r in range(M):
                    cur_j[r] ^= zm[r]
                    cur_01[r] ^= zm[r]
                tot = _gf2_rank(cur_j, M) + _gf2_rank(cur_01, M)
                if tot < best_sub:
                    best_sub = tot
                    best_c = c
            if best_c:
                _apply_null_mask(A, lin_S, const, null_rels, j, best_c, hi_idx, M)
                A01 = [A[0][r] ^ A[1][r] for r in range(M)]
                rks[j] = _gf2_rank(A[j], M)
                rks[2] = _gf2_rank(A01, M)


def _optimize_null_shifts_m3(
    A: list[list[int]],
    lin_S: list[int],
    const: list[int],
    null_rels: list[tuple[list[int], int, int]],
    M: int,
    max_bits: int = 12,
) -> None:
    """Exact triple-table null-shift search for m = 3 minimizing Phi_3."""
    d = len(null_rels)
    if d == 0 or len(A) != 3:
        return
    b = min(d, max_bits)
    z_mats = [nr[0] for nr in null_rels[:b]]
    cands = [_scan_low_rank_shifts(A[j], z_mats, M, b, keep_best=28) for j in range(3)]

    top_pairs = []
    worst_p = 10**9
    for r0, c0, m0 in cands[0]:
        for r1, c1, m1 in cands[1]:
            lim_rk = worst_p - r0 - r1
            if lim_rk < 0:
                continue
            m01 = [m0[r] ^ m1[r] for r in range(M)]
            rk01 = _gf2_rank_le(m01, M, lim_rk)
            s01 = r0 + r1 + rk01
            if len(top_pairs) < 12 or s01 < worst_p:
                top_pairs.append((s01, c0, m0, c1, m1, m01))
                top_pairs.sort(key=lambda item: item[0])
                if len(top_pairs) > 12:
                    top_pairs.pop()
                if len(top_pairs) == 12:
                    worst_p = top_pairs[-1][0]

    best_phi = 10**9
    best_cs = (0, 0, 0)
    for s01, c0, m0, c1, m1, m01 in top_pairs[:10]:
        for r2, c2, m2 in cands[2]:
            if s01 + r2 >= best_phi:
                continue
            rk02 = _gf2_rank([m0[r] ^ m2[r] for r in range(M)], M)
            rk12 = _gf2_rank([m1[r] ^ m2[r] for r in range(M)], M)
            rk012 = _gf2_rank([m01[r] ^ m2[r] for r in range(M)], M)
            phi = s01 + r2 + rk02 + rk12 + rk012
            if phi < best_phi:
                best_phi = phi
                best_cs = (c0, c1, c2)

    for j in range(3):
        if best_cs[j]:
            _apply_null_mask(A, lin_S, const, null_rels, j, best_cs[j], None, M)

    if d > b:
        hi_idx = list(range(b, min(d, b + 8)))
        bh = len(hi_idx)
        lim_h = 1 << bh
        zh_mats = [null_rels[i][0] for i in hi_idx]
        C = [None] * 8
        C[0] = [0] * M
        rks = [0] * 8
        for s in range(1, 8):
            lsb = s & -s
            idx = lsb.bit_length() - 1
            prev = C[s ^ lsb]
            Aj = A[idx]
            mat = [prev[r] ^ Aj[r] for r in range(M)]
            C[s] = mat
            rks[s] = _gf2_rank(mat, M)
        for j in range(3):
            aff = [s for s in range(1, 8) if (s >> j) & 1]
            cur_mats = [list(C[s]) for s in aff]
            best_sum = sum(rks[s] for s in aff)
            best_c = 0
            c = 0
            for step in range(1, lim_h):
                bit = (step & -step).bit_length() - 1
                c ^= 1 << bit
                zm = zh_mats[bit]
                tot = 0
                for mat in cur_mats:
                    for r in range(M):
                        mat[r] ^= zm[r]
                    tot += _gf2_rank(mat, M)
                if tot < best_sum:
                    best_sum = tot
                    best_c = c
            if best_c:
                _apply_null_mask(A, lin_S, const, null_rels, j, best_c, hi_idx, M)
                for s in range(1, 8):
                    if (s >> j) & 1:
                        lsb = s & -s
                        # Recompute affected combo
                        mat = [0] * M
                        for k in range(3):
                            if (s >> k) & 1:
                                Ak = A[k]
                                for r in range(M):
                                    mat[r] ^= Ak[r]
                        C[s] = mat
                        rks[s] = _gf2_rank(mat, M)


def _optimize_null_shifts_m4_paired(
    A: list[list[int]],
    lin_S: list[int],
    const: list[int],
    null_rels: list[tuple[list[int], int, int]],
    M: int,
    max_bits: int = 13,
) -> None:
    """Exact pair-aligned null-shift search for m = 4 minimizing complementary Psi (breaking ties by Phi_4)."""
    d = len(null_rels)
    if d == 0 or len(A) != 4:
        return
    b = min(d, max_bits)
    z_mats = [nr[0] for nr in null_rels[:b]]
    cands = [_scan_low_rank_shifts(A[j], z_mats, M, b, keep_best=28) for j in range(4)]

    pair_top = {}
    for ia in range(4):
        for ib in range(ia + 1, 4):
            top6 = []
            worst = 10**9
            for ra, ca, ma in cands[ia]:
                for rb, cb, mb in cands[ib]:
                    lim_rk = worst - ra - rb
                    if lim_rk < 0:
                        continue
                    mab = [ma[r] ^ mb[r] for r in range(M)]
                    rkab = _gf2_rank_le(mab, M, lim_rk)
                    sab = ra + rb + rkab
                    if len(top6) < 6 or sab < worst:
                        top6.append((sab, ca, ma, cb, mb, mab))
                        top6.sort(key=lambda item: item[0])
                        if len(top6) > 6:
                            top6.pop()
                        if len(top6) == 6:
                            worst = top6[-1][0]
            pair_top[(ia, ib)] = top6

    best_key = (10**9, 10**9)
    best_cs = [0, 0, 0, 0]
    best_pairing = ((0, 1), (2, 3))
    for p1, p2 in (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))):
        ia, ib = p1
        ic, id_ = p2
        for s1, ca, ma, cb, mb, mab in pair_top[p1][:4]:
            for s2, cc, mc, cd, md, mcd in pair_top[p2][:4]:
                psi = s1 + s2
                if psi > best_key[0]:
                    continue
                cross = 0
                for mx in (ma, mb, mab):
                    for my in (mc, md, mcd):
                        cross += _gf2_rank([mx[r] ^ my[r] for r in range(M)], M)
                key = (psi, psi + cross)
                if key < best_key:
                    best_key = key
                    cs = [0, 0, 0, 0]
                    cs[ia], cs[ib], cs[ic], cs[id_] = ca, cb, cc, cd
                    best_cs = cs
                    best_pairing = (p1, p2)

    for j in range(4):
        if best_cs[j]:
            _apply_null_mask(A, lin_S, const, null_rels, j, best_cs[j], None, M)

    if d > b:
        hi_idx = list(range(b, min(d, b + 6)))
        bh = len(hi_idx)
        lim_h = 1 << bh
        zh_mats = [null_rels[i][0] for i in hi_idx]
        for ia, ib in best_pairing:
            Aab = [A[ia][r] ^ A[ib][r] for r in range(M)]
            rks_p = [_gf2_rank(A[ia], M), _gf2_rank(A[ib], M), _gf2_rank(Aab, M)]
            for idx_p, j in enumerate((ia, ib)):
                cur_j = list(A[j])
                cur_ab = list(Aab)
                best_sub = rks_p[idx_p] + rks_p[2]
                best_c = 0
                c = 0
                for step in range(1, lim_h):
                    bit = (step & -step).bit_length() - 1
                    c ^= 1 << bit
                    zm = zh_mats[bit]
                    for r in range(M):
                        cur_j[r] ^= zm[r]
                        cur_ab[r] ^= zm[r]
                    tot = _gf2_rank(cur_j, M) + _gf2_rank(cur_ab, M)
                    if tot < best_sub:
                        best_sub = tot
                        best_c = c
                if best_c:
                    _apply_null_mask(A, lin_S, const, null_rels, j, best_c, hi_idx, M)
                    Aab = [A[ia][r] ^ A[ib][r] for r in range(M)]
                    rks_p[idx_p] = _gf2_rank(A[j], M)
                    rks_p[2] = _gf2_rank(Aab, M)


def _optimize_null_shifts_joint(
    A: list[list[int]],
    lin_S: list[int],
    const: list[int],
    null_rels: list[tuple[list[int], int, int]],
    M: int,
    max_bits: int = 12,
    joint_bits: int = 10,
    early_rk: int | None = None,
) -> None:
    m = len(A)
    d = len(null_rels)
    if d == 0:
        return
    if m == 2 and joint_bits > 0:
        _optimize_null_shifts_m2(A, lin_S, const, null_rels, M, max_bits=max(max_bits, min(13, joint_bits + 1)))
        return
    if m == 3 and joint_bits > 0:
        _optimize_null_shifts_m3(A, lin_S, const, null_rels, M, max_bits=min(13, max_bits))
        return
    if m == 4 and joint_bits > 0:
        _optimize_null_shifts_m4_paired(A, lin_S, const, null_rels, M, max_bits=min(13, max_bits))
        return
    _optimize_null_shifts(A, lin_S, const, null_rels, M, max_bits=max_bits, early_rk=early_rk)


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
    seed_base: int,
    preferred_partner: int | None = None,
):
    n_out = len(A)
    best_q = 10**9
    best_ops = None
    best_lin = None

    def try_accept(s_ops, lin_M) -> None:
        nonlocal best_q, best_ops, best_lin
        q = sum(len(ops) for ops in s_ops)
        if q < best_q and _verify_decomp(A, M_ext, locked_k, M_base, s_ops, lin_M):
            best_q = q
            best_ops = s_ops
            best_lin = lin_M

    if n_out <= 4:
        if n_out <= 2:
            fc_modes = ("phi_ladder",)
        elif locked_k > 0:
            fc_modes = ("fast_collapse", "protected_lock", "phi_ladder", "anchor_phi")
        else:
            fc_modes = ("fast_collapse", "phi_ladder", "ladder_first", "anchor_phi")
        for m_idx, mode in enumerate(fc_modes):
            s_rng = random.Random(seed_base + m_idx * 13)
            s_ops, lin_M = _decompose_full_coset(A, M_ext, locked_k, M_base, mode, s_rng)
            try_accept(s_ops, lin_M)

        if n_out == 4 and locked_k == 0:
            for w_idx, w_steps in enumerate((0, 2, 4)):
                s_rng = random.Random(seed_base + 300 + w_idx * 19)
                s_ops, lin_M = _decompose_pair_split(A, M_ext, w_steps, s_rng)
                try_accept(s_ops, lin_M)
        elif n_out == 4 and locked_k == 1:
            partners = [preferred_partner] if preferred_partner in (1, 2, 3) else []
            for p_cand in (1, 2, 3):
                if p_cand not in partners:
                    partners.append(p_cand)
            for p_idx, p_cand in enumerate(partners[:2]):
                s_rng = random.Random(seed_base + 400 + p_idx * 23)
                s_ops, lin_M = _decompose_pair_split_locked(A, M_ext, M_base, p_cand, s_rng)
                try_accept(s_ops, lin_M)

    if best_ops is None:
        stage_ops = [[] for _ in range(locked_k + 1)]
        lin_M = [0] * n_out
        for j in range(n_out):
            st = j if j < locked_k else locked_k
            mat = list(A[j])
            while True:
                p = -1
                for i in range(M_ext):
                    if mat[i]:
                        p = i
                        break
                if p == -1:
                    break
                q_bit = (mat[p] & -mat[p]).bit_length() - 1
                u, v = mat[p], mat[q_bit]
                _apply_uv_mat(mat, u, v)
                lin_M[j] ^= u & v
                stage_ops[st].append((u, v, [j]))
        best_q = sum(len(ops) for ops in stage_ops)
        best_ops = stage_ops
        best_lin = lin_M

    return best_q, best_ops, best_lin


def _eval_k0_sub(
    tt: list[int],
    forb: list[tuple[int, int]],
    N: int,
    target_tts: list[int],
    n_proj: int,
    shift_bits: int,
    joint_bits: int,
    rng: random.Random,
    eval_top_projs: int = 1,
    try_extra_m: bool = False,
    require_full: bool | None = None,
):
    S = len(tt)
    n_out = len(target_tts)
    req_full = (n_out > 1) if require_full is None else require_full

    M_min = 2
    while 1 + S + M_min * (M_min - 1) // 2 < N:
        M_min += 1
    if M_min > S:
        M_min = S

    projections = []
    if N == 64 and n_out == 1 and M_min > 3:
        M_sub = M_min - 1
        for _ in range(32):
            G = _pick_subspace(S, M_sub, forb, rng)
            res = _try_projection_targets(tt, G, N, target_tts, require_full=False)
            if res is not None:
                A, lin_S, const, null_rels = res
                _optimize_null_shifts(A, lin_S, const, null_rels, M_sub, max_bits=shift_bits, early_rk=4)
                projections.append((M_sub, G, A, lin_S, const))
                if len(projections) >= 4:
                    break

    m_stop = min(S, M_min + 1) if try_extra_m else S
    got_any = False
    for M_try in range(M_min, S + 1):
        if M_try == S:
            G = [1 << i for i in range(S)]
            res = _try_projection_targets(tt, G, N, target_tts, require_full=req_full)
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
            res = _try_projection_targets(tt, G, N, target_tts, require_full=req_full)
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

    if n_out == 4:
        projections.sort(key=lambda pr: _min_psi_4(pr[2], pr[0]))
    else:
        projections.sort(key=lambda pr: _phi_sum(pr[2], pr[0]))
    eval_projs = projections[: max(1, eval_top_projs)]

    best_q = 10**9
    best_pack = None
    for proj_idx, (M, G, A, lin_S, const) in enumerate(eval_projs):
        q, s_ops, lin_M = _solve_best_decomposition(A, M, 0, M, 1000 + proj_idx * 41)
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
    n_proj: int,
    shift_bits: int,
    joint_bits: int,
    rng: random.Random,
    eval_top_projs: int = 1,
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

    cand_m0 = valid_m0[:10]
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
                if rk0 <= early_rk0:
                    if len(screened) >= 2:
                        break
            if not screened:
                continue
            screened.sort(key=lambda item: item[0])

            best_m0_pack = None
            best_m0_metric = (10**9, 10**9)
            for rk0, m0, E0_tt, A0_l, lin0_l, c0_l in screened[:2]:
                sub_masks = _complete_basis_masks([m0], n_out)
                E_rest_tt = [_comb(target_tts, sm) for sm in sub_masks[1:]]
                res1 = _try_projection_targets(tt + [E0_tt], G_1, N, E_rest_tt, require_full=True)
                if res1 is None:
                    continue
                A1_l, lin1_l, c1_l, nr1 = res1
                A0_emb = _embed_mat(A0_l[0], idx_map_0, M_ext)
                pref_partner = None

                if n_out == 4 and nr1 and joint_bits > 0:
                    # Partner-aware exact pair-table null-shift search for (A0, Ap) + (Aq, Ar)
                    b1 = min(len(nr1), min(13, shift_bits))
                    z1_mats = [nr[0] for nr in nr1[:b1]]
                    cands1 = [_scan_low_rank_shifts(A1_l[j], z1_mats, M_base, b1, keep_best=28) for j in range(3)]

                    best_psi = 10**9
                    best_cs = [0, 0, 0]
                    best_p = 0
                    for p in range(3):
                        best_p_sum = 10**9
                        best_cp = 0
                        for rp, cp, mp in cands1[p]:
                            mp_emb = _embed_mat(mp, idx_map_1, M_ext)
                            rk0p = _gf2_rank([A0_emb[r] ^ mp_emb[r] for r in range(M_ext)], M_ext)
                            if rp + rk0p < best_p_sum:
                                best_p_sum = rp + rk0p
                                best_cp = cp
                        q, r = [k for k in range(3) if k != p]
                        best_qr_sum = 10**9
                        best_cq = 0
                        best_cr = 0
                        for rq, cq, mq in cands1[q]:
                            for rr, cr, mr in cands1[r]:
                                lim_rk = best_qr_sum - rq - rr - 2
                                if lim_rk < 0:
                                    continue
                                mqr = [mq[k] ^ mr[k] for k in range(M_base)]
                                rkqr = _gf2_rank_le(mqr, M_base, lim_rk)
                                if rkqr <= lim_rk:
                                    best_qr_sum = rq + rr + rkqr
                                    best_cq = cq
                                    best_cr = cr
                        psi = rk0 + best_p_sum + best_qr_sum
                        if psi < best_psi:
                            best_psi = psi
                            cs = [0, 0, 0]
                            cs[p], cs[q], cs[r] = best_cp, best_cq, best_cr
                            best_cs = cs
                            best_p = p
                    for j in range(3):
                        if best_cs[j]:
                            _apply_null_mask(A1_l, lin1_l, c1_l, nr1, j, best_cs[j], None, M_base)
                    pref_partner = best_p + 1
                    A_ext = [A0_emb] + [_embed_mat(mat, idx_map_1, M_ext) for mat in A1_l]
                    metric = (best_psi, _phi_sum(A_ext, M_ext))
                else:
                    _optimize_null_shifts_joint(
                        A1_l, lin1_l, c1_l, nr1, M_base,
                        max_bits=shift_bits, joint_bits=joint_bits,
                    )
                    A_ext = [A0_emb] + [_embed_mat(mat, idx_map_1, M_ext) for mat in A1_l]
                    metric = (rk0 * (1 << (n_out - 1)) + _phi_sum(A_ext, M_ext), rk0)

                lin_S_ext = lin0_l + lin1_l
                const_ext = c0_l + c1_l
                if metric < best_m0_metric:
                    best_m0_metric = metric
                    best_m0_pack = (M_base, M_ext, G_ext, A_ext, lin_S_ext, const_ext, sub_masks, metric, pref_partner)
            if best_m0_pack is not None:
                candidates.append(best_m0_pack)
                if len(candidates) >= n_proj:
                    break
        if candidates:
            break

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[7])
    eval_projs = candidates[: max(1, eval_top_projs)]
    best_q = 10**9
    best_res = None
    for proj_idx, (M_base, M_ext, G_ext, A_ext, lin_S_ext, const_ext, sub_masks, _, pref_partner) in enumerate(eval_projs):
        q, s_ops, lin_M = _solve_best_decomposition(
            A_ext, M_ext, 1, M_base, 2000 + proj_idx * 41, preferred_partner=pref_partner
        )
        if q < best_q:
            best_q = q
            best_res = (q, (1, G_ext, lin_S_ext, const_ext, s_ops, lin_M), sub_masks)
    return best_res


def _eval_n6(D_tt: list[int]) -> ReversibleCircuit:
    t0 = time.monotonic()
    n = 6
    N = 64

    best_score = 10**18
    best_sol = None

    # Track A: S1 = 11 (B = 0, Q = 14, T_build = 5)
    S1 = 11
    M_base = 11
    M_ext = 13
    idx_map_0 = list(range(11))
    idx_map_1 = list(range(10)) + [11]
    idx_map_2 = list(range(9)) + [11, 12]

    seed_packs = []
    for seed in range(1, 500):
        if time.monotonic() - t0 > 1.6 and len(seed_packs) >= 4:
            break
        rng = random.Random(7000 + seed)
        tt11, build_ops, pivots, _ = _build_basis_steps(n, S1, rng)
        valid_m0 = _find_in_span_masks(D_tt, pivots)
        if not valid_m0:
            continue

        m0 = valid_m0[0]
        E0_tt = _comb(D_tt, m0)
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

        forb = _make_forb(n, build_ops)
        G_sub2 = _pick_subspace(S1, 9, forb, rng)
        G_sub = _extend_basis(G_sub2, S1, 10, forb, rng)
        G_0 = _extend_basis(G_sub, S1, 11, forb, rng)
        G_1 = G_sub + [1 << S1]
        G_2 = G_sub2 + [1 << S1, 1 << (S1 + 1)]
        G_ext = G_0 + [1 << S1, 1 << (S1 + 1)]

        res0 = _try_projection_targets(tt11, G_0, N, [E0_tt], require_full=False)
        if res0 is None:
            continue
        A0_l, lin0_l, c0_l, nr0 = res0
        _optimize_null_shifts(A0_l, lin0_l, c0_l, nr0, M_base, max_bits=13, early_rk=4)

        found_m1 = None
        best_m1_rk = 10**9
        for m1 in valid_m1[:6]:
            E1_tt = _comb(D_tt, m1)
            res1 = _try_projection_targets(tt11 + [E0_tt], G_1, N, [E1_tt], require_full=False)
            if res1 is None:
                continue
            A1_l, lin1_l, c1_l, nr1 = res1
            _optimize_null_shifts(A1_l, lin1_l, c1_l, nr1, M_base, max_bits=12, early_rk=4)

            all_masks = _complete_basis_masks([m0, m1], 8)
            E_rest_tt = [_comb(D_tt, m) for m in all_masks[2:]]
            res2 = _try_projection_targets(tt11 + [E0_tt, E1_tt], G_2, N, E_rest_tt, require_full=True)
            if res2 is None:
                continue
            A2_l, lin2_l, c2_l, nr2 = res2
            _optimize_null_shifts(A2_l, lin2_l, c2_l, nr2, M_base, max_bits=12, early_rk=4)

            rks6 = [_gf2_rank(A2_l[idx], M_base) for idx in range(6)]
            order6 = sorted(range(6), key=lambda idx: rks6[idx])
            m1_metric = _gf2_rank(A1_l[0], M_base) + rks6[order6[0]]
            if m1_metric < best_m1_rk:
                best_m1_rk = m1_metric
                all_masks_ord = all_masks[:2] + [all_masks[2 + i] for i in order6]
                A2_es = [_embed_mat(A2_l[i], idx_map_2, M_ext) for i in order6]
                lin2s = [lin2_l[i] for i in order6]
                c2s = [c2_l[i] for i in order6]
                found_m1 = (
                    tt11, build_ops, G_ext, all_masks_ord,
                    _embed_mat(A0_l[0], idx_map_0, M_ext), lin0_l[0], c0_l[0],
                    _embed_mat(A1_l[0], idx_map_1, M_ext), lin1_l[0], c1_l[0],
                    A2_es, lin2s, c2s,
                )
                if m1_metric <= 10:
                    break

        if found_m1 is not None:
            seed_packs.append(found_m1)
            if len(seed_packs) >= 8:
                break

    for sp_idx, sp in enumerate(seed_packs):
        if sp_idx >= 2 and time.monotonic() - t0 > 4.2:
            break
        (
            tt11, build_ops, G_ext1, all_masks,
            A0_e, lin0, c0, A1_e, lin1, c1, A2_es, lin2s, c2s,
        ) = sp

        masks_b1_3 = all_masks[:3]
        rem5 = all_masks[3:]
        A_ext1_3 = [A0_e, A1_e, A2_es[0]]
        lin_S1_3 = [lin0, lin1, lin2s[0]]
        const1_3 = [c0, c1, c2s[0]]
        q1_3, s_ops1_3, lin_M1_3 = _solve_best_decomposition(
            A_ext1_3, M_ext, 2, M_base, 3100 + sp_idx * 97
        )
        b1_pack_3 = (2, G_ext1, lin_S1_3, const1_3, s_ops1_3, lin_M1_3)
        E_b1_3_tt = [_comb(D_tt, m) for m in masks_b1_3]

        # 3 + 2 + 3 and 3 + 2 + 2 + 1
        tt2_32 = tt11[:9] + E_b1_3_tt
        forb2_32 = _make_forb(n, build_ops[:3])
        pair_splits = [(0, 1), (0, 2), (1, 2)] if sp_idx < 4 else [(0, 1)]
        for ps_idx, (i_a, i_b) in enumerate(pair_splits):
            b_rng = random.Random(4100 + sp_idx * 97 + ps_idx * 17)
            masks_b2 = [rem5[i_a], rem5[i_b]]
            masks_b3_all = [rem5[k] for k in range(5) if k != i_a and k != i_b]
            b2_res = _eval_k0_sub(
                tt2_32, forb2_32, N, [_comb(D_tt, m) for m in masks_b2],
                n_proj=3, shift_bits=13, joint_bits=13, rng=b_rng, eval_top_projs=3, try_extra_m=True,
            )
            if b2_res is None:
                continue
            q2, b2_pack = b2_res
            E_b2_tt = [_comb(D_tt, m) for m in masks_b2]

            tt3 = tt11[:6] + E_b2_tt + E_b1_3_tt
            piv3, dim3 = _span_pivots(tt3, N)
            b3_res = None
            actual_masks_b3 = masks_b3_all
            if dim3 == N:
                b3_res = _eval_k0_sub(
                    tt3, [], N, [_comb(D_tt, m) for m in masks_b3_all],
                    n_proj=3, shift_bits=12, joint_bits=12, rng=b_rng, eval_top_projs=3, try_extra_m=True,
                )
            else:
                k1_r = _eval_k1_sub(
                    tt3, [], piv3, N, [_comb(D_tt, m) for m in masks_b3_all],
                    n_proj=2, shift_bits=12, joint_bits=12, rng=b_rng, eval_top_projs=2,
                )
                if k1_r is not None:
                    q3, b3_pack, sub_m3 = k1_r
                    b3_res = (q3, b3_pack)
                    actual_masks_b3 = [_comb(masks_b3_all, sm) for sm in sub_m3]
            if b3_res is not None:
                q3, b3_pack = b3_res
                sc = (5 + q1_3 + q2 + q3) * 14
                if sc < best_score:
                    best_score = sc
                    final_m = actual_masks_b3 + masks_b2 + masks_b1_3
                    best_sol = (0, [5, 3, 0], build_ops, [b1_pack_3, b2_pack, b3_pack], final_m)

            if ps_idx == 0:
                tt3_4b = tt11[:7] + E_b2_tt + E_b1_3_tt
                _, dim3_4b = _span_pivots(tt3_4b, N)
                if dim3_4b == N:
                    m_b3 = masks_b3_all[:2]
                    m_b4 = masks_b3_all[2:]
                    r3 = _eval_k0_sub(
                        tt3_4b, _make_forb(n, build_ops[:1]), N, [_comb(D_tt, m) for m in m_b3],
                        n_proj=3, shift_bits=13, joint_bits=13, rng=b_rng, eval_top_projs=3, try_extra_m=True,
                    )
                    if r3 is not None:
                        q3_4, p3_4 = r3
                        E_b3_tt = [_comb(D_tt, m) for m in m_b3]
                        tt4_4b = tt11[:6] + E_b3_tt + E_b2_tt + E_b1_3_tt
                        r4 = _eval_k0_sub(
                            tt4_4b, [], N, [_comb(D_tt, m) for m in m_b4],
                            n_proj=3, shift_bits=13, joint_bits=0, rng=b_rng, eval_top_projs=4, try_extra_m=False,
                        )
                        if r4 is not None:
                            q4_4, p4_4 = r4
                            sc = (5 + q1_3 + q2 + q3_4 + q4_4) * 14
                            if sc < best_score:
                                best_score = sc
                                final_m = m_b4 + m_b3 + masks_b2 + masks_b1_3
                                best_sol = (0, [5, 3, 1, 0], build_ops, [b1_pack_3, b2_pack, p3_4, p4_4], final_m)

        # 3 + 3 + 2
        b_rng = random.Random(4200 + sp_idx * 97)
        tt2 = tt11[:8] + E_b1_3_tt
        forb2 = _make_forb(n, build_ops[:2])
        piv2, dim2 = _span_pivots(tt2, N)
        chosen_splits = []
        if dim2 == N:
            chosen_splits = [(rem5[:3], rem5[3:]), (rem5[1:4], [rem5[0], rem5[4]])]
        else:
            for idxs in combinations(range(5), 3):
                cand_b2 = [rem5[i] for i in idxs]
                if _find_in_span_masks([_comb(D_tt, m) for m in cand_b2], piv2):
                    cand_b3 = [rem5[i] for i in range(5) if i not in idxs]
                    chosen_splits.append((cand_b2, cand_b3))
                    if len(chosen_splits) >= 2:
                        break
        for masks_b2, masks_b3 in chosen_splits[: (2 if sp_idx < 4 else 1)]:
            b2_res = None
            actual_masks_b2 = masks_b2
            if dim2 == N:
                b2_res = _eval_k0_sub(
                    tt2, forb2, N, [_comb(D_tt, m) for m in masks_b2],
                    n_proj=3, shift_bits=12, joint_bits=12, rng=b_rng, eval_top_projs=3, try_extra_m=True,
                )
            else:
                k1_r = _eval_k1_sub(
                    tt2, forb2, piv2, N, [_comb(D_tt, m) for m in masks_b2],
                    n_proj=2, shift_bits=12, joint_bits=12, rng=b_rng, eval_top_projs=2,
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
                    tt3, [], N, [_comb(D_tt, m) for m in masks_b3],
                    n_proj=3, shift_bits=13, joint_bits=13, rng=b_rng, eval_top_projs=3, try_extra_m=True,
                )
                if b3_res is not None:
                    q3, b3_pack = b3_res
                    sc = (5 + q1_3 + q2 + q3) * 14
                    if sc < best_score:
                        best_score = sc
                        final_m = masks_b3 + actual_masks_b2 + masks_b1_3
                        best_sol = (0, [5, 2, 0], build_ops, [b1_pack_3, b2_pack, b3_pack], final_m)

    # Track B: S1 = 12 (B = 0, Q = 14, T_build = 6, k = 0 Batch 1!) -> 2+2+2+2 and 2+3+3
    for s12_idx in range(8):
        if time.monotonic() - t0 > 6.5:
            break
        rng12 = random.Random(9500 + s12_idx * 37)
        tt12, ops12, piv12, _ = _build_basis_steps(n, 12, rng12)
        if len(ops12) != 6:
            continue
        valid_m0 = _find_in_span_masks(D_tt, piv12)
        v_basis = _extract_basis(valid_m0, 8)
        if len(v_basis) < 2:
            continue
        all_masks = _complete_basis_masks(v_basis, 8)
        m_b1 = all_masks[:2]
        rem6 = all_masks[2:]
        r1 = _eval_k0_sub(
            tt12, _make_forb(n, ops12), N, [_comb(D_tt, m) for m in m_b1],
            n_proj=3, shift_bits=13, joint_bits=13, rng=rng12, eval_top_projs=3, try_extra_m=True, require_full=False,
        )
        if r1 is None:
            continue
        q1, p1 = r1
        E1 = [_comb(D_tt, m) for m in m_b1]

        # 2 + 2 + 2 + 2 (r_seq = [6, 4, 2, 0])
        tt2 = tt12[:10] + E1
        _, dim2 = _span_pivots(tt2, N)
        if dim2 == N:
            m_b2, m_b3, m_b4 = rem6[0:2], rem6[2:4], rem6[4:6]
            r2 = _eval_k0_sub(
                tt2, _make_forb(n, ops12[:4]), N, [_comb(D_tt, m) for m in m_b2],
                n_proj=3, shift_bits=13, joint_bits=13, rng=rng12, eval_top_projs=3, try_extra_m=True,
            )
            if r2 is not None:
                q2, p2 = r2
                E2 = [_comb(D_tt, m) for m in m_b2]
                tt3 = tt12[:8] + E2 + E1
                r3 = _eval_k0_sub(
                    tt3, _make_forb(n, ops12[:2]), N, [_comb(D_tt, m) for m in m_b3],
                    n_proj=3, shift_bits=13, joint_bits=13, rng=rng12, eval_top_projs=3, try_extra_m=True,
                )
                if r3 is not None:
                    q3, p3 = r3
                    E3 = [_comb(D_tt, m) for m in m_b3]
                    tt4 = tt12[:6] + E3 + E2 + E1
                    r4 = _eval_k0_sub(
                        tt4, [], N, [_comb(D_tt, m) for m in m_b4],
                        n_proj=3, shift_bits=13, joint_bits=13, rng=rng12, eval_top_projs=3, try_extra_m=True,
                    )
                    if r4 is not None:
                        q4, p4 = r4
                        sc = (6 + q1 + q2 + q3 + q4) * 14
                        if sc < best_score:
                            best_score = sc
                            best_sol = (0, [6, 4, 2, 0], ops12, [p1, p2, p3, p4], m_b4 + m_b3 + m_b2 + m_b1)

        # 2 + 3 + 3 (r_seq = [6, 3, 0])
        tt2_3 = tt12[:9] + E1
        forb2_3 = _make_forb(n, ops12[:3])
        piv2_3, dim2_3 = _span_pivots(tt2_3, N)
        r2_3 = None
        am2 = None
        m_b3_3 = None
        if dim2_3 == N:
            m_b2_3, m_b3_3 = rem6[:3], rem6[3:]
            r2_3 = _eval_k0_sub(
                tt2_3, forb2_3, N, [_comb(D_tt, m) for m in m_b2_3],
                n_proj=3, shift_bits=12, joint_bits=12, rng=rng12, eval_top_projs=2, try_extra_m=True,
            )
            am2 = m_b2_3
        else:
            rem6_tts = [_comb(D_tt, m) for m in rem6]
            vm2 = _find_in_span_masks(rem6_tts, piv2_3)
            if vm2:
                sub6 = _complete_basis_masks([vm2[0]], 6)
                rem6_ord = [_comb(rem6, sm) for sm in sub6]
                m_b2_3, m_b3_3 = rem6_ord[:3], rem6_ord[3:]
                k1_r2 = _eval_k1_sub(
                    tt2_3, forb2_3, piv2_3, N, [_comb(D_tt, m) for m in m_b2_3],
                    n_proj=2, shift_bits=12, joint_bits=12, rng=rng12, eval_top_projs=2,
                )
                if k1_r2 is not None:
                    r2_3 = (k1_r2[0], k1_r2[1])
                    am2 = [_comb(m_b2_3, sm) for sm in k1_r2[2]]
        if r2_3 is not None:
            q2_3, p2_3 = r2_3
            E2_3 = [_comb(D_tt, m) for m in am2]
            tt3_3 = tt12[:6] + E2_3 + E1
            piv3_3, dim3_3 = _span_pivots(tt3_3, N)
            r3_3 = None
            am3 = m_b3_3
            if dim3_3 == N:
                r3_3 = _eval_k0_sub(
                    tt3_3, [], N, [_comb(D_tt, m) for m in m_b3_3],
                    n_proj=3, shift_bits=12, joint_bits=12, rng=rng12, eval_top_projs=3, try_extra_m=True,
                )
            else:
                k1_r3 = _eval_k1_sub(
                    tt3_3, [], piv3_3, N, [_comb(D_tt, m) for m in m_b3_3],
                    n_proj=2, shift_bits=12, joint_bits=12, rng=rng12, eval_top_projs=2,
                )
                if k1_r3 is not None:
                    r3_3 = (k1_r3[0], k1_r3[1])
                    am3 = [_comb(m_b3_3, sm) for sm in k1_r3[2]]
            if r3_3 is not None:
                q3_3, p3_3 = r3_3
                sc = (6 + q1 + q2_3 + q3_3) * 14
                if sc < best_score:
                    best_score = sc
                    best_sol = (0, [6, 3, 0], ops12, [p1, p2_3, p3_3], am3 + am2 + m_b1)

    if best_sol is None:
        rng = random.Random(42)
        tt13, ops13, _, _ = _build_basis_steps(n, None, rng)
        r0 = _eval_k0_sub(
            tt13, _make_forb(n, ops13), N, D_tt,
            n_proj=2, shift_bits=10, joint_bits=0, rng=rng, eval_top_projs=2,
        )
        _, pack0 = r0
        best_sol = (len(ops13), [0], ops13, [pack0], None)

    return _emit_circuit_multibatch(n, best_sol)


def _eval_n10(D_tt: list[int]) -> ReversibleCircuit:
    t0 = time.monotonic()
    TIME_BUDGET = 54.0
    n = 10
    N = 1024

    best_score = 10**18
    best_sol = None

    # Collect up to 8 valid S = 47 bases with non-empty valid_m0
    bases_47 = []
    for seed in (42, 137, 271, 503, 733, 911, 1013, 1237, 1499, 1777, 2003, 2311, 2659, 3001):
        if time.monotonic() - t0 > 4.0 and len(bases_47) >= 4:
            break
        b_rng = random.Random(seed)
        tt47, ops47, piv47, dim47 = _build_basis_steps(n, 47, b_rng)
        valid_m0 = _find_in_span_masks(D_tt, piv47)
        if valid_m0:
            v_basis = _extract_basis(valid_m0, 8)
            bases_47.append((seed, tt47, ops47, piv47, dim47, v_basis))
            if len(bases_47) >= 8:
                break

    def eval_4plus4(seed, tt47, ops47, piv47, all_masks, split_tag: int, n_proj: int, top_p: int) -> None:
        nonlocal best_score, best_sol
        sub_rng = random.Random(seed * 31 + 101 + split_tag * 71)
        masks_b1 = all_masks[:4]
        masks_b2 = all_masks[4:]
        b1_res = _eval_k1_sub(
            tt47, _make_forb(n, ops47), piv47, N, [_comb(D_tt, m) for m in masks_b1],
            n_proj=n_proj, shift_bits=13, joint_bits=13, rng=sub_rng, eval_top_projs=top_p,
        )
        if b1_res is None:
            return
        q1, b1_pack, sub_m1 = b1_res
        actual_masks_b1 = [_comb(masks_b1, sm) for sm in sub_m1]
        E_b1_tt = [_comb(D_tt, m) for m in actual_masks_b1]
        tt2 = tt47[:43] + E_b1_tt
        b2_res = _eval_k0_sub(
            tt2, _make_forb(n, ops47[:33]), N, [_comb(D_tt, m) for m in masks_b2],
            n_proj=n_proj, shift_bits=13, joint_bits=13, rng=sub_rng, eval_top_projs=top_p,
        )
        if b2_res is None:
            return
        q2, b2_pack = b2_res
        sc = (37 + q1 + q2) * 51
        if sc < best_score:
            best_score = sc
            best_sol = (33, [4, 0], ops47, [b1_pack, b2_pack], masks_b2 + actual_masks_b1)

    def eval_3plus3plus2(seed, tt47, ops47, piv47, all_masks, split_tag: int, n_proj: int, top_p: int) -> None:
        nonlocal best_score, best_sol
        sub_rng = random.Random(seed * 31 + 202 + split_tag * 73)
        masks_b1 = all_masks[:3]
        masks_b2 = all_masks[3:6]
        masks_b3 = all_masks[6:8]
        b1_res = _eval_k1_sub(
            tt47, _make_forb(n, ops47), piv47, N, [_comb(D_tt, m) for m in masks_b1],
            n_proj=n_proj, shift_bits=12, joint_bits=12, rng=sub_rng, eval_top_projs=top_p,
        )
        if b1_res is None:
            return
        q1, b1_pack, sub_m1 = b1_res
        actual_masks_b1 = [_comb(masks_b1, sm) for sm in sub_m1]
        E_b1_tt = [_comb(D_tt, m) for m in actual_masks_b1]
        tt2 = tt47[:44] + E_b1_tt
        forb2 = _make_forb(n, ops47[:34])
        b2_res = _eval_k0_sub(
            tt2, forb2, N, [_comb(D_tt, m) for m in masks_b2],
            n_proj=n_proj, shift_bits=12, joint_bits=12, rng=sub_rng, eval_top_projs=top_p,
        )
        actual_masks_b2 = masks_b2
        if b2_res is None:
            piv2, _ = _span_pivots(tt2, N)
            k1_r = _eval_k1_sub(
                tt2, forb2, piv2, N, [_comb(D_tt, m) for m in masks_b2],
                n_proj=2, shift_bits=12, joint_bits=12, rng=sub_rng, eval_top_projs=1,
            )
            if k1_r is not None:
                q2, b2_pack, sub_m2 = k1_r
                b2_res = (q2, b2_pack)
                actual_masks_b2 = [_comb(masks_b2, sm) for sm in sub_m2]
        if b2_res is None:
            return
        q2, b2_pack = b2_res
        E_b2_tt = [_comb(D_tt, m) for m in actual_masks_b2]
        tt3 = tt47[:42] + E_b2_tt + E_b1_tt
        b3_res = _eval_k0_sub(
            tt3, _make_forb(n, ops47[:32]), N, [_comb(D_tt, m) for m in masks_b3],
            n_proj=n_proj, shift_bits=13, joint_bits=13, rng=sub_rng, eval_top_projs=3,
        )
        if b3_res is None:
            return
        q3, b3_pack = b3_res
        sc = (37 + q1 + q2 + q3) * 50
        if sc < best_score:
            best_score = sc
            final_m = masks_b3 + actual_masks_b2 + actual_masks_b1
            best_sol = (32, [5, 2, 0], ops47, [b1_pack, b2_pack, b3_pack], final_m)

    # Phase 1: Q = 51 (4 + 4) on first 3 bases
    for b_idx in range(min(3, len(bases_47))):
        if b_idx >= 1 and time.monotonic() - t0 > 18.0:
            break
        seed, tt47, ops47, piv47, _, v_basis = bases_47[b_idx]
        eval_4plus4(seed, tt47, ops47, piv47, _complete_basis_masks(v_basis, 8), 0, n_proj=3, top_p=2)

    # Phase 2: Q = 50 (3 + 3 + 2, S = 47) on first 4 bases
    for b_idx in range(min(4, len(bases_47))):
        if time.monotonic() - t0 > 33.0:
            break
        seed, tt47, ops47, piv47, _, v_basis = bases_47[b_idx]
        eval_3plus3plus2(seed, tt47, ops47, piv47, _complete_basis_masks(v_basis, 8), 0, n_proj=3, top_p=2)

    # Phase 3: Q = 50 (2 + 3 + 3, S = 48, all k = 0)
    for s48 in (42, 137, 271):
        if time.monotonic() - t0 > 42.0:
            break
        rng48 = random.Random(8800 + s48)
        tt48, ops48, _, dim48 = _build_basis_steps(n, 48, rng48)
        if dim48 < N or len(ops48) != 38:
            continue
        r1 = _eval_k0_sub(
            tt48, _make_forb(n, ops48), N, D_tt[6:8],
            n_proj=3, shift_bits=13, joint_bits=13, rng=rng48, eval_top_projs=3,
        )
        if r1 is None:
            continue
        q1, p1 = r1
        tt2 = tt48[:45] + D_tt[6:8]
        r2 = _eval_k0_sub(
            tt2, _make_forb(n, ops48[:35]), N, D_tt[3:6],
            n_proj=3, shift_bits=12, joint_bits=12, rng=rng48, eval_top_projs=2,
        )
        if r2 is None:
            continue
        q2, p2 = r2
        tt3 = tt48[:42] + D_tt[3:8]
        r3 = _eval_k0_sub(
            tt3, _make_forb(n, ops48[:32]), N, D_tt[0:3],
            n_proj=3, shift_bits=12, joint_bits=12, rng=rng48, eval_top_projs=2,
        )
        if r3 is None:
            continue
        q3, p3 = r3
        sc = (38 + q1 + q2 + q3) * 50
        if sc < best_score:
            best_score = sc
            best_sol = (32, [6, 3, 0], ops48, [p1, p2, p3], None)

    # Phase 4: Additional bases & alternate splits for Q = 51 (4+4) and Q = 50 (3+3+2) within strict budget
    for b_idx in range(3, len(bases_47)):
        if time.monotonic() - t0 > TIME_BUDGET:
            break
        seed, tt47, ops47, piv47, _, v_basis = bases_47[b_idx]
        all_masks = _complete_basis_masks(v_basis, 8)
        eval_4plus4(seed, tt47, ops47, piv47, all_masks, 0, n_proj=2, top_p=2)
        if time.monotonic() - t0 > TIME_BUDGET:
            break
        if b_idx >= 4:
            eval_3plus3plus2(seed, tt47, ops47, piv47, all_masks, 0, n_proj=2, top_p=2)

    for b_idx in range(min(3, len(bases_47))):
        if time.monotonic() - t0 > TIME_BUDGET:
            break
        seed, tt47, ops47, piv47, _, v_basis = bases_47[b_idx]
        all_masks = _complete_basis_masks(v_basis, 8)
        alt_masks = [all_masks[0]] + all_masks[5:8] + all_masks[1:5]
        eval_4plus4(seed, tt47, ops47, piv47, alt_masks, 1, n_proj=2, top_p=2)
        if time.monotonic() - t0 > TIME_BUDGET:
            break
        alt3 = [all_masks[0]] + all_masks[6:8] + all_masks[1:4] + all_masks[4:6]
        eval_3plus3plus2(seed, tt47, ops47, piv47, alt3, 1, n_proj=2, top_p=2)

    if best_sol is None:
        rng0 = random.Random(42)
        tt48, ops48, _, _ = _build_basis_steps(n, None, rng0)
        G = [1 << i for i in range(len(tt48))]
        A, lin_S, const, _ = _try_projection_targets(tt48, G, N, D_tt, require_full=True, max_nulls=0)
        q, s_ops, lin_M = _solve_best_decomposition(A, len(G), 0, len(G), 9000)
        pack0 = (0, G, lin_S, const, s_ops, lin_M)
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

    # Fast exact path for non-scored sizes (n = 7, 8, 9, ...)
    rng = random.Random(42)
    tt, ops, _, _ = _build_basis_steps(n, None, rng)
    M = len(tt)
    G = [1 << i for i in range(M)]
    A, lin_S, const, _ = _try_projection_targets(tt, G, N, D_tt, require_full=True, max_nulls=0)
    ops_list = []
    lin_M = [0] * 8
    for j in range(8):
        mat = list(A[j])
        while True:
            p = -1
            for i in range(M):
                if mat[i]:
                    p = i
                    break
            if p == -1:
                break
            q_bit = (mat[p] & -mat[p]).bit_length() - 1
            u, v = mat[p], mat[q_bit]
            _apply_uv_mat(mat, u, v)
            lin_M[j] ^= u & v
            ops_list.append((u, v, [j]))
    pack0 = (0, G, lin_S, const, [ops_list], lin_M)
    return _emit_circuit_multibatch(n, (len(ops), [0], ops, [pack0], None))


def build(n: int) -> ReversibleCircuit:
    table = DATA[: 1 << n]
    if len(table) < (1 << n):
        table = table + [0] * ((1 << n) - len(table))
    if n <= 5:
        return _build_anf(n, table)
    return _build_dickson(n, table)
