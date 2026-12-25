"""QROM via projected quadratic spanning basis, GL(8,2) min-rank rebasing, and kernel-aligned simultaneous Dickson factorization."""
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


def _invert_8x8(rows: list[int]) -> list[int]:
    r = list(rows)
    inv = [1 << i for i in range(8)]
    for col in range(8):
        bit = 1 << col
        piv = -1
        for i in range(col, 8):
            if r[i] & bit:
                piv = i
                break
        if piv != col:
            r[col], r[piv] = r[piv], r[col]
            inv[col], inv[piv] = inv[piv], inv[col]
        rc = r[col]
        ic = inv[col]
        for i in range(8):
            if i != col and (r[i] & bit):
                r[i] ^= rc
                inv[i] ^= ic
    return inv


def _min_rank_basis(A: list[list[int]], M: int):
    combos = [None] * 256
    combos[0] = [0] * M
    ranks = [0] * 256
    for mask in range(1, 256):
        lsb = mask & -mask
        bit = lsb.bit_length() - 1
        prev = combos[mask ^ lsb]
        Ab = A[bit]
        mat = [prev[r] ^ Ab[r] for r in range(M)]
        combos[mask] = mat
        ranks[mask] = _gf2_rank(mat, M)

    orig_sum = sum(ranks[1 << i] for i in range(8))
    order = sorted(range(1, 256), key=lambda m: (ranks[m], _popcount(m)))
    piv = [0] * 8
    basis_masks = []
    for mask in order:
        v = mask
        while v:
            p = v.bit_length() - 1
            b = piv[p]
            if b:
                v ^= b
            else:
                piv[p] = v
                basis_masks.append(mask)
                break
        if len(basis_masks) == 8:
            break

    new_sum = sum(ranks[m] for m in basis_masks)
    if new_sum < orig_sum:
        return [list(combos[m]) for m in basis_masks], basis_masks, new_sum
    return None, None, orig_sum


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


def _build_proj_forms(basis: list[int], W: list[int], analyses) -> list[list[int]]:
    d = len(basis)
    forms = []
    for j in W:
        an = analyses[j]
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


def _find_uv_in_subspace(basis: list[int], W: list[int], analyses, rng, active=None):
    d = len(basis)
    if d < 2:
        return None
    forms = _build_proj_forms(basis, W, analyses)
    if d <= 6:
        cands = list(range(1, 1 << d))
    else:
        cands = [1 << i for i in range(d)]
        extra = min(80, (1 << min(d, 12)) - 1)
        for _ in range(extra):
            cands.append(rng.randrange(1, 1 << d))

    check_bonus = active is not None and len(W) >= 3 and len(W) < len(active)
    w_set = set(W) if check_bonus else None
    best_uv = None
    best_bonus = -1
    found_cnt = 0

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
        for k in active:
            if k in w_set:
                continue
            ker_k = analyses[k][1]
            if any((_popcount(u & kv) & 1) or (_popcount(v & kv) & 1) for kv in ker_k):
                continue
            xk = _solve_sym_rhs(analyses[k], u)
            if _popcount(xk & v) & 1:
                bonus += 1
        if bonus > best_bonus:
            best_bonus = bonus
            best_uv = (u, v)
        found_cnt += 1
        if found_cnt >= 4 or bonus >= len(active) - len(W):
            break
    return best_uv


def _aligned_subspace(a: int, b: int, t: int, A, analyses, M: int) -> list[int]:
    K_t = analyses[t][1]
    if not K_t:
        return []
    Aa = A[a]
    imgs = []
    piv = [0] * M
    for x in K_t:
        y = _mat_vec(Aa, x)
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
    if not imgs:
        return []
    K_b = analyses[b][1]
    if not K_b:
        return imgs
    q = len(imgs)
    constraints = []
    for k in K_b:
        row = 0
        for c, y in enumerate(imgs):
            if _popcount(k & y) & 1:
                row |= 1 << c
        if row:
            constraints.append(row)
    coeffs = _nullspace_basis(constraints, q)
    return [_comb(imgs, mask) for mask in coeffs]


def _find_uv_split(U1: list[int], U2: list[int], a: int, b: int, analyses, rng):
    d1 = len(U1)
    d2 = len(U2)
    if d1 == 0 or d2 == 0:
        return None
    an_a = analyses[a]
    an_b = analyses[b]
    ra = []
    rb = []
    for u0 in U1:
        xa = _solve_sym_rhs(an_a, u0)
        xb = _solve_sym_rhs(an_b, u0)
        row_a = 0
        row_b = 0
        for q, v0 in enumerate(U2):
            if _popcount(xa & v0) & 1:
                row_a |= 1 << q
            if _popcount(xb & v0) & 1:
                row_b |= 1 << q
        ra.append(row_a)
        rb.append(row_b)

    if d1 <= 5:
        cands = list(range(1, 1 << d1))
    else:
        cands = [1 << i for i in range(d1)]
        for _ in range(32):
            cands.append(rng.randrange(1, 1 << d1))

    for mask in cands:
        ma = 0
        mb = 0
        t = mask
        while t:
            lsb = t & -t
            idx = lsb.bit_length() - 1
            ma ^= ra[idx]
            mb ^= rb[idx]
            t ^= lsb
        if ma == 0 or mb == 0:
            continue
        beta = _solve_all_ones([ma, mb])
        if beta is not None:
            u = _comb(U1, mask)
            v = _comb(U2, beta)
            if u and v and u != v:
                return u, v
    return None


def _decompose_matrices(
    A_init: list[list[int]],
    M: int,
    init_rebase: bool,
    min_m_first: int,
    high_m_mode: str,
    m2_mode: str,
    rng: random.Random,
):
    A = [list(mat) for mat in A_init]
    cur_inv = [1 << i for i in range(8)]
    lin_orig = [0] * 8
    quad_ops = []

    def rebase_if_better() -> bool:
        nonlocal A, cur_inv, analyses
        new_A, basis_masks, _ = _min_rank_basis(A, M)
        if new_A is None:
            return False
        inv_step = _invert_8x8(basis_masks)
        new_cur_inv = []
        for j in range(8):
            val = 0
            t = cur_inv[j]
            while t:
                lsb = t & -t
                val ^= inv_step[lsb.bit_length() - 1]
                t ^= lsb
            new_cur_inv.append(val)
        A = new_A
        cur_inv = new_cur_inv
        analyses = [_analyze_sym_matrix(A[j], M) for j in range(8)]
        return True

    analyses = [_analyze_sym_matrix(A[j], M) for j in range(8)]
    if init_rebase:
        rebase_if_better()

    def emit_step(u: int, v: int, W_in: list[int], active: list[int]) -> None:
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
            analyses[j] = _analyze_sym_matrix(A[j], M)
        w_cur = 0
        for j in W:
            w_cur |= 1 << j
        W_orig = [j for j in range(8) if _popcount(cur_inv[j] & w_cur) & 1]
        uv_diag = u & v
        for j in W_orig:
            lin_orig[j] ^= uv_diag
        quad_ops.append((u, v, W_orig))

    def try_pair_fallback(a: int, b: int):
        B_ab = _nullspace_basis(analyses[a][1] + analyses[b][1], M)
        if len(B_ab) < 2:
            return None
        sum_ab = [A[a][r] ^ A[b][r] for r in range(M)]
        _, ker_ab, _, _ = _analyze_sym_matrix(sum_ab, M)
        for x in ker_ab:
            u = _mat_vec(A[a], x)
            if not u:
                continue
            for v in B_ab:
                if _popcount(x & v) & 1:
                    return u, v
        return _find_uv_in_subspace(B_ab, [a, b], analyses, rng)

    while True:
        # Phase 1: m >= min_m_first
        while True:
            active = [j for j in range(8) if analyses[j][0] > 0]
            if len(active) < min_m_first:
                break
            step = None
            for m in range(len(active), min_m_first - 1, -1):
                cands = []
                for W in combinations(active, m):
                    ker_vecs = []
                    for j in W:
                        ker_vecs.extend(analyses[j][1])
                    dim_b = M - _gf2_rank(ker_vecs, M)
                    if dim_b >= 2:
                        sum_rk = sum(analyses[j][0] for j in W)
                        cands.append((dim_b, sum_rk, W, ker_vecs))
                if not cands:
                    continue
                if high_m_mode == "balanced":
                    cands.sort(key=lambda item: (-item[0], -item[1]))
                else:
                    cands.sort(key=lambda item: (item[1], item[0]))
                for _, _, W, ker_vecs in cands[:16]:
                    B_W = _nullspace_basis(ker_vecs, M)
                    res = _find_uv_in_subspace(B_W, list(W), analyses, rng, active)
                    if res is not None:
                        step = (res[0], res[1], list(W))
                        break
                if step is not None:
                    break
            if step is None:
                break
            emit_step(step[0], step[1], step[2], active)

        # Phase 2: m = 2 (with optional kernel absorption)
        while True:
            active = [j for j in range(8) if analyses[j][0] > 0]
            if len(active) < 2:
                break

            nullity = [M - analyses[j][0] for j in range(8)]
            pair_dim = [[0] * 8 for _ in range(8)]
            active_pairs = []
            for ia in range(len(active)):
                a = active[ia]
                ka = analyses[a][1]
                for ib in range(ia + 1, len(active)):
                    b = active[ib]
                    dim_ab = M - _gf2_rank(ka + analyses[b][1], M)
                    pair_dim[a][b] = dim_ab
                    pair_dim[b][a] = dim_ab
                    if dim_ab >= 2:
                        active_pairs.append((a, b, dim_ab))
            if not active_pairs:
                break

            step = None

            if m2_mode == "balanced":
                active_pairs.sort(
                    key=lambda item: (-(analyses[item[0]][0] + analyses[item[1]][0]), -item[2])
                )
                for a, b, _ in active_pairs:
                    res = try_pair_fallback(a, b)
                    if res is not None:
                        step = (res[0], res[1], [a, b])
                        break
            else:
                # Optional hammer_first: cash in pairs with existing kernel overlap >= 2
                if m2_mode == "hammer_first":
                    ov_pairs = []
                    for a, b, dim_ab in active_pairs:
                        ov = nullity[a] + nullity[b] - (M - dim_ab)
                        if ov >= 2:
                            ov_pairs.append((-(nullity[a] + nullity[b]), -ov, -dim_ab, a, b))
                    ov_pairs.sort()
                    for _, _, _, a, b in ov_pairs:
                        res = try_pair_fallback(a, b)
                        if res is not None:
                            step = (res[0], res[1], [a, b])
                            break

                # Priority 1: Double-aligned kernel absorption u, v in B_{a,b} cap A[a](K_t)
                if step is None:
                    p1_cands = []
                    for a, b, dim_ab in active_pairs:
                        for x, y in ((a, b), (b, a)):
                            for t in active:
                                if t == a or t == b:
                                    continue
                                dim_xt = pair_dim[x][t]
                                if dim_xt >= 2 and dim_ab - dim_xt >= 2:
                                    p1_cands.append(
                                        (nullity[a] + nullity[b], -nullity[t], -(dim_ab - dim_xt), x, y, t)
                                    )
                    p1_cands.sort()
                    for _, _, _, x, y, t in p1_cands[:12]:
                        U_xt = _aligned_subspace(x, y, t, A, analyses, M)
                        if len(U_xt) >= 2:
                            res = _find_uv_in_subspace(U_xt, [x, y], analyses, rng)
                            if res is not None:
                                step = (res[0], res[1], [x, y])
                                break

                # Priority 2: Split-aligned u in U_{a->t}, v in U_{b->s}
                if step is None:
                    p2_cands = []
                    for a, b, dim_ab in active_pairs:
                        ts_a = [
                            t for t in active
                            if t != a and t != b and pair_dim[a][t] >= 3 and dim_ab - pair_dim[a][t] >= 1
                        ]
                        ts_b = [
                            s for s in active
                            if s != a and s != b and pair_dim[b][s] >= 3 and dim_ab - pair_dim[b][s] >= 1
                        ]
                        if ts_a and ts_b:
                            ts_a.sort(key=lambda t: (-nullity[t], -(dim_ab - pair_dim[a][t])))
                            ts_b.sort(key=lambda s: (-nullity[s], -(dim_ab - pair_dim[b][s])))
                            p2_cands.append(
                                (nullity[a] + nullity[b], -(nullity[ts_a[0]] + nullity[ts_b[0]]), a, b, ts_a[0], ts_b[0])
                            )
                    p2_cands.sort()
                    for _, _, a, b, t, s in p2_cands[:8]:
                        U_at = _aligned_subspace(a, b, t, A, analyses, M)
                        if U_at:
                            U_bs = _aligned_subspace(b, a, s, A, analyses, M)
                            if U_bs:
                                res = _find_uv_split(U_at, U_bs, a, b, analyses, rng)
                                if res is not None:
                                    step = (res[0], res[1], [a, b])
                                    break

                # Priority 3: Single-aligned u in U_{x->t}, v in B_{a,b}
                if step is None:
                    p3_cands = []
                    for a, b, dim_ab in active_pairs:
                        for x, y in ((a, b), (b, a)):
                            for t in active:
                                if t == a or t == b:
                                    continue
                                dim_xt = pair_dim[x][t]
                                if dim_xt >= 3 and dim_ab - dim_xt >= 1:
                                    p3_cands.append(
                                        (nullity[a] + nullity[b], -nullity[t], -(dim_ab - dim_xt), x, y, t)
                                    )
                    p3_cands.sort()
                    for _, _, _, x, y, t in p3_cands[:8]:
                        U_xt = _aligned_subspace(x, y, t, A, analyses, M)
                        if U_xt:
                            B_xy = _nullspace_basis(analyses[x][1] + analyses[y][1], M)
                            res = _find_uv_split(U_xt, B_xy, x, y, analyses, rng)
                            if res is not None:
                                step = (res[0], res[1], [x, y])
                                break

                # Priority 4: Hammer highest-nullity valid pair to grow anchor kernels
                if step is None:
                    active_pairs.sort(
                        key=lambda item: (-(nullity[item[0]] + nullity[item[1]]), -item[2])
                    )
                    for a, b, _ in active_pairs:
                        res = try_pair_fallback(a, b)
                        if res is not None:
                            step = (res[0], res[1], [a, b])
                            break

            if step is None:
                break
            emit_step(step[0], step[1], step[2], active)

        if not rebase_if_better():
            break

    # Phase 3: m = 1 single-matrix Dickson factorization
    for j in range(8):
        mat = A[j]
        while True:
            p = -1
            for i in range(M):
                if mat[i]:
                    p = i
                    break
            if p == -1:
                break
            q = (mat[p] & -mat[p]).bit_length() - 1
            u = mat[p]
            v = mat[q]
            _apply_uv_mat(mat, u, v)
            W_orig = [oj for oj in range(8) if (cur_inv[oj] >> j) & 1]
            uv_diag = u & v
            for oj in W_orig:
                lin_orig[oj] ^= uv_diag
            quad_ops.append((u, v, W_orig))

    return quad_ops, lin_orig


def _pick_subspace(S: int, M: int, forb: list[tuple[int, int]], rng: random.Random) -> list[int]:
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


def _try_projection(tt: list[int], G: list[int], N: int, table: list[int]):
    S = len(tt)
    M = len(G)
    all_ones = (1 << N) - 1
    g_tt = []
    for mask in G:
        val = 0
        t = mask
        while t:
            lsb = t & -t
            val ^= tt[lsb.bit_length() - 1]
            t ^= lsb
        g_tt.append(val)

    pivots = [0] * N
    combos = [0] * N
    terms = []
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
        return False

    add_term(all_ones, (-1, -1))
    for i in range(S):
        add_term(tt[i], (-1, i))
    for a in range(M):
        ga = g_tt[a]
        for b in range(a + 1, M):
            add_term(ga & g_tt[b], (a, b))
            if dim == N:
                break
        if dim == N:
            break

    if dim < N:
        return None

    A = []
    lin_S = [0] * 8
    const = [0] * 8
    for bit in range(8):
        v = 0
        for x in range(N):
            if (table[x] >> bit) & 1:
                v |= 1 << x
        mask = 0
        while v:
            p = v.bit_length() - 1
            v ^= pivots[p]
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
        lin_S[bit] = lm
        const[bit] = cb
    return A, lin_S, const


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


def _build_dickson(n: int, table: list[int]) -> ReversibleCircuit:
    N = 1 << n
    all_ones = (1 << N) - 1
    rng = random.Random(42)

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
    while dim < N:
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

    S = len(tt)
    forb = []
    for idx, (a_mask, _, b_mask, _) in enumerate(build_ops):
        ek = 1 << (n + idx)
        forb.append((a_mask, b_mask))
        forb.append((a_mask, ek))
        forb.append((b_mask, ek))

    M_min = 2
    while 1 + S + M_min * (M_min - 1) // 2 < N:
        M_min += 1
    if M_min > S:
        M_min = S

    n_proj = 4 if n == 6 else (3 if n == 10 else 1)
    projections = []
    for M_try in range(M_min, S + 1):
        if M_try == S:
            G = [1 << i for i in range(S)]
            res = _try_projection(tt, G, N, table)
            if res is not None:
                projections.append((M_try, G, res[0], res[1], res[2]))
            break
        max_attempts = n_proj + 3
        for _ in range(max_attempts):
            G = _pick_subspace(S, M_try, forb, rng)
            res = _try_projection(tt, G, N, table)
            if res is not None:
                projections.append((M_try, G, res[0], res[1], res[2]))
                if len(projections) >= n_proj:
                    break
        if projections:
            break

    if n == 6:
        strategies = [
            (True, 3, "balanced", "absorb_first"),
            (True, 3, "balanced", "hammer_first"),
            (True, 4, "balanced", "absorb_first"),
            (False, 3, "balanced", "absorb_first"),
            (True, 3, "unbalanced", "absorb_first"),
            (True, 3, "balanced", "balanced"),
        ]
        eval_projs = projections
    elif n == 10:
        strategies = [
            (True, 3, "balanced", "absorb_first"),
            (True, 3, "balanced", "hammer_first"),
            (True, 4, "balanced", "absorb_first"),
            (False, 3, "balanced", "absorb_first"),
            (True, 3, "unbalanced", "absorb_first"),
            (True, 3, "balanced", "balanced"),
        ]
        best_proj = min(projections, key=lambda pr: _min_rank_basis(pr[2], pr[0])[2])
        eval_projs = [best_proj]
    else:
        strategies = [(True, 3, "balanced", "absorb_first")]
        eval_projs = [projections[0]]

    best_sol = None
    best_len = 10**9
    for proj_idx, (M, G, A, lin_S, const) in enumerate(eval_projs):
        for s_idx, (init_rb, min_m, hm_mode, m2_mode) in enumerate(strategies):
            s_rng = random.Random(1000 + proj_idx * 37 + s_idx)
            q_ops, lin_M = _decompose_matrices(A, M, init_rb, min_m, hm_mode, m2_mode, s_rng)
            if len(q_ops) < best_len:
                best_len = len(q_ops)
                best_sol = (G, lin_S, const, q_ops, lin_M)

    G, lin_S, const, quad_ops, lin_M = best_sol

    n_qubits = S + 8
    c = ReversibleCircuit(n_qubits)
    out = list(range(n, n + 8))
    f_q = list(range(n)) + list(range(n + 8, S + 8))

    for idx, (a_mask, a_const, b_mask, b_const) in enumerate(build_ops):
        st = _prepare_pair(c, f_q, a_mask, a_const, b_mask, b_const)
        c.and_compute(st[0], st[1], f_q[n + idx])
        _unprepare_pair(c, *st)

    for u_M, v_M, W in quad_ops:
        u_S = _comb(G, u_M)
        v_S = _comb(G, v_M)
        st = _prepare_pair(c, f_q, u_S, 0, v_S, 0)
        if len(W) == 1:
            c.ccx(st[0], st[1], out[W[0]])
        else:
            t0 = out[W[0]]
            for j in W[1:]:
                c.cx(t0, out[j])
            c.ccx(st[0], st[1], t0)
            for j in W[1:]:
                c.cx(t0, out[j])
        _unprepare_pair(c, *st)

    for j in range(8):
        if const[j]:
            c.x(out[j])
        lm = lin_S[j] ^ _comb(G, lin_M[j])
        t = lm
        while t:
            lsb = t & -t
            c.cx(f_q[lsb.bit_length() - 1], out[j])
            t ^= lsb

    for idx in range(len(build_ops) - 1, -1, -1):
        a_mask, a_const, b_mask, b_const = build_ops[idx]
        st = _prepare_pair(c, f_q, a_mask, a_const, b_mask, b_const)
        c.and_uncompute(st[0], st[1], f_q[n + idx])
        _unprepare_pair(c, *st)

    return c


def build(n: int) -> ReversibleCircuit:
    table = DATA[: 1 << n]
    if len(table) < (1 << n):
        table = table + [0] * ((1 << n) - len(table))
    if n <= 5:
        return _build_anf(n, table)
    return _build_dickson(n, table)
