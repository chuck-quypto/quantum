"""QROM via multi-batch temp-output recycling, output-bootstrapped quadratic spanning basis, deep null-shift rank reduction, and kernel-aligned coset-pumped simultaneous Dickson factorization."""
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


def _find_uv_split(U1: list[int], U2: list[int], a: int, b: int, analyses, rng: random.Random):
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
            # Try double-matched pair inside W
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

            # Try kernel absorption into an outside healthy matrix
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

        if m2_mode == "balanced" and must_include is None:
            active_pairs.sort(key=lambda item: (-(analyses[item[0]][0] + analyses[item[1]][0]), -item[2]))
            for a, b, _ in active_pairs:
                res = try_pair_matched_or_fallback(a, b, forbidden_ker, active)
                if res is not None:
                    return res[0], res[1], [a, b]
            return None

        # Priority 0A: Double-matched Ker(A_a + A_b)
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

        # Optional hammer_first: cash in pairs with existing kernel overlap >= 2
        if m2_mode == "hammer_first" and must_include is None:
            ov_pairs = []
            for a, b, dim_ab in active_pairs:
                ov = nullity[a] + nullity[b] - (M_ext - dim_ab)
                if ov >= 2:
                    ov_pairs.append((-(nullity[a] + nullity[b]), -ov, -dim_ab, a, b))
            ov_pairs.sort()
            for _, _, _, a, b in ov_pairs:
                res = try_pair_matched_or_fallback(a, b, forbidden_ker, active)
                if res is not None:
                    return res[0], res[1], [a, b]

        # Priority 0B: Double-both absorption u, v in A_a(K_t) cap A_b(K_t)
        p0b_cands = []
        for a, b, dim_ab in active_pairs:
            ov_ab = nullity[a] + nullity[b] - (M_ext - dim_ab)
            rhs_ab = M_ext - ov_ab + 2
            for t in active:
                if t == a or t == b:
                    continue
                dim_at = pair_dim[a][t]
                dim_bt = pair_dim[b][t]
                img_a_est = (M_ext - dim_at) - nullity[a]
                img_b_est = (M_ext - dim_bt) - nullity[b]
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

        # Priority 0C: Double-split absorption u, v in A_a(K_t) cap A_b(K_s) (t != s)
        if len(active) >= 4:
            p0c_cands = []
            for a, b, dim_ab in active_pairs:
                ov_ab = nullity[a] + nullity[b] - (M_ext - dim_ab)
                rhs_ab = M_ext - ov_ab + 2
                best_ts = None
                for t in active:
                    if t == a or t == b or analyses[t][0] < 4 or pair_dim[a][t] < 2:
                        continue
                    img_a_est = (M_ext - pair_dim[a][t]) - nullity[a]
                    if img_a_est < 2:
                        continue
                    for s in active:
                        if s == a or s == b or s == t or analyses[s][0] < 4 or pair_dim[b][s] < 2:
                            continue
                        img_b_est = (M_ext - pair_dim[b][s]) - nullity[b]
                        if img_a_est + img_b_est >= rhs_ab:
                            cand = (-(img_a_est + img_b_est), nullity[a] + nullity[b], a, b, t, s)
                            if best_ts is None or cand < best_ts:
                                best_ts = cand
                if best_ts is not None:
                    p0c_cands.append(best_ts)
            p0c_cands.sort()
            for _, _, a, b, t, s in p0c_cands[:10]:
                Ua = _image_basis(A[a], analyses[t][1], M_ext, forbidden_ker)
                if len(Ua) >= 2:
                    Ub = _image_basis(A[b], analyses[s][1], M_ext, forbidden_ker)
                    if len(Ub) >= 2:
                        W_ab = _intersect_subspaces(Ua, Ub, M_ext)
                        if len(W_ab) >= 2:
                            res = find_uv_pumped(W_ab, [a, b], active)
                            if res is not None:
                                return res[0], res[1], [a, b]

        # In anchor_cascade mode, if no healthy anchor has nullity >= M_ext // 2 yet, build one first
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

        # Priority 1: Double-aligned kernel absorption u, v in B_{a,b} cap A_x(K_t)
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

        # Priority 2: Split-aligned u in U_{a->t}, v in U_{b->s}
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
                ts_a.sort(key=lambda t: (1 if analyses[t][0] <= 2 else 0, -nullity[t], -(dim_ab - pair_dim[a][t])))
                ts_b.sort(key=lambda s: (1 if analyses[s][0] <= 2 else 0, -nullity[s], -(dim_ab - pair_dim[b][s])))
                p2_cands.append(
                    (nullity[a] + nullity[b], -(nullity[ts_a[0]] + nullity[ts_b[0]]), a, b, ts_a[0], ts_b[0])
                )
        p2_cands.sort()
        for _, _, a, b, t, s in p2_cands[:8]:
            U_at = _image_basis(A[a], analyses[t][1], M_ext, analyses[b][1] + forbidden_ker)
            if U_at:
                U_bs = _image_basis(A[b], analyses[s][1], M_ext, analyses[a][1] + forbidden_ker)
                if U_bs:
                    res = _find_uv_split(U_at, U_bs, a, b, analyses, rng)
                    if res is not None:
                        return res[0], res[1], [a, b]

        # Priority 2B: Anchor-pair sum absorption A_a(K_t1 + K_t2) cap A_b(K_t1 + K_t2)
        if len(active) >= 4 and m2_mode in ("anchor_cascade", "absorb_first"):
            healthy = [t for t in active if analyses[t][0] >= 4]
            if len(healthy) >= 2:
                healthy.sort(key=lambda t: -nullity[t])
                t1, t2 = healthy[0], healthy[1]
                L_vecs = analyses[t1][1] + analyses[t2][1]
                dim_L = _gf2_rank(L_vecs, M_ext)
                if 2 * dim_L >= M_ext + 4 and dim_L <= M_ext - 6:
                    p0d_pairs = [
                        (nullity[a] + nullity[b], -dim_ab, a, b)
                        for a, b, dim_ab in active_pairs
                        if a != t1 and a != t2 and b != t1 and b != t2
                    ]
                    p0d_pairs.sort()
                    for _, _, a, b in p0d_pairs[:4]:
                        Ua = _image_basis(A[a], L_vecs, M_ext, forbidden_ker)
                        if len(Ua) >= 2:
                            Ub = _image_basis(A[b], L_vecs, M_ext, forbidden_ker)
                            if len(Ub) >= 2:
                                W_ab = _intersect_subspaces(Ua, Ub, M_ext)
                                if len(W_ab) >= 2:
                                    res = find_uv_pumped(W_ab, [a, b], active)
                                    if res is not None:
                                        return res[0], res[1], [a, b]

        # Priority 3: Hybrid matched u in A_x(Ker(A_x+A_y)), v in U_{x->t} OR single-aligned u in U_{x->t}, v in B_{x,y}
        p3_cands = []
        for a, b, dim_ab in active_pairs:
            for x, y in ((a, b), (b, a)):
                for t in active:
                    if t == a or t == b:
                        continue
                    dim_xt = pair_dim[x][t]
                    if dim_xt >= 3 and dim_ab - dim_xt >= 1:
                        dead_pen = 1 if analyses[t][0] <= 2 else 0
                        p3_cands.append((dead_pen, nullity[a] + nullity[b], -nullity[t], -(dim_ab - dim_xt), x, y, t))
        p3_cands.sort()
        for _, _, _, _, x, y, t in p3_cands[:8]:
            U_xt = _image_basis(A[x], analyses[t][1], M_ext, analyses[y][1] + forbidden_ker)
            if U_xt:
                lo, hi = (x, y) if x < y else (y, x)
                an_xy = P_an[lo][hi]
                if an_xy is not None:
                    for kx in an_xy[1]:
                        u = _mat_vec(A[x], kx)
                        if not u:
                            continue
                        if forbidden_ker and any(_popcount(u & fk) & 1 for fk in forbidden_ker):
                            continue
                        for v in U_xt:
                            if _popcount(kx & v) & 1:
                                return u, v, [x, y]
                B_xy = _nullspace_basis(analyses[x][1] + analyses[y][1] + forbidden_ker, M_ext)
                res = _find_uv_split(U_xt, B_xy, x, y, analyses, rng)
                if res is not None:
                    return res[0], res[1], [x, y]

        # Priority 4: Pair fallback (with Ker(A_a+A_b) + coset pumping)
        if must_include is not None:
            active_pairs.sort(key=lambda item: (-item[2], analyses[item[0]][0] + analyses[item[1]][0]))
        else:
            active_pairs.sort(key=lambda item: (-(nullity[item[0]] + nullity[item[1]]), -item[2]))
        for a, b, _ in active_pairs:
            res = try_pair_matched_or_fallback(a, b, forbidden_ker, active)
            if res is not None:
                return res[0], res[1], [a, b]
        return None

    # Bootstrapped stages 0 .. locked_k - 1
    for stage in range(locked_k):
        forbidden_ker = [1 << (M_base + r) for r in range(stage, locked_k)]
        steps_since_rb = 0
        while analyses[stage][0] > 0:
            active = [j for j in range(n_out) if analyses[j][0] > 0]
            step = None

            # Phase 1 subsets containing `stage`
            if len(active) >= min_m_first:
                others = [j for j in active if j != stage]
                for m in range(len(active), min_m_first - 1, -1):
                    cands = []
                    for sub in combinations(others, m - 1):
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

            # Unlocked stage option: allow high-m steps on other matrices or K_stage absorption
            if step is None and unlock_stage and len(active) >= 3:
                others = [j for j in active if j != stage]
                if len(others) >= min_m_first:
                    for m in range(len(others), min_m_first - 1, -1):
                        cands = []
                        for W in combinations(others, m):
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

                # When K_stage is a large healthy anchor, let other pairs absorb K_stage
                if step is None and analyses[stage][0] >= 4 and (M_base - analyses[stage][0]) >= (M_base // 2 + 1):
                    k_stage = analyses[stage][1]
                    cand_pairs = []
                    for ia in range(len(others)):
                        a = others[ia]
                        for ib in range(ia + 1, len(others)):
                            b = others[ib]
                            dim_ab = M_ext - _gf2_rank(analyses[a][1] + analyses[b][1] + forbidden_ker, M_ext)
                            if dim_ab >= 2:
                                cand_pairs.append((-(analyses[a][0] + analyses[b][0]), -dim_ab, a, b))
                    cand_pairs.sort()
                    for _, _, a, b in cand_pairs[:6]:
                        Ua = _image_basis(A[a], k_stage, M_ext, forbidden_ker)
                        if len(Ua) >= 2:
                            Ub = _image_basis(A[b], k_stage, M_ext, forbidden_ker)
                            if len(Ub) >= 2:
                                W_ab = _intersect_subspaces(Ua, Ub, M_ext)
                                if len(W_ab) >= 2:
                                    res = find_uv_pumped(W_ab, [a, b], active)
                                    if res is not None:
                                        step = (res[0], res[1], [a, b])
                                        break

            # Phase 2 pairs containing `stage`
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

            # Single-matrix step on A[stage] (pumped if possible)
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
                u = mat[p]
                v = mat[q]
                emit_step(u, v, [stage], active, stage)

    # Final stage (stage == locked_k): all coordinates unlocked
    in_final_stage = True
    if use_coset_pump:
        extra_mats[:] = _collect_extra_combos(A, analyses, M_ext, max_keep=8)
    steps_since_rb = 0
    while True:
        # Phase 1: m >= min_m_first
        while True:
            active = [j for j in range(n_out) if analyses[j][0] > 0]
            if len(active) < min_m_first:
                break
            step = None
            for m in range(len(active), min_m_first - 1, -1):
                cands = []
                for W in combinations(active, m):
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

        # Phase 2: m = 2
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

    # Phase 3: m = 1 single-matrix Dickson factorization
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
    max_bits: int = 11,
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
    masks = list(chosen)
    piv = [0] * width
    for v in masks:
        t = v
        while t:
            p = t.bit_length() - 1
            b = piv[p]
            if b:
                t ^= b
            else:
                piv[p] = t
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


def _emit_circuit_2batch(n: int, sol) -> ReversibleCircuit:
    B, r, build_ops, b1_pack, b2_pack, full_out_masks = sol
    n_qubits = n + 8 + B
    c = ReversibleCircuit(n_qubits)
    out = list(range(n, n + 8))
    anc = list(range(n + 8, n + 8 + B))
    f_q1 = list(range(n)) + anc + out[:r]

    for idx, (a_mask, a_const, b_mask, b_const) in enumerate(build_ops):
        st = _prepare_pair(c, f_q1, a_mask, a_const, b_mask, b_const)
        c.and_compute(st[0], st[1], f_q1[n + idx])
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

    emit_batch(f_q1, out[r:], b1_pack)

    for idx in range(B + r - 1, B - 1, -1):
        a_mask, a_const, b_mask, b_const = build_ops[idx]
        st = _prepare_pair(c, f_q1, a_mask, a_const, b_mask, b_const)
        c.and_uncompute(st[0], st[1], f_q1[n + idx])
        _unprepare_pair(c, *st)

    if r > 0:
        f_q2 = list(range(n)) + anc + out[r:]
        emit_batch(f_q2, out[:r], b2_pack)

    if full_out_masks is not None:
        _emit_out_unmix(c, out, full_out_masks)

    for idx in range(B - 1, -1, -1):
        a_mask, a_const, b_mask, b_const = build_ops[idx]
        st = _prepare_pair(c, f_q1, a_mask, a_const, b_mask, b_const)
        c.and_uncompute(st[0], st[1], f_q1[n + idx])
        _unprepare_pair(c, *st)

    return c


def _eval_k0_sub(
    tt: list[int],
    forb: list[tuple[int, int]],
    N: int,
    target_tts: list[int],
    strategies,
    n_proj: int,
    shift_bits: int,
    rng: random.Random,
    eval_all_projs: bool = False,
    try_sub_m: bool = False,
):
    S = len(tt)
    n_out = len(target_tts)
    M_min = 2
    while 1 + S + M_min * (M_min - 1) // 2 < N:
        M_min += 1
    if M_min > S:
        M_min = S

    projections = []
    if try_sub_m and n_out == 1 and M_min > 3:
        M_sub = M_min - 1
        for _ in range(18):
            G = _pick_subspace(S, M_sub, forb, rng)
            res = _try_projection_targets(tt, G, N, target_tts, require_full=False)
            if res is not None:
                A, lin_S, const, null_rels = res
                _optimize_null_shifts(A, lin_S, const, null_rels, M_sub, max_bits=shift_bits, early_rk=4)
                projections.append((M_sub, G, A, lin_S, const))
                if len(projections) >= 4:
                    break

    for M_try in range(M_min, S + 1):
        if M_try == S:
            G = [1 << i for i in range(S)]
            res = _try_projection_targets(tt, G, N, target_tts, require_full=(n_out > 1))
            if res is not None:
                A, lin_S, const, null_rels = res
                erk = 4 if (n_out == 1 and N == 64) else None
                _optimize_null_shifts(A, lin_S, const, null_rels, M_try, max_bits=shift_bits, early_rk=erk)
                projections.append((M_try, G, A, lin_S, const))
            break
        max_attempts = n_proj + 4
        got_this_m = 0
        for _ in range(max_attempts):
            G = _pick_subspace(S, M_try, forb, rng)
            res = _try_projection_targets(tt, G, N, target_tts, require_full=(n_out > 1))
            if res is not None:
                A, lin_S, const, null_rels = res
                erk = 4 if (n_out == 1 and N == 64) else None
                _optimize_null_shifts(A, lin_S, const, null_rels, M_try, max_bits=shift_bits, early_rk=erk)
                projections.append((M_try, G, A, lin_S, const))
                got_this_m += 1
                if got_this_m >= n_proj:
                    break
        if got_this_m > 0:
            break

    if not projections:
        return None

    if eval_all_projs:
        eval_projs = projections
    else:
        best_proj = min(projections, key=lambda pr: _min_rank_basis_locked(pr[2], pr[0], 0)[2])
        eval_projs = [best_proj]

    best_q = 10**9
    best_pack = None
    for proj_idx, (M, G, A, lin_S, const) in enumerate(eval_projs):
        if n_out == 1:
            s_rng = random.Random(1000 + proj_idx * 37)
            s_ops, lin_M = _decompose_matrices(
                A, M, 0, M, False, 3, "balanced", "absorb_first", False, "rank", 0, False, s_rng
            )
            total_q = len(s_ops[0])
            if total_q < best_q:
                best_q = total_q
                best_pack = (0, G, lin_S, const, s_ops, lin_M)
            continue
        for s_idx, (init_rb, min_m, hm_mode, m2_mode, use_cp, p_mode, rb_per, ul_st) in enumerate(strategies):
            s_rng = random.Random(1000 + proj_idx * 37 + s_idx)
            s_ops, lin_M = _decompose_matrices(
                A, M, 0, M, init_rb, min_m, hm_mode, m2_mode, use_cp, p_mode, rb_per, ul_st, s_rng
            )
            total_q = len(s_ops[0])
            if total_q < best_q:
                best_q = total_q
                best_pack = (0, G, lin_S, const, s_ops, lin_M)
    return best_q, best_pack


def _eval_k1_sub(
    tt: list[int],
    forb: list[tuple[int, int]],
    pivots: list[int],
    N: int,
    target_tts: list[int],
    strategies,
    n_proj: int,
    shift_bits: int,
    rng: random.Random,
    eval_all_projs: bool = False,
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

    cand_m0 = valid_m0[:8]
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

            # Screen m0 quickly on single matrix A0 first
            screened = []
            for m0 in cand_m0:
                E0_tt = _comb(target_tts, m0)
                res0 = _try_projection_targets(tt, G_0, N, [E0_tt], require_full=False)
                if res0 is None:
                    continue
                A0_l, lin0_l, c0_l, nr0 = res0
                _optimize_null_shifts(A0_l, lin0_l, c0_l, nr0, M_base, max_bits=min(12, shift_bits + 1))
                rk0 = _gf2_rank(A0_l[0], M_base)
                screened.append((rk0, m0, E0_tt, A0_l, lin0_l, c0_l))
                if rk0 <= early_rk0:
                    break
            if not screened:
                continue
            screened.sort(key=lambda item: item[0])

            best_m0_pack = None
            best_m0_rk = 10**9
            for rk0, m0, E0_tt, A0_l, lin0_l, c0_l in screened[:2]:
                sub_masks = _complete_basis_masks([m0], n_out)
                E_rest_tt = [_comb(target_tts, sm) for sm in sub_masks[1:]]
                res1 = _try_projection_targets(tt + [E0_tt], G_1, N, E_rest_tt, require_full=True)
                if res1 is None:
                    continue
                A1_l, lin1_l, c1_l, nr1 = res1
                _optimize_null_shifts(A1_l, lin1_l, c1_l, nr1, M_base, max_bits=shift_bits)

                A_ext = [_embed_mat(A0_l[0], idx_map_0, M_ext)] + [
                    _embed_mat(mat, idx_map_1, M_ext) for mat in A1_l
                ]
                lin_S_ext = lin0_l + lin1_l
                const_ext = c0_l + c1_l
                rk_sum = rk0 + _min_rank_basis_locked(A_ext, M_ext, 1)[2]
                if rk_sum < best_m0_rk:
                    best_m0_rk = rk_sum
                    best_m0_pack = (M_base, M_ext, G_ext, A_ext, lin_S_ext, const_ext, sub_masks, rk_sum)
            if best_m0_pack is not None:
                candidates.append(best_m0_pack)
                if len(candidates) >= n_proj:
                    break
        if candidates:
            break

    if not candidates:
        return None

    eval_projs = candidates if eval_all_projs else [min(candidates, key=lambda item: item[7])]
    best_q = 10**9
    best_res = None
    for proj_idx, (M_base, M_ext, G_ext, A_ext, lin_S_ext, const_ext, sub_masks, _) in enumerate(eval_projs):
        for s_idx, (init_rb, min_m, hm_mode, m2_mode, use_cp, p_mode, rb_per, ul_st) in enumerate(strategies):
            s_rng = random.Random(2000 + proj_idx * 37 + s_idx)
            s_ops, lin_M = _decompose_matrices(
                A_ext, M_ext, 1, M_base, init_rb, min_m, hm_mode, m2_mode, use_cp, p_mode, rb_per, ul_st, s_rng
            )
            total_q = sum(len(ops) for ops in s_ops)
            if total_q < best_q:
                best_q = total_q
                best_res = (total_q, (1, G_ext, lin_S_ext, const_ext, s_ops, lin_M), sub_masks)
    return best_res


def _eval_n6(D_tt: list[int]) -> ReversibleCircuit:
    n = 6
    N = 64
    strategies = [
        (True, 3, "balanced", "absorb_first", True, "gap", 4, True),
        (True, 3, "balanced", "anchor_cascade", True, "gap", 4, True),
        (True, 3, "balanced", "hammer_first", True, "rank", 4, True),
        (True, 3, "balanced", "absorb_first", True, "rank", 2, False),
        (True, 4, "balanced", "absorb_first", True, "gap", 3, True),
        (True, 3, "unbalanced", "anchor_cascade", True, "rank", 4, True),
    ]

    best_score = 10**18
    best_sol = None

    # Gather up to 3 valid S=11 k=2 seeds (shared across r = 0, 1, 2, 3, 4)
    S1 = 11
    M_base = 11
    M_ext = 13
    idx_map_0 = list(range(11))
    idx_map_1 = list(range(10)) + [11]
    idx_map_2 = list(range(9)) + [11, 12]

    seed_packs = []
    for seed in range(1, 140):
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
        _optimize_null_shifts(A0_l, lin0_l, c0_l, nr0, M_base, max_bits=10)

        found_m1 = None
        for m1 in valid_m1[:6]:
            E1_tt = _comb(D_tt, m1)
            res1 = _try_projection_targets(tt11 + [E0_tt], G_1, N, [E1_tt], require_full=False)
            if res1 is None:
                continue
            A1_l, lin1_l, c1_l, nr1 = res1
            _optimize_null_shifts(A1_l, lin1_l, c1_l, nr1, M_base, max_bits=10)

            all_masks = _complete_basis_masks([m0, m1], 8)
            E_rest_tt = [_comb(D_tt, m) for m in all_masks[2:]]
            res2 = _try_projection_targets(tt11 + [E0_tt, E1_tt], G_2, N, E_rest_tt, require_full=True)
            if res2 is None:
                continue
            A2_l, lin2_l, c2_l, nr2 = res2
            _optimize_null_shifts(A2_l, lin2_l, c2_l, nr2, M_base, max_bits=10)

            found_m1 = (
                tt11, build_ops, G_ext, all_masks,
                _embed_mat(A0_l[0], idx_map_0, M_ext), lin0_l[0], c0_l[0],
                _embed_mat(A1_l[0], idx_map_1, M_ext), lin1_l[0], c1_l[0],
                [_embed_mat(mat, idx_map_2, M_ext) for mat in A2_l], lin2_l, c2_l,
            )
            break

        if found_m1 is not None:
            seed_packs.append(found_m1)
            if len(seed_packs) >= 3:
                break

    for sp_idx, sp in enumerate(seed_packs):
        (
            tt11, build_ops, G_ext1, all_masks,
            A0_e, lin0, c0, A1_e, lin1, c1, A2_es, lin2s, c2s,
        ) = sp
        for r in (0, 1, 2, 3, 4):
            B = 5 - r
            Q = n + 8 + B
            m1_cnt = 8 - r
            masks_b1 = all_masks[:m1_cnt]
            masks_b2 = all_masks[m1_cnt:]

            A_ext1 = [A0_e, A1_e] + A2_es[:m1_cnt - 2]
            lin_S1 = [lin0, lin1] + lin2s[:m1_cnt - 2]
            const1 = [c0, c1] + c2s[:m1_cnt - 2]

            best_q1 = 10**9
            best_b1_pack = None
            for s_idx, (init_rb, min_m, hm_mode, m2_mode, use_cp, p_mode, rb_per, ul_st) in enumerate(strategies):
                s_rng = random.Random(3000 + sp_idx * 97 + r * 19 + s_idx)
                s_ops1, lin_M1 = _decompose_matrices(
                    A_ext1, M_ext, 2, M_base, init_rb, min_m, hm_mode, m2_mode, use_cp, p_mode, rb_per, ul_st, s_rng
                )
                q1 = sum(len(ops) for ops in s_ops1)
                if q1 < best_q1:
                    best_q1 = q1
                    best_b1_pack = (2, G_ext1, lin_S1, const1, s_ops1, lin_M1)

            if r == 0:
                sc = (5 + best_q1) * Q
                if sc < best_score:
                    best_score = sc
                    best_sol = (5, 0, build_ops, best_b1_pack, None, all_masks)
                continue

            # Batch 2: live basis = x[0..5] + anc[0..B-1] + out[r..7]
            E_b1_tt = [_comb(D_tt, m) for m in masks_b1]
            tt2 = tt11[:n + B] + E_b1_tt
            forb2 = _make_forb(n, build_ops[:B])
            target_tts2 = [_comb(D_tt, m) for m in masks_b2]
            b2_rng = random.Random(4000 + sp_idx * 97 + r * 19)

            b2_res = None
            actual_masks_b2 = masks_b2
            if r <= 3:
                b2_res = _eval_k0_sub(
                    tt2, forb2, N, target_tts2, strategies,
                    n_proj=3, shift_bits=11, rng=b2_rng,
                    eval_all_projs=True, try_sub_m=(r == 1),
                )
            else:
                piv2, dim2 = _span_pivots(tt2, N)
                if dim2 == N:
                    b2_res = _eval_k0_sub(
                        tt2, forb2, N, target_tts2, strategies,
                        n_proj=3, shift_bits=10, rng=b2_rng, eval_all_projs=True,
                    )
                else:
                    k1_res = _eval_k1_sub(
                        tt2, forb2, piv2, N, target_tts2, strategies,
                        n_proj=3, shift_bits=10, rng=b2_rng, eval_all_projs=True,
                    )
                    if k1_res is not None:
                        q2, b2_pack, sub_m2 = k1_res
                        b2_res = (q2, b2_pack)
                        actual_masks_b2 = [_comb(masks_b2, sm) for sm in sub_m2]

            if b2_res is None:
                continue
            q2, b2_pack = b2_res
            sc = (5 + best_q1 + q2) * Q
            if sc < best_score:
                best_score = sc
                best_sol = (B, r, build_ops, best_b1_pack, b2_pack, actual_masks_b2 + masks_b1)

    # Fallbacks: r=0 with S=12 (k=1) and S=13 (k=0)
    rng = random.Random(42)
    tt12, ops12, piv12, dim12 = _build_basis_steps(n, 12, rng)
    r1 = _eval_k1_sub(
        tt12, _make_forb(n, ops12), piv12, N, D_tt, strategies,
        n_proj=3, shift_bits=10, rng=rng, eval_all_projs=True,
    )
    if r1 is not None:
        q1, pack1, out_m = r1
        sc = (len(ops12) + q1) * (n + 8 + len(ops12))
        if sc < best_score:
            best_score = sc
            best_sol = (len(ops12), 0, ops12, pack1, None, out_m)

    tt13, ops13, _, _ = _build_basis_steps(n, None, rng, init_state=(tt12, ops12, piv12, dim12))
    r0 = _eval_k0_sub(
        tt13, _make_forb(n, ops13), N, D_tt, strategies,
        n_proj=3, shift_bits=10, rng=rng, eval_all_projs=True,
    )
    if r0 is not None:
        q0, pack0 = r0
        sc = (len(ops13) + q0) * (n + 8 + len(ops13))
        if sc < best_score:
            best_score = sc
            best_sol = (len(ops13), 0, ops13, pack0, None, None)

    return _emit_circuit_2batch(n, best_sol)


def _eval_n10(D_tt: list[int]) -> ReversibleCircuit:
    n = 10
    N = 1024
    strategies_8 = [
        (True, 3, "balanced", "absorb_first", True, "gap", 4, True),
        (True, 3, "balanced", "anchor_cascade", True, "gap", 4, True),
        (True, 3, "unbalanced", "anchor_cascade", True, "rank", 4, True),
        (True, 3, "balanced", "hammer_first", True, "rank", 6, True),
        (True, 3, "balanced", "absorb_first", True, "rank", 4, False),
        (True, 4, "balanced", "absorb_first", True, "gap", 3, True),
    ]
    strategies_sub = [
        (True, 3, "balanced", "absorb_first", True, "gap", 4, True),
        (True, 3, "balanced", "anchor_cascade", True, "gap", 4, True),
        (True, 3, "balanced", "hammer_first", True, "rank", 4, True),
        (True, 3, "balanced", "absorb_first", True, "rank", 4, False),
        (True, 3, "unbalanced", "absorb_first", True, "gap", 3, True),
    ]
    strategies_k0 = [
        (True, 3, "balanced", "absorb_first", True, "gap", 4, False),
        (True, 3, "balanced", "anchor_cascade", True, "gap", 4, False),
        (True, 3, "balanced", "hammer_first", True, "rank", 6, False),
        (True, 3, "unbalanced", "anchor_cascade", True, "rank", 4, False),
    ]

    best_score = 10**18
    best_sol = None

    # Find up to 2 valid S=47 bases with non-empty valid_m0
    bases_47 = []
    for seed in (42, 137, 271, 503):
        b_rng = random.Random(seed)
        tt47, ops47, piv47, dim47 = _build_basis_steps(n, 47, b_rng)
        valid_m0 = _find_in_span_masks(D_tt, piv47)
        if valid_m0:
            bases_47.append((seed, b_rng, tt47, ops47, piv47, dim47, valid_m0))
            if len(bases_47) >= 2:
                break

    # 1. Evaluate r = 0, k = 1 (Q = 55) on first valid S=47 basis
    if bases_47:
        seed0, rng0, tt47, ops47, piv47, dim47, _ = bases_47[0]
        r1 = _eval_k1_sub(
            tt47, _make_forb(n, ops47), piv47, N, D_tt, strategies_8,
            n_proj=2, shift_bits=12, rng=random.Random(seed0 + 100), eval_all_projs=False,
        )
        if r1 is not None:
            q1, pack1, out_m = r1
            sc = (len(ops47) + q1) * (n + 8 + len(ops47))
            if sc < best_score:
                best_score = sc
                best_sol = (len(ops47), 0, ops47, pack1, None, out_m)

    # 2. Evaluate 2-batch temp-output recycling: r = 4 (4+4, Q = 51) on up to 2 bases, and r = 3 (5+3, Q = 52) on base 0
    for b_idx, (seed, _, tt47, ops47, piv47, _, valid_m0) in enumerate(bases_47):
        r_list = (4, 3) if b_idx == 0 else (4,)
        for r in r_list:
            B = 37 - r
            Q = n + 8 + B
            m1_cnt = 8 - r
            sub_rng = random.Random(seed * 31 + r * 7)

            # Pick m0 from valid_m0 and split masks into Batch 1 (m1_cnt) and Batch 2 (r)
            m0 = valid_m0[0]
            all_masks = _complete_basis_masks([m0], 8)
            masks_b1 = all_masks[:m1_cnt]
            masks_b2 = all_masks[m1_cnt:]
            target_tts1 = [_comb(D_tt, m) for m in masks_b1]

            b1_res = _eval_k1_sub(
                tt47, _make_forb(n, ops47), piv47, N, target_tts1, strategies_sub,
                n_proj=2, shift_bits=12, rng=sub_rng, eval_all_projs=False,
            )
            if b1_res is None:
                continue
            q1, b1_pack, sub_m1 = b1_res
            actual_masks_b1 = [_comb(masks_b1, sm) for sm in sub_m1]

            # Batch 2: live basis = x[0..9] + anc[0..B-1] + out[r..7]
            E_b1_tt = [_comb(D_tt, m) for m in actual_masks_b1]
            tt2 = tt47[:n + B] + E_b1_tt
            forb2 = _make_forb(n, ops47[:B])
            target_tts2 = [_comb(D_tt, m) for m in masks_b2]

            b2_res = _eval_k0_sub(
                tt2, forb2, N, target_tts2, strategies_sub,
                n_proj=2, shift_bits=12, rng=sub_rng, eval_all_projs=False,
            )
            if b2_res is None:
                continue
            q2, b2_pack = b2_res
            sc = (37 + q1 + q2) * Q
            if sc < best_score:
                best_score = sc
                best_sol = (B, r, ops47, b1_pack, b2_pack, masks_b2 + actual_masks_b1)

    # 3. Evaluate r = 0, k = 0 (S = 48, Q = 56) as comparison/fallback
    if bases_47:
        seed0, rng0, tt47, ops47, piv47, dim47, _ = bases_47[0]
        tt48, ops48, _, _ = _build_basis_steps(n, None, rng0, init_state=(tt47, ops47, piv47, dim47))
    else:
        rng0 = random.Random(42)
        tt48, ops48, _, _ = _build_basis_steps(n, None, rng0)
    r0 = _eval_k0_sub(
        tt48, _make_forb(n, ops48), N, D_tt, strategies_k0,
        n_proj=2, shift_bits=12, rng=random.Random(999), eval_all_projs=False,
    )
    if r0 is not None:
        q0, pack0 = r0
        sc = (len(ops48) + q0) * (n + 8 + len(ops48))
        if sc < best_score:
            best_score = sc
            best_sol = (len(ops48), 0, ops48, pack0, None, None)

    return _emit_circuit_2batch(n, best_sol)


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

    # Fast path for non-scored n >= 7 (n != 10)
    rng = random.Random(42)
    tt, ops, _, _ = _build_basis_steps(n, None, rng)
    fast_strategies = [(True, 3, "balanced", "absorb_first", True, "gap", 6, False)]
    _, pack0 = _eval_k0_sub(
        tt, _make_forb(n, ops), N, D_tt, fast_strategies,
        n_proj=1, shift_bits=6, rng=rng, eval_all_projs=False,
    )
    return _emit_circuit_2batch(n, (len(ops), 0, ops, pack0, None, None))


def build(n: int) -> ReversibleCircuit:
    table = DATA[: 1 << n]
    if len(table) < (1 << n):
        table = table + [0] * ((1 << n) - len(table))
    if n <= 5:
        return _build_anf(n, table)
    return _build_dickson(n, table)
