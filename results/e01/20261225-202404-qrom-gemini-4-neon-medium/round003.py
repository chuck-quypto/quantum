"""2D Algebraic Normal Form (ANF) QROM with optimized GF(2) tensor decomposition.

For balanced splits (a = b = n // 2), materializes both the low-bit and high-bit
monomial bases (2^b - 1 - b and 2^a - 1 - a ancillas/Toffolis, uncomputed at 0
Toffoli cost) and decomposes the 8 x (2^a - 1) x (2^b - 1) bilinear ANF tensor
over GF(2) using:
- Optimal GL(8, 2) output-basis selection and dynamic pairwise rank reduction
  (folded into output bit masks at 0 Toffoli cost),
- Lookahead bin-packing scheduling for simultaneous rank-1 updates,
- Projected right-nullspace solving that also exploits overlapping nullspaces.

Falls back to 2D ANF with post-order monomial DFS and output-qubit borrowing
whenever that achieves a lower Toffoli * qubit score.
"""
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


def _parity(x: int) -> int:
    return bin(x).count("1") & 1


def _matrix_rank(rows: list) -> int:
    pivots = {}
    for v in rows:
        while v:
            bl = v.bit_length()
            b = pivots.get(bl)
            if b is None:
                pivots[bl] = v
                break
            v ^= b
    return len(pivots)


def _optimize_output_basis(mats: list, m: int):
    cur = [0] * m
    prev_gray = 0
    ranked = []
    for step in range(1, 256):
        gray = step ^ (step >> 1)
        diff = gray ^ prev_gray
        k = diff.bit_length() - 1
        mk = mats[k]
        for i in range(m):
            cur[i] ^= mk[i]
        prev_gray = gray
        ranked.append((_matrix_rank(cur), gray))
    ranked.sort()

    basis_masks = []
    pivots = {}
    for _, mask in ranked:
        v = mask
        while v:
            bl = v.bit_length()
            b = pivots.get(bl)
            if b is None:
                pivots[bl] = v
                basis_masks.append(mask)
                break
            v ^= b
        if len(basis_masks) == 8:
            break

    new_mats = [[0] * m for _ in range(8)]
    for j, mask in enumerate(basis_masks):
        nm = new_mats[j]
        for k in range(8):
            if (mask >> k) & 1:
                mk = mats[k]
                for i in range(m):
                    nm[i] ^= mk[i]

    row_b = list(basis_masks)
    row_inv = [1 << j for j in range(8)]
    for col in range(8):
        bit = 1 << col
        piv = -1
        for i in range(col, 8):
            if row_b[i] & bit:
                piv = i
                break
        if piv != col:
            row_b[col], row_b[piv] = row_b[piv], row_b[col]
            row_inv[col], row_inv[piv] = row_inv[piv], row_inv[col]
        rb = row_b[col]
        ri = row_inv[col]
        for i in range(8):
            if i != col and (row_b[i] & bit):
                row_b[i] ^= rb
                row_inv[i] ^= ri

    return new_mats, row_inv


def _analyze_matrix(rows: list, m: int, n_cols: int):
    rref = list(rows)
    trans = [1 << i for i in range(m)]
    pivot_cols = []
    r = 0
    for col in range(n_cols):
        bit = 1 << col
        piv = -1
        for i in range(r, m):
            if rref[i] & bit:
                piv = i
                break
        if piv == -1:
            continue
        if piv != r:
            rref[r], rref[piv] = rref[piv], rref[r]
            trans[r], trans[piv] = trans[piv], trans[r]
        rv = rref[r]
        tv = trans[r]
        for i in range(m):
            if i != r and (rref[i] & bit):
                rref[i] ^= rv
                trans[i] ^= tv
        pivot_cols.append(col)
        r += 1
        if r == m:
            break
    left_null = trans[r:]
    piv_set = set(pivot_cols)
    right_null = []
    for f in range(n_cols):
        if f in piv_set:
            continue
        z = 1 << f
        for i, pcol in enumerate(pivot_cols):
            if (rref[i] >> f) & 1:
                z |= 1 << pcol
        right_null.append(z)
    return (r, pivot_cols, trans, left_null, right_null)


def _nullspace_basis(rows: list, n_cols: int) -> list:
    rref = list(rows)
    m = len(rref)
    pivot_cols = []
    r = 0
    for col in range(n_cols):
        bit = 1 << col
        piv = -1
        for i in range(r, m):
            if rref[i] & bit:
                piv = i
                break
        if piv == -1:
            continue
        if piv != r:
            rref[r], rref[piv] = rref[piv], rref[r]
        rv = rref[r]
        for i in range(m):
            if i != r and (rref[i] & bit):
                rref[i] ^= rv
        pivot_cols.append(col)
        r += 1
        if r == m:
            break
    piv_set = set(pivot_cols)
    basis = []
    for f in range(n_cols):
        if f in piv_set:
            continue
        vec = 1 << f
        for i, pcol in enumerate(pivot_cols):
            if (rref[i] >> f) & 1:
                vec |= 1 << pcol
        basis.append(vec)
    return basis


def _solve_linear(eq_rows: list, rhs: list, n_cols: int):
    aug = [row | (b << n_cols) for row, b in zip(eq_rows, rhs)]
    m = len(aug)
    pivot_cols = []
    r = 0
    for col in range(n_cols):
        bit = 1 << col
        piv = -1
        for i in range(r, m):
            if aug[i] & bit:
                piv = i
                break
        if piv == -1:
            continue
        if piv != r:
            aug[r], aug[piv] = aug[piv], aug[r]
        rv = aug[r]
        for i in range(m):
            if i != r and (aug[i] & bit):
                aug[i] ^= rv
        pivot_cols.append(col)
        r += 1
        if r == m:
            break
    rhs_bit = 1 << n_cols
    for i in range(r, m):
        if aug[i] & rhs_bit:
            return None
    d = 0
    for i, col in enumerate(pivot_cols):
        if aug[i] & rhs_bit:
            d |= 1 << col
    return d


def _simulate_game(w_list: list, cap: int) -> int:
    w = list(w_list)
    steps = 0
    while w:
        rem = cap
        nxt = []
        for x in w:
            if x <= rem:
                rem -= x
                if x < cap:
                    nxt.append(x + 1)
            else:
                nxt.append(x)
        nxt.sort(reverse=True)
        w = nxt
        steps += 1
    return steps


def _reduce_pairs(mats: list, infos: list, row_inv: list, m: int, n_cols: int) -> None:
    improved = True
    while improved:
        improved = False
        active = [k for k in range(8) if infos[k][0] > 0]
        best = None
        for idx_i in range(len(active)):
            i = active[idx_i]
            ri = infos[i][0]
            mi = mats[i]
            for idx_j in range(idx_i + 1, len(active)):
                j = active[idx_j]
                rj = infos[j][0]
                mj = mats[j]
                xor_rows = [mi[r] ^ mj[r] for r in range(m)]
                rx = _matrix_rank(xor_rows)
                hi_r = ri if ri >= rj else rj
                if rx < hi_r:
                    gain = hi_r - rx
                    if best is None or gain > best[0]:
                        hi, lo = (i, j) if ri >= rj else (j, i)
                        best = (gain, hi, lo, xor_rows)
        if best is not None:
            _, hi, lo, xor_rows = best
            mats[hi] = xor_rows
            infos[hi] = _analyze_matrix(xor_rows, m, n_cols)
            lo_bit = 1 << lo
            for k in range(8):
                if (row_inv[k] >> hi) & 1:
                    row_inv[k] ^= lo_bit
            improved = True


def _decompose_tensor(anf: list, a: int, b: int) -> list:
    m = (1 << a) - 1
    n_cols = (1 << b) - 1
    mats = [[0] * m for _ in range(8)]
    for u in range(1, 1 << a):
        base = u << b
        row_idx = u - 1
        for v in range(1, 1 << b):
            val = anf[base | v]
            if val:
                bit_v = 1 << (v - 1)
                for k in range(8):
                    if (val >> k) & 1:
                        mats[k][row_idx] |= bit_v

    mats, row_inv = _optimize_output_basis(mats, m)
    infos = [_analyze_matrix(mats[k], m, n_cols) for k in range(8)]
    terms = []

    while True:
        _reduce_pairs(mats, infos, row_inv, m, n_cols)
        active = [k for k in range(8) if infos[k][0] > 0]
        if not active:
            break
        w = {k: (n_cols - infos[k][0]) + 1 for k in active}
        max_sum_w = n_cols + 2
        na = len(active)
        memo = {}
        subsets = []
        for mask in range(1, 1 << na):
            s_list = []
            sum_w = 0
            sum_l = 0
            max_w = 0
            for idx in range(na):
                if (mask >> idx) & 1:
                    k = active[idx]
                    wk = w[k]
                    sum_w += wk
                    sum_l += m - infos[k][0]
                    if wk > max_w:
                        max_w = wk
                    s_list.append(k)
            if sum_w <= max_sum_w and (sum_l < m or (len(s_list) >= 2 and sum_l <= m + 1)):
                w_next = []
                for idx in range(na):
                    k = active[idx]
                    wk = w[k]
                    if (mask >> idx) & 1:
                        if wk < n_cols:
                            w_next.append(wk + 1)
                    else:
                        w_next.append(wk)
                w_next.sort(reverse=True)
                key = tuple(w_next)
                est = memo.get(key)
                if est is None:
                    est = _simulate_game(w_next, n_cols)
                    memo[key] = est
                subsets.append((est, -sum_w, -max_w, -len(s_list), s_list))
        subsets.sort()

        found = None
        for _, _, _, _, s_list in subsets:
            h_rows = []
            r_rows = []
            for k in s_list:
                h_rows.extend(infos[k][3])
                r_rows.extend(infos[k][4])
            c_basis = _nullspace_basis(h_rows, m)
            if not c_basis:
                continue
            d_basis = _nullspace_basis(r_rows, n_cols)
            p = len(d_basis)
            if p == 0:
                continue

            k_len = len(c_basis)
            cands = list(c_basis[:10])
            if k_len >= 2:
                lim_i = min(k_len, 6)
                lim_j = min(k_len, 8)
                for i in range(lim_i):
                    for j in range(i + 1, lim_j):
                        cands.append(c_basis[i] ^ c_basis[j])
                if k_len >= 3:
                    lim_t = min(k_len, 5)
                    for i in range(lim_t):
                        for j in range(i + 1, lim_t):
                            for l in range(j + 1, lim_t):
                                cands.append(c_basis[i] ^ c_basis[j] ^ c_basis[l])

            ns = len(s_list)
            rhs_ones = [1] * ns
            for c_vec in cands:
                eq_rows = []
                ok = True
                for k in s_list:
                    rank_k, piv_k, trans_k, _, _ = infos[k]
                    u_k = 0
                    for i in range(rank_k):
                        if _parity(trans_k[i] & c_vec):
                            u_k |= 1 << piv_k[i]
                    row_small = 0
                    for j in range(p):
                        if _parity(u_k & d_basis[j]):
                            row_small |= 1 << j
                    if row_small == 0:
                        ok = False
                        break
                    eq_rows.append(row_small)
                if not ok:
                    continue
                alpha = _solve_linear(eq_rows, rhs_ones, p)
                if alpha is not None:
                    d_vec = 0
                    for j in range(p):
                        if (alpha >> j) & 1:
                            d_vec ^= d_basis[j]
                    found = (s_list, c_vec, d_vec)
                    break
            if found is not None:
                break

        s_list, c_vec, d_vec = found
        tilde_w = 0
        for k in s_list:
            tilde_w |= 1 << k
            mk = mats[k]
            for i in range(m):
                if (c_vec >> i) & 1:
                    mk[i] ^= d_vec
            infos[k] = _analyze_matrix(mk, m, n_cols)
        w_mask = 0
        for k in range(8):
            if _parity(row_inv[k] & tilde_w):
                w_mask |= 1 << k
        terms.append((w_mask, c_vec, d_vec))

    return terms


def _build_tensor(n: int, anf: list, a: int, b: int, terms: list) -> ReversibleCircuit:
    low_size = 1 << b
    high_size = 1 << a
    l_anc = low_size - 1 - b
    h_anc = high_size - 1 - a

    c = ReversibleCircuit(n + 8 + l_anc + h_anc)
    out = list(range(n, n + 8))

    l_qubit = [0] * low_size
    l_compute_ops = []
    next_anc = n + 8
    for v in range(1, low_size):
        if v & (v - 1) == 0:
            l_qubit[v] = v.bit_length() - 1
        else:
            lsb = v & -v
            rest = v ^ lsb
            q = next_anc
            next_anc += 1
            l_qubit[v] = q
            c.and_compute(l_qubit[rest], l_qubit[lsb], q)
            l_compute_ops.append((l_qubit[rest], l_qubit[lsb], q))

    h_qubit = [0] * high_size
    h_compute_ops = []
    for u in range(1, high_size):
        if u & (u - 1) == 0:
            h_qubit[u] = b + (u.bit_length() - 1)
        else:
            lsb = u & -u
            rest = u ^ lsb
            q = next_anc
            next_anc += 1
            h_qubit[u] = q
            c.and_compute(h_qubit[rest], h_qubit[lsb], q)
            h_compute_ops.append((h_qubit[rest], h_qubit[lsb], q))

    val0 = anf[0]
    for k in range(8):
        if (val0 >> k) & 1:
            c.x(out[k])
    for v in range(1, low_size):
        val = anf[v]
        if val:
            lq = l_qubit[v]
            for k in range(8):
                if (val >> k) & 1:
                    c.cx(lq, out[k])
    for u in range(1, high_size):
        val = anf[u << b]
        if val:
            hq = h_qubit[u]
            for k in range(8):
                if (val >> k) & 1:
                    c.cx(hq, out[k])

    m = high_size - 1
    n_cols = low_size - 1
    for w_mask, c_vec, d_vec in terms:
        hs = [h_qubit[i + 1] for i in range(m) if (c_vec >> i) & 1]
        ls = [l_qubit[j + 1] for j in range(n_cols) if (d_vec >> j) & 1]
        ks = [out[k] for k in range(8) if (w_mask >> k) & 1]
        hp = hs[0]
        for q in hs[1:]:
            c.cx(q, hp)
        lp = ls[0]
        for q in ls[1:]:
            c.cx(q, lp)
        k0 = ks[0]
        for q in ks[1:]:
            c.cx(k0, q)
        c.ccx(hp, lp, k0)
        for q in ks[1:]:
            c.cx(k0, q)
        for q in reversed(ls[1:]):
            c.cx(q, lp)
        for q in reversed(hs[1:]):
            c.cx(q, hp)

    for a_q, b_q, t_q in reversed(h_compute_ops):
        c.and_uncompute(a_q, b_q, t_q)
    for a_q, b_q, t_q in reversed(l_compute_ops):
        c.and_uncompute(a_q, b_q, t_q)

    return c


def _choose_dfs_params(n: int, anf: list):
    best = (0, False, 0)
    best_score = None
    for b in range(n + 1):
        a = n - b
        l_anc = (1 << b) - 1 - b if b > 0 else 0
        h_anc = max(0, a - 1)
        qubits = n + 8 + l_anc + h_anc
        toff = l_anc + ((1 << a) - 1 - a if a > 0 else 0)
        low_size = 1 << b
        top_or = 0
        if b > 0:
            for u in range(1, 1 << a):
                base = u << b
                or_mask = 0
                for v in range(1, low_size):
                    or_mask |= anf[base | v]
                toff += bin(or_mask).count("1")
                if u == (1 << a) - 1:
                    top_or = or_mask
        score = toff * qubits
        if best_score is None or score < best_score:
            best_score = score
            best = (b, False, 0)

        if a >= 2:
            top_v0 = anf[((1 << a) - 1) << b]
            best_k = 0
            best_extra = 4
            for k in range(8):
                if (top_or >> k) & 1:
                    extra = 3
                elif (top_v0 >> k) & 1:
                    extra = 1
                else:
                    extra = 0
                if extra < best_extra:
                    best_extra = extra
                    best_k = k
            score_save = (toff + best_extra) * (qubits - 1)
            if score_save < best_score:
                best_score = score_save
                best = (b, True, best_k)
    return best, best_score


def _build_dfs(n: int, anf: list, b: int, save_h: bool, spare_k: int) -> ReversibleCircuit:
    a = n - b
    l_anc = (1 << b) - 1 - b if b > 0 else 0
    h_anc_count = (a - 2) if (save_h and a >= 2) else max(0, a - 1)

    c = ReversibleCircuit(n + 8 + l_anc + h_anc_count)
    out = list(range(n, n + 8))
    x_high = list(range(b, n))

    low_size = 1 << b
    l_qubit = [0] * low_size
    l_compute_ops = []
    next_anc = n + 8
    for v in range(1, low_size):
        if v & (v - 1) == 0:
            l_qubit[v] = v.bit_length() - 1
        else:
            lsb = v & -v
            rest = v ^ lsb
            q = next_anc
            next_anc += 1
            l_qubit[v] = q
            c.and_compute(l_qubit[rest], l_qubit[lsb], q)
            l_compute_ops.append((l_qubit[rest], l_qubit[lsb], q))

    h_anc = list(range(next_anc, next_anc + h_anc_count))

    def apply_inner(u: int, h_q: int, skip_k: int = -1) -> None:
        base = u << b
        v0_val = anf[base]
        for k in range(8):
            if k == skip_k:
                continue
            if (v0_val >> k) & 1:
                c.cx(h_q, out[k])
            if b > 0:
                mask_bit = 1 << k
                vs = [l_qubit[v] for v in range(1, low_size) if anf[base | v] & mask_bit]
                if vs:
                    p = vs[0]
                    for q in vs[1:]:
                        c.cx(q, p)
                    c.ccx(h_q, p, out[k])
                    for q in reversed(vs[1:]):
                        c.cx(q, p)

    def apply_top_spare(u: int, a_q: int, b_q: int, k: int) -> None:
        base = u << b
        v0_bit = (anf[base] >> k) & 1
        mask_bit = 1 << k
        vs = [l_qubit[v] for v in range(1, low_size) if anf[base | v] & mask_bit] if b > 0 else []
        if not vs:
            if v0_bit:
                c.ccx(a_q, b_q, out[k])
            return
        d = out[0 if k != 0 else 1]
        p = vs[0]
        for q in vs[1:]:
            c.cx(q, p)
        if v0_bit:
            c.x(p)
        c.ccx(a_q, b_q, d)
        c.ccx(d, p, out[k])
        c.ccx(a_q, b_q, d)
        c.ccx(d, p, out[k])
        if v0_bit:
            c.x(p)
        for q in reversed(vs[1:]):
            c.cx(q, p)

    def dfs_h(start_idx: int, mask: int, cur_q: int, depth: int) -> None:
        for j in range(start_idx, a):
            child_mask = mask | (1 << j)
            if save_h and depth == a - 2:
                nxt = out[spare_k]
                c.and_compute(cur_q, x_high[j], nxt)
                apply_inner(child_mask, nxt, skip_k=spare_k)
                c.and_uncompute(cur_q, x_high[j], nxt)
                apply_top_spare(child_mask, cur_q, x_high[j], spare_k)
            else:
                nxt = h_anc[depth]
                c.and_compute(cur_q, x_high[j], nxt)
                dfs_h(j + 1, child_mask, nxt, depth + 1)
                c.and_uncompute(cur_q, x_high[j], nxt)
        apply_inner(mask, cur_q)

    for j in range(a):
        dfs_h(j + 1, 1 << j, x_high[j], 0)

    val0 = anf[0]
    for k in range(8):
        if (val0 >> k) & 1:
            c.x(out[k])
    for v in range(1, low_size):
        val = anf[v]
        if val:
            lq = l_qubit[v]
            for k in range(8):
                if (val >> k) & 1:
                    c.cx(lq, out[k])

    for a_q, b_q, t_q in reversed(l_compute_ops):
        c.and_uncompute(a_q, b_q, t_q)

    return c


def build(n: int) -> ReversibleCircuit:
    anf = list(DATA[: 1 << n])
    for i in range(n):
        bit = 1 << i
        for m in range(1 << n):
            if m & bit:
                anf[m] ^= anf[m ^ bit]

    (b1, save_h1, spare_k1), score1 = _choose_dfs_params(n, anf)

    if n >= 4 and n % 2 == 0:
        a2 = n // 2
        b2 = n // 2
        terms = _decompose_tensor(anf, a2, b2)
        l_anc2 = (1 << b2) - 1 - b2
        h_anc2 = (1 << a2) - 1 - a2
        qubits2 = n + 8 + l_anc2 + h_anc2
        toff2 = l_anc2 + h_anc2 + len(terms)
        if toff2 * qubits2 < score1:
            return _build_tensor(n, anf, a2, b2, terms)

    return _build_dfs(n, anf, b1, save_h1, spare_k1)
