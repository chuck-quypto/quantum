"""QROM via quadratic spanning basis and multi-output simultaneous Dickson factorization."""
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


def _analyze_sym_matrix(mat: list[int], S: int):
    rows = list(mat)
    ops = [1 << i for i in range(S)]
    piv_row = 0
    pivot_cols = []
    for col in range(S):
        bit = 1 << col
        found = -1
        for r in range(piv_row, S):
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
        for r in range(S):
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


def _nullspace_basis(vecs: list[int], S: int) -> list[int]:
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
    for f in range(S):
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


def _apply_uv(mat: list[int], lin: int, u: int, v: int) -> int:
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
    return lin ^ (u & v)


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
    combos = [0] * N
    terms = []
    dim = 0

    def add_term(val: int, desc) -> bool:
        nonlocal dim
        idx = len(terms)
        terms.append(desc)
        v = val
        m = 1 << idx
        while v:
            p = v.bit_length() - 1
            b = pivots[p]
            if not b:
                pivots[p] = v
                combos[p] = m
                dim += 1
                return True
            v ^= b
            m ^= combos[p]
        return False

    add_term(all_ones, (-1, -1))
    for i in range(n):
        add_term(tt[i], (-1, i))
    for i in range(n):
        for j in range(i + 1, n):
            add_term(tt[i] & tt[j], (i, j))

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
            add_term(tt[j] & f_new, (j, k))

    S = len(tt)
    A = []
    lin = [0] * 8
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

        mat = [0] * S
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
        lin[bit] = lm
        const[bit] = cb

    quad_ops = []
    analyses = [_analyze_sym_matrix(A[j], S) for j in range(8)]

    def try_subset(W: list[int]):
        ker_vecs = []
        for j in W:
            ker_vecs.extend(analyses[j][1])
        B_W = _nullspace_basis(ker_vecs, S)
        d = len(B_W)
        if d < 2:
            return None

        u_cands = list(B_W[:min(d, 10)])
        if d >= 3:
            extra = min(20, (1 << min(d, 10)) - 1)
            for _ in range(extra):
                cm = rng.randrange(1, 1 << d)
                u = 0
                t = cm
                while t:
                    lsb = t & -t
                    u ^= B_W[lsb.bit_length() - 1]
                    t ^= lsb
                u_cands.append(u)

        for u in u_cands:
            m_rows = []
            for j in W:
                xj = _solve_sym_rhs(analyses[j], u)
                row = 0
                for idx_b, bv in enumerate(B_W):
                    if _popcount(xj & bv) & 1:
                        row |= 1 << idx_b
                m_rows.append(row)
            alpha = _solve_all_ones(m_rows)
            if alpha is not None:
                v = 0
                t = alpha
                while t:
                    lsb = t & -t
                    v ^= B_W[lsb.bit_length() - 1]
                    t ^= lsb
                if v and u != v:
                    return u, v
        return None

    while True:
        active = [j for j in range(8) if analyses[j][0] > 0]
        if len(active) < 2:
            break
        active.sort(key=lambda j: -analyses[j][0])

        step = None
        for m in range(len(active), 1, -1):
            if m == 2:
                pairs = []
                for ia in range(len(active)):
                    for ib in range(ia + 1, len(active)):
                        ja, jb = active[ia], active[ib]
                        if (S - analyses[ja][0]) + (S - analyses[jb][0]) <= S:
                            pairs.append((analyses[ja][0] + analyses[jb][0], [ja, jb]))
                pairs.sort(key=lambda item: -item[0])
                for _, W in pairs:
                    res = try_subset(W)
                    if res is not None:
                        step = (res[0], res[1], W)
                        break
            else:
                W = active[:m]
                if sum(S - analyses[j][0] for j in W) <= S:
                    res = try_subset(W)
                    if res is not None:
                        step = (res[0], res[1], W)
            if step is not None:
                break

        if step is None:
            break

        u, v, W = step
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
            lin[j] = _apply_uv(A[j], lin[j], u, v)
            analyses[j] = _analyze_sym_matrix(A[j], S)
        quad_ops.append((u, v, W))

    for j in range(8):
        mat = A[j]
        while True:
            p = -1
            for i in range(S):
                if mat[i]:
                    p = i
                    break
            if p == -1:
                break
            q = (mat[p] & -mat[p]).bit_length() - 1
            u = mat[p]
            v = mat[q]
            lin[j] = _apply_uv(mat, lin[j], u, v)
            quad_ops.append((u, v, [j]))

    need_tmp = any(len(W) > 1 for _, _, W in quad_ops)
    n_qubits = S + 8 + (1 if need_tmp else 0)
    c = ReversibleCircuit(n_qubits)
    out = list(range(n, n + 8))
    f_q = list(range(n)) + list(range(n + 8, S + 8))
    tmp = S + 8

    for idx, (a_mask, a_const, b_mask, b_const) in enumerate(build_ops):
        st = _prepare_pair(c, f_q, a_mask, a_const, b_mask, b_const)
        c.and_compute(st[0], st[1], f_q[n + idx])
        _unprepare_pair(c, *st)

    for u, v, W in quad_ops:
        st = _prepare_pair(c, f_q, u, 0, v, 0)
        if len(W) == 1:
            c.ccx(st[0], st[1], out[W[0]])
        else:
            c.and_compute(st[0], st[1], tmp)
            for j in W:
                c.cx(tmp, out[j])
            c.and_uncompute(st[0], st[1], tmp)
        _unprepare_pair(c, *st)

    for j in range(8):
        if const[j]:
            c.x(out[j])
        t = lin[j]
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
