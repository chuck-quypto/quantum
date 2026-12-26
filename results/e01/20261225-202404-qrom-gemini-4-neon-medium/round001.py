"""2D Algebraic Normal Form (ANF) QROM with output-qubit DFS borrowing.

Splits the n address bits into b low bits (materialized as a full monomial
basis with 2^b - 1 - b ancillas and Toffolis, uncomputed at 0 Toffoli cost)
and a = n - b high bits (traversed by post-order monomial DFS). When beneficial,
borrows a zero-initialized output qubit as the deepest DFS ancilla for the
unique all-ones high monomial (visited first before any output qubit is touched)
and finishes that single output bit using a dirty-ancilla CCCX, saving 1 qubit
at a cost of at most 3 Toffolis.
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


def _choose_params(n: int, anf: list[int]) -> tuple[int, bool, int]:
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
    return best


def build(n: int) -> ReversibleCircuit:
    anf = list(DATA[: 1 << n])
    for i in range(n):
        bit = 1 << i
        for m in range(1 << n):
            if m & bit:
                anf[m] ^= anf[m ^ bit]

    b, save_h, spare_k = _choose_params(n, anf)
    a = n - b
    l_anc = (1 << b) - 1 - b if b > 0 else 0
    h_anc_count = (a - 2) if (save_h and a >= 2) else max(0, a - 1)

    c = ReversibleCircuit(n + 8 + l_anc + h_anc_count)
    out = list(range(n, n + 8))
    x_high = list(range(b, n))

    # Materialize all non-empty low-bit monomials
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

    # u = 0 (constant in high bits): 0 Toffolis; applied after DFS so out[spare_k] starts at 0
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
