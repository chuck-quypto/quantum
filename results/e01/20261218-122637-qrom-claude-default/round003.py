"""qrom via the ANF of the table, with rank-2 cross products and pattern sharing between output bits.

Split the address into high bits h (a bits) and low bits l (b = n - a bits). All monomials of h and
all monomials of l are computed into ancillas (uncomputed for free), so any function of h alone or of
l alone is a linear form over available qubits (CNOTs only).

For every output bit the remaining part is a matrix M_k (h-monomials x l-monomials). One Toffoli with
mixed linear forms
    (u_i(h) + v_j(l)) * (u_j(h) + v_i(l)) = u_i v_i + u_j v_j + [function of h] + [function of l]
removes rank 2, so a matrix of rank r costs ceil(r / 2) Toffolis.

A product can be added to any set ("pattern") of output bits for free, by conjugating the Toffoli with
CNOTs between output qubits. For a pair of output bits we look for a shared matrix S (pattern {k1, k2})
so that S, M_k1 + S and M_k2 + S all have low rank.

_search2:
  * a change of basis of the output bits: any 8 independent XOR-combinations N_m of the M_k can be
    used instead of the M_k themselves, the patterns are mapped back through the inverse matrix;
  * the combinations are grouped into four planes {X, Y, X + Y} with three-kernel shared matrices;
  * a search over linear changes of the address looks for tables with more cheap planes.

_gen4: time-multiplexed h-monomials ("virtual" monomials), same Toffoli count, fewer qubits.
  * A set V of k h-monomials is not stored. Two temp qubits hold two of them at a time (a "phase"):
    each virtual monomial is loaded once with one and_compute (the Toffoli that would have stored it)
    and unloaded for free.
  * For every pattern matrix the rank decomposition sum u_i v_i^T is re-based (Gauss-Jordan on the
    rows of V, u_i ^= u_j together with v_j ^= v_i) so that exactly one u contains each virtual
    monomial and all other u contain none. The two u of a phase are paired in one Toffoli, so every
    Toffoli needs only the monomials loaded in its phase.
  * V is chosen greedily so that the V-rows of every pattern matrix are independent and every monomial
    is still a product of two stored ones. Qubits drop by k - 2.

New here: the greedy choice of V tries more orders, and more of the recorded pattern plans are rebuilt.

Every candidate is checked by a bit-parallel simulation over all inputs; the older generators and the
naive baseline are kept as fallbacks.
"""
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


def _moebius(vals, n):
    A = list(vals)
    N = len(A)
    for i in range(n):
        bit = 1 << i
        for x in range(N):
            if x & bit:
                A[x] ^= A[x ^ bit]
    return A


def _var_tts(n):
    N = 1 << n
    init = []
    for i in range(n):
        v = 0
        for x in range(N):
            if (x >> i) & 1:
                v |= 1 << x
        init.append(v)
    return init


def _bits(L):
    r = []
    q = 0
    while L:
        if L & 1:
            r.append(q)
        L >>= 1
        q += 1
    return r


def _rankdec(cols):
    """cols: dict T -> int (column vector). Returns (us, coef) with column T = XOR of us[i], i in coef[T]."""
    basis = []
    us = []
    coef = {}
    for T in sorted(cols):
        c0 = cols[T]
        c = c0
        comb = 0
        for (vec, vcomb) in basis:
            if (c >> (vec.bit_length() - 1)) & 1:
                c ^= vec
                comb ^= vcomb
        if c:
            i = len(us)
            us.append(c0)
            comb ^= (1 << i)
            basis.append((c, comb))
            coef[T] = 1 << i
        else:
            coef[T] = comb
    return us, coef


def _rank(colvals):
    basis = {}
    r = 0
    for c in colvals:
        while c:
            h = c.bit_length() - 1
            e = basis.get(h)
            if e is None:
                basis[h] = c
                r += 1
                break
            c ^= e
    return r


class _Rng(object):
    def __init__(self, seed):
        self.x = (seed * 2862933555777941757 + 3037000493) & ((1 << 64) - 1)

    def nxt(self):
        self.x = (self.x * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        return self.x >> 33

    def below(self, m):
        return self.nxt() % m

    def shuffle(self, lst):
        for i in range(len(lst) - 1, 0, -1):
            j = self.below(i + 1)
            lst[i], lst[j] = lst[j], lst[i]


def _red(v, img, vb):
    while v:
        h = v.bit_length() - 1
        e = vb.get(h)
        if e is None:
            return v, img
        v ^= e[0]
        img ^= e[1]
    return 0, img


def _app(M, v):
    r = 0
    T = 0
    while v:
        if v & 1:
            r ^= M[T]
        v >>= 1
        T += 1
    return r


def _nullpairs(M1, M2, nT):
    """Basis of all (a, b) with M1 a = M2 b, encoded as a | (b << nT)."""
    basis = {}
    null = []
    for idx in range(2):
        M = M1 if idx == 0 else M2
        for T in range(1, nT):
            v = M[T]
            tag = (1 << T) << (nT * idx)
            while v:
                h = v.bit_length() - 1
                e = basis.get(h)
                if e is None:
                    basis[h] = (v, tag)
                    break
                v ^= e[0]
                tag ^= e[1]
            if v == 0:
                null.append(tag)
    return null


def _kernel(M, nT):
    """Basis of the kernel of M (vectors over the column index T = 1..nT-1)."""
    basis = {}
    ker = []
    for T in range(1, nT):
        v = M[T]
        tag = 1 << T
        while v:
            h = v.bit_length() - 1
            e = basis.get(h)
            if e is None:
                basis[h] = (v, tag)
                break
            v ^= e[0]
            tag ^= e[1]
        if v == 0:
            ker.append(tag)
    return ker


def _median(M1, M2, nT, rng, tries):
    """Candidate shared matrices S: S = M1 on span(a_i, z_j), S = M2 on span(b_i), with M1 a_i = M2 b_i."""
    basis = {}
    null = []
    for idx in range(2):
        M = M1 if idx == 0 else M2
        for T in range(1, nT):
            v = M[T]
            tag = (1 << T) << (nT * idx)
            while v:
                h = v.bit_length() - 1
                e = basis.get(h)
                if e is None:
                    basis[h] = (v, tag)
                    break
                v ^= e[0]
                tag ^= e[1]
            if v == 0:
                null.append(tag)
    mask = (1 << nT) - 1
    target = (nT - 1) // 2
    L = len(null)
    res = []
    for _t in range(tries):
        vb = {}
        d = 0
        cands = list(null)
        rng.shuffle(cands)
        cands = cands[:80]
        if L >= 2:
            for _e in range(min(4 * nT, 160)):
                c = 0
                for _j in range(2 + rng.below(3)):
                    c ^= null[rng.below(L)]
                cands.append(c)
        for tag in cands:
            if d >= target:
                break
            a = tag & mask
            b = tag >> nT
            if a == 0 or b == 0 or a == b:
                continue
            ra, ia = _red(a, _app(M1, a), vb)
            if ra == 0:
                continue
            ha = ra.bit_length() - 1
            vb[ha] = (ra, ia)
            rb, ib = _red(b, _app(M2, b), vb)
            if rb == 0:
                del vb[ha]
                continue
            vb[rb.bit_length() - 1] = (rb, ib)
            d += 1
        for T in range(1, nT):
            rz, iz = _red(1 << T, M1[T], vb)
            if rz:
                vb[rz.bit_length() - 1] = (rz, iz)
        S = [0] * nT
        for T in range(1, nT):
            rz, iz = _red(1 << T, 0, vb)
            S[T] = iz
        res.append(S)
    return res


def _median_k(M1, M2, nT, rng, tries):
    """Kernel-aware shared matrices: S = 0 on ker M1 + ker M2, S = M1 a_i = M2 b_i on the pairs,
    and S = 0 (or M1) on whatever is left."""
    null = _nullpairs(M1, M2, nT)
    ker = _kernel(M1, nT) + _kernel(M2, nT)
    mask = (1 << nT) - 1
    L = len(null)
    res = []
    for _t in range(tries):
        vb = {}
        for kv in ker:
            rk, ik = _red(kv, 0, vb)
            if rk:
                vb[rk.bit_length() - 1] = (rk, ik)
        target = (nT - 1 - len(vb)) // 2
        d = 0
        cands = list(null)
        rng.shuffle(cands)
        cands = cands[:80]
        if L >= 2:
            for _e in range(min(4 * nT, 160)):
                c = 0
                for _j in range(2 + rng.below(3)):
                    c ^= null[rng.below(L)]
                cands.append(c)
        for tag in cands:
            if d >= target:
                break
            a = tag & mask
            b = tag >> nT
            if a == 0 or b == 0 or a == b:
                continue
            ra, ia = _red(a, _app(M1, a), vb)
            if ra == 0:
                continue
            ha = ra.bit_length() - 1
            vb[ha] = (ra, ia)
            rb, ib = _red(b, _app(M2, b), vb)
            if rb == 0:
                del vb[ha]
                continue
            vb[rb.bit_length() - 1] = (rb, ib)
            d += 1
        for mode in (0, 1):
            vc = dict(vb)
            for T in range(1, nT):
                rz, iz = _red(1 << T, M1[T] if mode else 0, vc)
                if rz:
                    vc[rz.bit_length() - 1] = (rz, iz)
            S = [0] * nT
            for T in range(1, nT):
                rz, iz = _red(1 << T, 0, vc)
                S[T] = iz
            res.append(S)
    return res


def _median3(M1, M2, nT, rng, tries):
    """Shared matrices using all three kernels: S = 0 on ker M1 + ker M2, S = M1 on ker (M1 + M2),
    S = M1 a_i = M2 b_i on pairs, and each leftover direction gets 0, M1 or M2."""
    D = nT - 1
    null = _nullpairs(M1, M2, nT)
    M3 = [p ^ q for p, q in zip(M1, M2)]
    k12 = _kernel(M1, nT) + _kernel(M2, nT)
    k3 = _kernel(M3, nT)
    mask = (1 << nT) - 1
    L = len(null)
    res = []
    vb0 = {}
    for kv in k12:
        rk, ik = _red(kv, 0, vb0)
        if rk:
            vb0[rk.bit_length() - 1] = (rk, ik)
    for kv in k3:
        rk, ik = _red(kv, _app(M1, kv), vb0)
        if rk:
            vb0[rk.bit_length() - 1] = (rk, ik)
    pmax = (D - len(vb0)) // 2
    for _t in range(tries):
        for dp in (0, 1):
            target = pmax - dp
            if target < 0:
                continue
            vb = dict(vb0)
            d = 0
            cands = list(null)
            rng.shuffle(cands)
            cands = cands[:80]
            if L >= 2:
                for _e in range(min(4 * nT, 160)):
                    c = 0
                    for _j in range(2 + rng.below(3)):
                        c ^= null[rng.below(L)]
                    cands.append(c)
            for tag in cands:
                if d >= target:
                    break
                a = tag & mask
                b = tag >> nT
                if a == 0 or b == 0 or a == b:
                    continue
                ra, ia = _red(a, _app(M1, a), vb)
                if ra == 0:
                    continue
                ha = ra.bit_length() - 1
                vb[ha] = (ra, ia)
                rb, ib = _red(b, _app(M2, b), vb)
                if rb == 0:
                    del vb[ha]
                    continue
                vb[rb.bit_length() - 1] = (rb, ib)
                d += 1
            vt = dict(vb)
            lefts = []
            for T in range(1, nT):
                rz, iz = _red(1 << T, 0, vt)
                if rz:
                    vt[rz.bit_length() - 1] = (rz, iz)
                    lefts.append(T)
            m = min(len(lefts), 3)
            for code in range(3 ** m):
                vc = dict(vb)
                cc = code
                for idx, T in enumerate(lefts):
                    if idx < m:
                        o = cc % 3
                        cc //= 3
                    else:
                        o = 0
                    if o == 0:
                        des = 0
                    elif o == 1:
                        des = M1[T]
                    else:
                        des = M2[T]
                    rz, iz = _red(1 << T, des, vc)
                    if rz:
                        vc[rz.bit_length() - 1] = (rz, iz)
                S = [0] * nT
                for T in range(1, nT):
                    rz, iz = _red(1 << T, 0, vc)
                    S[T] = iz
                res.append(S)
    return res


def _gen3(n, a, table, pats_in=None, pats_out=None):
    """Pattern-sharing generator without temp qubit. Returns (gates, n_qubits)."""
    b = n - a
    N = 1 << n
    A = _moebius(table, n)
    lmask = (1 << b) - 1
    hmask = (N - 1) ^ lmask
    nS = 1 << a
    nT = 1 << b

    out = [n + k for k in range(8)]
    cnt = n + 8
    qmap = {}
    tt = {}
    init = _var_tts(n)
    for i in range(n):
        qmap[1 << i] = i
        tt[i] = init[i]

    gates = []
    comp = []
    for region in (hmask, lmask):
        if region == 0:
            continue
        for m in range(1, N):
            if m & ~region:
                continue
            sub = m & (m - 1)
            if sub == 0:
                continue
            low = m ^ sub
            q = cnt
            cnt += 1
            qmap[m] = q
            tt[q] = tt[qmap[sub]] & tt[qmap[low]]
            gates.append(('ac', qmap[sub], qmap[low], q))
            comp.append((qmap[sub], qmap[low], q))

    res = []
    for k in range(8):
        v = 0
        for x in range(N):
            if (table[x] >> k) & 1:
                v |= 1 << x
        res.append(v)

    M = [[0] * nT for _k in range(8)]
    for S in range(1, nS):
        for T in range(1, nT):
            v = A[(S << b) | T]
            if v:
                for k in range(8):
                    if (v >> k) & 1:
                        M[k][T] |= 1 << S

    def cost(X):
        return (_rank(X) + 1) // 2

    def addm(X, Y):
        return [x ^ y for x, y in zip(X, Y)]

    pats = {}
    for k in range(8):
        pats[1 << k] = M[k]

    if pats_in is None and nS >= 2 and nT >= 2:
        ranks = [_rank(M[k]) for k in range(8)]

        def pair_best(i, j):
            C1 = M[i]
            C2 = M[j]
            base = (ranks[i] + 1) // 2 + (ranks[j] + 1) // 2
            bg = 0
            bP = None
            if nS == nT and nT >= 4:
                rng = _Rng(1000003 * (i * 8 + j) + 97 * n + 12345)
                cands = []
                try:
                    cands += _median(C1, C2, nT, rng, 3)
                    cands += _median(C2, C1, nT, rng, 3)
                except Exception:
                    cands = []
                try:
                    rng2 = _Rng(7919 * (i * 8 + j) + 31 * n + 777)
                    c2 = _median_k(C1, C2, nT, rng2, 2)
                    c2 += _median_k(C2, C1, nT, rng2, 2)
                    cands += c2
                except Exception:
                    pass
                for P in cands:
                    c = cost(P) + cost(addm(C1, P)) + cost(addm(C2, P))
                    if base - c > bg:
                        bg = base - c
                        bP = P
            if bg == 0 and nT >= 3 and ranks[i] % 2 == 1 and ranks[j] % 2 == 1:
                lim = min(nT, 5)
                for T1 in range(1, lim):
                    if bg > 0:
                        break
                    for T2 in range(1, lim):
                        if T1 == T2:
                            continue
                        P = [0] * nT
                        P[T1] = C1[T1]
                        P[T2] = C2[T2]
                        c = cost(P) + cost(addm(C1, P)) + cost(addm(C2, P))
                        if base - c > bg:
                            bg = base - c
                            bP = P
                            break
            return bg, bP

        gain = {}
        for i in range(8):
            for j in range(i + 1, 8):
                gain[(i, j)] = pair_best(i, j)

        def match(rem):
            if len(rem) < 2:
                return 0, []
            i = rem[0]
            best = None
            for idx in range(1, len(rem)):
                j = rem[idx]
                rest = rem[1:idx] + rem[idx + 1:]
                g, lst = match(rest)
                g += gain[(i, j)][0]
                if best is None or g > best[0]:
                    best = (g, [(i, j)] + lst)
            return best

        _g, pairs = match(list(range(8)))
        for (i, j) in pairs:
            g, P = gain[(i, j)]
            if P is not None and g > 0:
                pats[1 << i] = addm(M[i], P)
                pats[1 << j] = addm(M[j], P)
                pats[(1 << i) | (1 << j)] = P

    if pats_in is not None:
        pats = pats_in
    if pats_out is not None:
        pats_out.append(pats)

    def hq(u):
        m = 0
        S = 0
        while u:
            if u & 1:
                m ^= 1 << qmap[S << b]
            u >>= 1
            S += 1
        return m

    def form_tt(L):
        v = 0
        for q in _bits(L):
            v ^= tt[q]
        return v

    def emit(L1, L2, tq):
        if L1 == 0 or L2 == 0 or L1 == L2:
            raise ValueError("degenerate forms")
        if (L1 & ~L2) == 0:
            L2 ^= L1
        elif (L2 & ~L1) == 0:
            L1 ^= L2
        d1 = L1 & ~L2
        d2 = L2 & ~L1
        if d1 == 0 or d2 == 0:
            raise ValueError("no pivots")
        p1 = d1.bit_length() - 1
        p2 = d2.bit_length() - 1
        o1 = [q for q in _bits(L1) if q != p1]
        o2 = [q for q in _bits(L2) if q != p2]
        for q in o1:
            gates.append(('cx', q, p1))
        for q in o2:
            gates.append(('cx', q, p2))
        gates.append(('ccx', p1, p2, tq))
        for q in reversed(o2):
            gates.append(('cx', q, p2))
        for q in reversed(o1):
            gates.append(('cx', q, p1))
        return form_tt(L1) & form_tt(L2)

    for w in sorted(pats):
        X = pats[w]
        cols = {}
        nz = False
        for T in range(1, nT):
            cols[T] = X[T]
            if X[T]:
                nz = True
        if not nz:
            continue
        us, coef = _rankdec(cols)
        r = len(us)
        if r == 0:
            continue
        vs = [0] * r
        for T in coef:
            cm = coef[T]
            i = 0
            while cm:
                if cm & 1:
                    vs[i] ^= 1 << qmap[T]
                cm >>= 1
                i += 1
        uq = [hq(u) for u in us]
        ks = [k for k in range(8) if (w >> k) & 1]
        k0 = ks[0]
        for k in ks[1:]:
            gates.append(('cx', out[k0], out[k]))
        i = 0
        while i + 1 < r:
            p = emit(uq[i] ^ vs[i + 1], uq[i + 1] ^ vs[i], out[k0])
            for k in ks:
                res[k] ^= p
            i += 2
        if i < r:
            p = emit(uq[i], vs[i], out[k0])
            for k in ks:
                res[k] ^= p
        for k in ks[1:]:
            gates.append(('cx', out[k0], out[k]))

    resl = [0] * N
    for k in range(8):
        v = res[k]
        for x in range(N):
            if (v >> x) & 1:
                resl[x] |= 1 << k
    R = _moebius(resl, n)
    for m in range(N):
        if R[m] == 0:
            continue
        if m == 0:
            for k in range(8):
                if (R[m] >> k) & 1:
                    gates.append(('x', out[k]))
        else:
            if m not in qmap:
                raise ValueError("residual has a cross term")
            for k in range(8):
                if (R[m] >> k) & 1:
                    gates.append(('cx', qmap[m], out[k]))

    for (qa, qb, qt) in reversed(comp):
        gates.append(('au', qa, qb, qt))
    return gates, cnt


# ---------------------------------------------------------------------------------------------
# Time-multiplexed h-monomials
# ---------------------------------------------------------------------------------------------

def _split(S, Vset):
    """Write monomial S as a product of two available monomials (single bits or stored ones)."""
    p = (S - 1) & S
    while p:
        q = S ^ p
        if ((p & (p - 1)) == 0 or p not in Vset) and ((q & (q - 1)) == 0 or q not in Vset):
            return (p, q)
        p = (p - 1) & S
    return None


def _pickv(mats, cands, order, kcap):
    """Greedy set of virtual monomials: V-rows of every matrix independent, all monomials computable."""
    V = []
    Vset = set()
    Vm = 0
    for S in order:
        if len(V) >= kcap:
            break
        Vm2 = Vm | (1 << S)
        kk = len(V) + 1
        ok = True
        for X in mats:
            if _rank([c & Vm2 for c in X]) != kk:
                ok = False
                break
        if not ok:
            continue
        Vset.add(S)
        feas = True
        for S2 in cands:
            if _split(S2, Vset) is None:
                feas = False
                break
        if not feas:
            Vset.discard(S)
            continue
        V.append(S)
        Vm = Vm2
    return V


def _gen4(n, a, table, pats, kcap):
    """Like _gen3 with given patterns, but k h-monomials live only temporarily in two temp qubits."""
    b = n - a
    N = 1 << n
    nS = 1 << a
    nT = 1 << b
    full = (1 << N) - 1
    out = [n + k for k in range(8)]
    init = _var_tts(n)

    P = []
    for w in sorted(pats):
        X = pats[w]
        nz = False
        for T in range(1, nT):
            if X[T]:
                nz = True
                break
        if not nz:
            continue
        if w == 0:
            raise ValueError("empty pattern")
        P.append((w, X))
    if not P:
        raise ValueError("nothing to do")
    cands = [S for S in range(1, nS) if S & (S - 1)]
    if len(cands) < 3:
        raise ValueError("no gain")
    mats = [[X[T] for T in range(1, nT)] for (_w, X) in P]

    orders = [list(reversed(cands)), list(cands)]
    for sd in range(30):
        o = list(cands)
        _Rng(77 + 13 * sd + n).shuffle(o)
        orders.append(o)
    V = []
    for o in orders:
        V2 = _pickv(mats, cands, o, kcap)
        if len(V2) > len(V):
            V = V2
    k = len(V)
    if k < 3:
        raise ValueError("no gain")
    Vset = set(V)
    Vm = 0
    for S in V:
        Vm |= 1 << S

    cnt = n + 8
    tt = {}
    for i in range(n):
        tt[i] = init[i]
    qS = {}
    for i in range(a):
        qS[1 << i] = b + i
    qT = {}
    for i in range(b):
        qT[1 << i] = i
    ttS = {0: full}
    for S in range(1, nS):
        low = S & (-S)
        ttS[S] = ttS[S ^ low] & init[b + low.bit_length() - 1]

    gates0 = []
    comp = []
    stored = sorted([S for S in cands if S not in Vset], key=lambda s: (bin(s).count('1'), s))
    for S in stored:
        sp = _split(S, Vset)
        if sp is None:
            raise ValueError("no split")
        qq = cnt
        cnt += 1
        qS[S] = qq
        tt[qq] = ttS[S]
        gates0.append(('ac', qS[sp[0]], qS[sp[1]], qq))
        comp.append((qS[sp[0]], qS[sp[1]], qq))
    for T in range(1, nT):
        sub = T & (T - 1)
        if sub == 0:
            continue
        low = T ^ sub
        qq = cnt
        cnt += 1
        qT[T] = qq
        tt[qq] = tt[qT[sub]] & tt[qT[low]]
        gates0.append(('ac', qT[sub], qT[low], qq))
        comp.append((qT[sub], qT[low], qq))
    tq = [cnt, cnt + 1]
    cnt += 2

    nph = (k + 1) // 2
    plan = []
    for (w, X) in P:
        cols = {}
        for T in range(1, nT):
            cols[T] = X[T]
        us, coef = _rankdec(cols)
        us = list(us)
        r = len(us)
        vs = [0] * r
        for T in coef:
            cm = coef[T]
            i = 0
            while cm:
                if cm & 1:
                    vs[i] |= 1 << T
                cm >>= 1
                i += 1
        piv = []
        usedp = set()
        for S in V:
            pi = None
            for i in range(r):
                if i not in usedp and (us[i] >> S) & 1:
                    pi = i
                    break
            if pi is None:
                raise ValueError("no pivot for virtual monomial")
            usedp.add(pi)
            piv.append(pi)
            for i in range(r):
                if i != pi and (us[i] >> S) & 1:
                    us[i] ^= us[pi]
                    vs[pi] ^= vs[i]
        for i in range(r):
            if i not in usedp and (us[i] & Vm):
                raise ValueError("echelon failed")
        for j in range(k):
            if (us[piv[j]] & Vm) != (1 << V[j]):
                raise ValueError("echelon failed")
        free = [i for i in range(r) if i not in usedp]
        fp = 0
        for ph in range(nph):
            i = piv[2 * ph]
            if 2 * ph + 1 < k:
                j = piv[2 * ph + 1]
                plan.append((w, ph, us[i], vs[j], us[j], vs[i]))
            elif fp < len(free):
                j = free[fp]
                fp += 1
                plan.append((w, ph, us[i], vs[j], us[j], vs[i]))
            else:
                plan.append((w, ph, us[i], 0, 0, vs[i]))
        while fp + 1 < len(free):
            i = free[fp]
            j = free[fp + 1]
            fp += 2
            plan.append((w, -1, us[i], vs[j], us[j], vs[i]))
        if fp < len(free):
            i = free[fp]
            plan.append((w, -1, us[i], 0, 0, vs[i]))

    res = []
    for kk in range(8):
        v = 0
        for x in range(N):
            if (table[x] >> kk) & 1:
                v |= 1 << x
        res.append(v)

    def qmask(hm, lm, vq):
        m = 0
        S = 0
        while hm:
            if hm & 1:
                if S in Vset:
                    m ^= 1 << vq[S]
                else:
                    m ^= 1 << qS[S]
            hm >>= 1
            S += 1
        T = 0
        while lm:
            if lm & 1:
                m ^= 1 << qT[T]
            lm >>= 1
            T += 1
        return m

    def form_tt(L):
        v = 0
        for q in _bits(L):
            v ^= tt[q]
        return v

    def emit(L1, L2, target, ch):
        if L1 == 0 or L2 == 0 or L1 == L2:
            raise ValueError("degenerate forms")
        if (L1 & ~L2) == 0:
            L2 ^= L1
        elif (L2 & ~L1) == 0:
            L1 ^= L2
        d1 = L1 & ~L2
        d2 = L2 & ~L1
        if d1 == 0 or d2 == 0:
            raise ValueError("no pivots")
        p1 = d1.bit_length() - 1
        p2 = d2.bit_length() - 1
        o1 = [q for q in _bits(L1) if q != p1]
        o2 = [q for q in _bits(L2) if q != p2]
        for q in o1:
            ch.append(('cx', q, p1))
        for q in o2:
            ch.append(('cx', q, p2))
        ch.append(('ccx', p1, p2, target))
        for q in reversed(o2):
            ch.append(('cx', q, p2))
        for q in reversed(o1):
            ch.append(('cx', q, p1))
        return form_tt(L1) & form_tt(L2)

    chunks = {}
    for ph in list(range(nph)) + [-1]:
        vq = {}
        if ph >= 0:
            for s in (0, 1):
                idx = 2 * ph + s
                if idx < k:
                    vq[V[idx]] = tq[s]
                    tt[tq[s]] = ttS[V[idx]]
        ch = []
        for (w, _X) in P:
            items = [e for e in plan if e[0] == w and e[1] == ph]
            if not items:
                continue
            ks = [kk for kk in range(8) if (w >> kk) & 1]
            k0 = ks[0]
            for kk in ks[1:]:
                ch.append(('cx', out[k0], out[kk]))
            for e in items:
                L1 = qmask(e[2], e[3], vq)
                L2 = qmask(e[4], e[5], vq)
                p = emit(L1, L2, out[k0], ch)
                for kk in ks:
                    res[kk] ^= p
            for kk in ks[1:]:
                ch.append(('cx', out[k0], out[kk]))
        chunks[ph] = ch

    resl = [0] * N
    for kk in range(8):
        v = res[kk]
        for x in range(N):
            if (v >> x) & 1:
                resl[x] |= 1 << kk
    R = _moebius(resl, n)
    resid_rest = []
    resid_ph = {}
    for ph in range(nph):
        resid_ph[ph] = []
    lm_all = nT - 1
    for m in range(N):
        if R[m] == 0:
            continue
        if m == 0:
            for kk in range(8):
                if (R[m] >> kk) & 1:
                    resid_rest.append(('x', out[kk]))
            continue
        hS = m >> b
        lT = m & lm_all
        if hS and lT:
            raise ValueError("residual has a cross term")
        if lT:
            q = qT[lT]
            dest = resid_rest
        elif hS in Vset:
            idx = V.index(hS)
            q = tq[idx % 2]
            dest = resid_ph[idx // 2]
        else:
            q = qS[hS]
            dest = resid_rest
        for kk in range(8):
            if (R[m] >> kk) & 1:
                dest.append(('cx', q, out[kk]))

    gates = list(gates0)
    for ph in range(nph):
        loads = []
        for s in (0, 1):
            idx = 2 * ph + s
            if idx < k:
                sp = _split(V[idx], Vset)
                if sp is None:
                    raise ValueError("no split")
                loads.append(('ac', qS[sp[0]], qS[sp[1]], tq[s]))
        gates += loads
        gates += chunks[ph]
        gates += resid_ph[ph]
        for g in reversed(loads):
            gates.append(('au', g[1], g[2], g[3]))
    gates += chunks[-1]
    gates += resid_rest
    for (qa, qb, qt) in reversed(comp):
        gates.append(('au', qa, qb, qt))
    return gates, cnt


def _gen2(n, a, table, share):
    """Rank-2 cross-product generator. Returns (gates, n_qubits)."""
    b = n - a
    N = 1 << n
    A = _moebius(table, n)
    lmask = (1 << b) - 1
    hmask = (N - 1) ^ lmask
    nS = 1 << a
    nT = 1 << b

    out = [n + k for k in range(8)]
    cnt = [n + 8]
    tmp = [None]
    qmap = {}
    tt = {}
    init = _var_tts(n)
    for i in range(n):
        qmap[1 << i] = i
        tt[i] = init[i]

    gates = []
    comp = []
    for region in (hmask, lmask):
        if region == 0:
            continue
        for m in range(1, N):
            if m & ~region:
                continue
            sub = m & (m - 1)
            if sub == 0:
                continue
            low = m ^ sub
            q = cnt[0]
            cnt[0] += 1
            qmap[m] = q
            tt[q] = tt[qmap[sub]] & tt[qmap[low]]
            gates.append(('ac', qmap[sub], qmap[low], q))
            comp.append((qmap[sub], qmap[low], q))

    res = []
    for k in range(8):
        v = 0
        for x in range(N):
            if (table[x] >> k) & 1:
                v |= 1 << x
        res.append(v)

    cols = []
    for k in range(8):
        ck = {}
        for T in range(1, nT):
            v = 0
            for S in range(1, nS):
                if (A[(S << b) | T] >> k) & 1:
                    v |= 1 << S
            ck[T] = v
        cols.append(ck)

    def hq(u):
        m = 0
        S = 0
        while u:
            if u & 1:
                m ^= 1 << qmap[S << b]
            u >>= 1
            S += 1
        return m

    def form_tt(L):
        v = 0
        for q in _bits(L):
            v ^= tt[q]
        return v

    def emit(L1, L2, targets, stored):
        if L1 == 0 or L2 == 0 or L1 == L2:
            raise ValueError("degenerate forms")
        if (L1 & ~L2) == 0:
            L2 ^= L1
        elif (L2 & ~L1) == 0:
            L1 ^= L2
        d1 = L1 & ~L2
        d2 = L2 & ~L1
        if d1 == 0 or d2 == 0:
            raise ValueError("no pivots")
        p1 = d1.bit_length() - 1
        p2 = d2.bit_length() - 1
        o1 = [q for q in _bits(L1) if q != p1]
        o2 = [q for q in _bits(L2) if q != p2]
        for q in o1:
            gates.append(('cx', q, p1))
        for q in o2:
            gates.append(('cx', q, p2))
        if stored:
            if tmp[0] is None:
                tmp[0] = cnt[0]
                cnt[0] += 1
            t = tmp[0]
            gates.append(('ac', p1, p2, t))
            for tg in targets:
                gates.append(('cx', t, tg))
            gates.append(('au', p1, p2, t))
        else:
            gates.append(('ccx', p1, p2, targets[0]))
        for q in reversed(o2):
            gates.append(('cx', q, p2))
        for q in reversed(o1):
            gates.append(('cx', q, p1))
        return form_tt(L1) & form_tt(L2)

    if share and nT >= 3 and nS >= 2:
        ranks = [len(_rankdec(cols[k])[0]) for k in range(8)]
        odd = [k for k in range(8) if ranks[k] % 2 == 1]
        lim = min(nT, 5)
        for j in range(0, len(odd) - 1, 2):
            k1 = odd[j]
            k2 = odd[j + 1]
            base = (ranks[k1] + 1) // 2 + (ranks[k2] + 1) // 2
            done = False
            for T1 in range(1, lim):
                if done:
                    break
                for T2 in range(1, lim):
                    if T1 == T2:
                        continue
                    x = cols[k1][T1]
                    z = cols[k2][T2]
                    c1 = dict(cols[k1])
                    c2 = dict(cols[k2])
                    c1[T1] ^= x
                    c1[T2] ^= z
                    c2[T1] ^= x
                    c2[T2] ^= z
                    r1 = len(_rankdec(c1)[0])
                    r2 = len(_rankdec(c2)[0])
                    if 1 + (r1 + 1) // 2 + (r2 + 1) // 2 < base:
                        L1 = hq(x) ^ (1 << qmap[T2])
                        L2 = hq(z) ^ (1 << qmap[T1])
                        p = emit(L1, L2, [out[k1], out[k2]], True)
                        res[k1] ^= p
                        res[k2] ^= p
                        cols[k1] = c1
                        cols[k2] = c2
                        done = True
                        break

    for k in range(8):
        us, coef = _rankdec(cols[k])
        r = len(us)
        vs = [0] * r
        for T in coef:
            cm = coef[T]
            i = 0
            while cm:
                if cm & 1:
                    vs[i] ^= 1 << qmap[T]
                cm >>= 1
                i += 1
        uq = [hq(u) for u in us]
        i = 0
        while i + 1 < r:
            p = emit(uq[i] ^ vs[i + 1], uq[i + 1] ^ vs[i], [out[k]], False)
            res[k] ^= p
            i += 2
        if i < r:
            p = emit(uq[i], vs[i], [out[k]], False)
            res[k] ^= p

    resl = [0] * N
    for k in range(8):
        v = res[k]
        for x in range(N):
            if (v >> x) & 1:
                resl[x] |= 1 << k
    R = _moebius(resl, n)
    for m in range(N):
        if R[m] == 0:
            continue
        if m == 0:
            for k in range(8):
                if (R[m] >> k) & 1:
                    gates.append(('x', out[k]))
        else:
            if m not in qmap:
                raise ValueError("residual has a cross term")
            for k in range(8):
                if (R[m] >> k) & 1:
                    gates.append(('cx', qmap[m], out[k]))

    for (qa, qb, qt) in reversed(comp):
        gates.append(('au', qa, qb, qt))
    return gates, cnt[0]


def _gen(n, a, table):
    """Older generator: one Toffoli per (low monomial, output bit). Returns (gates, n_qubits)."""
    b = n - a
    N = 1 << n
    A = _moebius(table, n)

    lmask = (1 << b) - 1
    hmask = (N - 1) ^ lmask
    b1 = b // 2
    l1mask = (1 << b1) - 1
    l2mask = lmask ^ l1mask

    out = [n + k for k in range(8)]
    nq = n + 8
    qmap = {}
    for i in range(n):
        qmap[1 << i] = i

    gates = []
    comp = []
    for region in (hmask, l1mask, l2mask):
        if region == 0:
            continue
        for m in range(1, N):
            if m & ~region:
                continue
            sub = m & (m - 1)
            if sub == 0:
                continue
            low = m ^ sub
            q = nq
            nq += 1
            qmap[m] = q
            gates.append(('ac', qmap[sub], qmap[low], q))
            comp.append((qmap[sub], qmap[low], q))

    hsubs = [m for m in range(1, N) if not (m & ~hmask)]

    for k in range(8):
        for S in hsubs:
            if (A[S] >> k) & 1:
                gates.append(('cx', qmap[S], out[k]))
        if (A[0] >> k) & 1:
            gates.append(('x', out[k]))

    temp = None
    for T in range(1, 1 << b):
        anyc = A[T]
        for S in hsubs:
            anyc |= A[S | T]
        if anyc == 0:
            continue
        T1 = T & l1mask
        T2 = T & l2mask
        cross = bool(T1) and bool(T2)
        if cross:
            if temp is None:
                temp = nq
                nq += 1
            gates.append(('ac', qmap[T1], qmap[T2], temp))
            c = temp
        else:
            c = qmap[T]
        for k in range(8):
            supp = [qmap[S] for S in hsubs if (A[S | T] >> k) & 1]
            const = (A[T] >> k) & 1
            if not supp:
                if const:
                    gates.append(('cx', c, out[k]))
                continue
            p = supp[0]
            for q in supp[1:]:
                gates.append(('cx', q, p))
            if const:
                gates.append(('x', p))
            gates.append(('ccx', c, p, out[k]))
            if const:
                gates.append(('x', p))
            for q in reversed(supp[1:]):
                gates.append(('cx', q, p))
        if cross:
            gates.append(('au', qmap[T1], qmap[T2], temp))

    for (qa, qb, qt) in reversed(comp):
        gates.append(('au', qa, qb, qt))
    return gates, nq


def _verify(n, gates, nq, table):
    """Bit-parallel simulation over all 2^n inputs: qubit state = integer with one bit per input."""
    N = 1 << n
    full = (1 << N) - 1
    s = [0] * nq
    init = _var_tts(n)
    for i in range(n):
        s[i] = init[i]
    for g in gates:
        op = g[0]
        if op == 'x':
            s[g[1]] ^= full
        elif op == 'cx':
            if g[1] == g[2]:
                return False
            s[g[2]] ^= s[g[1]]
        else:
            qa, qb, qt = g[1], g[2], g[3]
            if qa == qb or qa == qt or qb == qt:
                return False
            if op == 'ccx':
                s[qt] ^= s[qa] & s[qb]
            elif op == 'ac':
                if s[qt] != 0:
                    return False
                s[qt] = s[qa] & s[qb]
            elif op == 'au':
                if s[qt] != (s[qa] & s[qb]):
                    return False
                s[qt] = 0
            else:
                return False
    for i in range(n):
        if s[i] != init[i]:
            return False
    for k in range(8):
        v = 0
        for x in range(N):
            if (table[x] >> k) & 1:
                v |= 1 << x
        if s[n + k] != v:
            return False
    for q in range(n + 8, nq):
        if s[q] != 0:
            return False
    return True


def _baseline(n):
    table = DATA[: 1 << n]
    c = ReversibleCircuit(n + 8 + max(0, n - 1))
    addr = list(range(n)); out = list(range(n, n + 8)); t = list(range(n + 8, n + 8 + max(0, n - 1)))
    for x in range(1 << n):
        flips = [addr[i] for i in range(n) if not (x >> i) & 1]
        for q in flips:
            c.x(q)
        ctrl = addr[0]
        for i in range(1, n):
            c.and_compute(ctrl, addr[i], t[i - 1]); ctrl = t[i - 1]
        for k in range(8):
            if (table[x] >> k) & 1:
                c.cx(ctrl, out[k])
        for i in range(n - 1, 0, -1):
            c.and_uncompute(t[i - 2] if i >= 2 else addr[0], addr[i], t[i - 1])
        for q in flips:
            c.x(q)
    return c


def _xform(n, pre, table):
    """Table seen by a circuit that runs after the CNOT prefix `pre` on the address."""
    N = 1 << n
    t2 = [0] * N
    for x in range(N):
        y = x
        for (c, t) in pre:
            if (y >> c) & 1:
                y ^= 1 << t
        t2[y] = table[x]
    return t2


def _proxy(n, a, table):
    """Cheap screen: how many cross matrices are singular (more is better), then the rank sum."""
    b = n - a
    A = _moebius(table, n)
    nS = 1 << a
    nT = 1 << b
    M = [[0] * nT for _k in range(8)]
    for S in range(1, nS):
        for T in range(1, nT):
            v = A[(S << b) | T]
            if v:
                for k in range(8):
                    if (v >> k) & 1:
                        M[k][T] |= 1 << S
    ranks = [_rank(M[k]) for k in range(8)]
    full = min(nS, nT) - 1
    s = 0
    for r in ranks:
        if r < full:
            s += 1
    return (-(s // 2), sum(ranks))


def _search(n, table, best, H=None):
    """Try linear changes of the address basis for the square split. Returns the improved best."""
    a = n // 2
    t0 = time.time()
    screen_budget = 4.0 if n >= 9 else 1.5
    total_budget = 15.0 if n >= 9 else 6.0
    max_runs = 4 if n >= 9 else 60
    cl = []
    for idx in range(1, 400):
        if time.time() - t0 > screen_budget:
            break
        try:
            rng = _Rng(555 + 1000 * n + idx)
            pre = []
            m = n + rng.below(2 * n + 1)
            for _g in range(m):
                c = rng.below(n)
                t = rng.below(n - 1)
                if t >= c:
                    t += 1
                pre.append((c, t))
            t2 = _xform(n, pre, table)
            key = _proxy(n, a, t2)
            cl.append((key, idx, pre, t2))
        except Exception:
            continue
    cl.sort(key=lambda e: (e[0], e[1]))
    runs = 0
    for (key, idx, pre, t2) in cl:
        if runs >= max_runs or time.time() - t0 > total_budget:
            break
        runs += 1
        try:
            po = []
            gates, nq = _gen3(n, a, t2, None, po)
            g2 = [('cx', c, t) for (c, t) in pre]
            g2 += gates
            g2 += [('cx', c, t) for (c, t) in reversed(pre)]
            if not _verify(n, g2, nq, table):
                continue
            tof = sum(1 for g in g2 if g[0] in ('ccx', 'ac'))
            score = tof * nq
            if H is not None and po:
                H.append((score, a, pre, t2, po[0]))
            if best is None or score < best[0]:
                best = (score, g2, nq)
        except Exception:
            continue
    return best


# ---------------------------------------------------------------------------------------------
# Output-basis change with three-kernel shared matrices
# ---------------------------------------------------------------------------------------------

def _cross(n, a, table):
    """The eight cross matrices, exactly as _gen3 builds them."""
    b = n - a
    A = _moebius(table, n)
    nS = 1 << a
    nT = 1 << b
    M = [[0] * nT for _k in range(8)]
    for S in range(1, nS):
        for T in range(1, nT):
            v = A[(S << b) | T]
            if v:
                for k in range(8):
                    if (v >> k) & 1:
                        M[k][T] |= 1 << S
    return M


def _combos(M, nT):
    """All 255 XOR-combinations of the cross matrices and their coranks."""
    N = [None] * 256
    N[0] = [0] * nT
    for m in range(1, 256):
        low = m & (-m)
        k = low.bit_length() - 1
        P = N[m ^ low]
        Mk = M[k]
        N[m] = [p ^ q for p, q in zip(P, Mk)]
    D = nT - 1
    cor = [0] * 256
    for m in range(1, 256):
        cor[m] = D - _rank(N[m])
    return N, cor


def _est(k1, k2, k3, D, memo):
    """Estimated Toffolis for a plane whose three matrices have coranks k1 >= k2 >= k3."""
    key = (k1, k2, k3)
    if key in memo:
        return memo[key]

    def h(r):
        if r < 0:
            r = 0
        return (r + 1) // 2

    best = h(D - k1) + h(D - k2)
    ks = k1 + k2 + k3
    pmax = (D - ks) // 2
    for p in (pmax, pmax - 1):
        if p < 0:
            continue
        l = D - ks - 2 * p
        if l < 0:
            continue
        for ls in range(l + 1):
            for l1 in range(l - ls + 1):
                l2 = l - ls - l1
                c = h(D - (k1 + k2 + p + ls)) + h(D - (k1 + k3 + p + l1)) + h(D - (k2 + k3 + p + l2))
                if c < best:
                    best = c
    memo[key] = best
    return best


def _planes(cor, D, memo):
    """All 2-dimensional subspaces {x, y, x ^ y} of the output masks, bucketed by estimated cost."""
    buckets = {}
    for x in range(1, 256):
        cx = cor[x]
        for y in range(x + 1, 256):
            z = x ^ y
            if z < y:
                continue
            t = sorted((cx, cor[y], cor[z]), reverse=True)
            c = _est(t[0], t[1], t[2], D, memo)
            lst = buckets.get(c)
            if lst is None:
                buckets[c] = [(x, y)]
            else:
                lst.append((x, y))
    return buckets


def _mred(v, mb):
    while v:
        h = v.bit_length() - 1
        e = mb.get(h)
        if e is None:
            return v
        v ^= e
    return 0


def _select(buckets, rng, runs):
    """Greedy choices of four independent planes, cheapest first. Returns sorted [(total, planes)]."""
    costs = sorted(buckets)
    found = {}
    for r in range(runs):
        mb = {}
        sel = []
        tot = 0
        for c in costs:
            lst = buckets[c]
            L = len(lst)
            off = rng.below(L) if r > 0 else 0
            for i in range(L):
                x, y = lst[(i + off) % L]
                rx = _mred(x, mb)
                if rx == 0:
                    continue
                hx = rx.bit_length() - 1
                mb[hx] = rx
                ry = _mred(y, mb)
                if ry == 0:
                    del mb[hx]
                    continue
                mb[ry.bit_length() - 1] = ry
                sel.append((x, y))
                tot += c
                if len(sel) == 4:
                    break
            if len(sel) == 4:
                break
        if len(sel) == 4:
            found[tuple(sorted(sel))] = tot
    return sorted((t, s) for s, t in found.items())


def _plane_best(N, cor, x, y, nT, rng, tries, cache):
    """Best real decomposition of a plane. Returns (cost, x, y, S or None)."""
    z = x ^ y
    tr = sorted([x, y, z], key=lambda m: (-cor[m], m))
    x, y = tr[0], tr[1]
    key = (x, y)
    if key in cache:
        return cache[key]
    X = N[x]
    Y = N[y]

    def cost(Z):
        return (_rank(Z) + 1) // 2

    bc = cost(X) + cost(Y)
    bS = None
    cands = []
    try:
        cands += _median3(X, Y, nT, rng, tries)
    except Exception:
        pass
    try:
        cands += _median_k(X, Y, nT, rng, 1)
        cands += _median_k(Y, X, nT, rng, 1)
    except Exception:
        pass
    for S in cands:
        c = cost(S) + cost([p ^ q for p, q in zip(X, S)]) + cost([p ^ q for p, q in zip(Y, S)])
        if c < bc:
            bc = c
            bS = S
    res = (bc, x, y, bS)
    cache[key] = res
    return res


def _make_pats(N, plan):
    """plan: four (x, y, S). Returns the pattern dict over real output masks for _gen3."""
    W = []
    for (x, y, _S) in plan:
        W.append(x)
        W.append(y)
    rows = [[W[j], 1 << j] for j in range(8)]
    for k in range(8):
        piv = None
        for i in range(k, 8):
            if (rows[i][0] >> k) & 1:
                piv = i
                break
        if piv is None:
            raise ValueError("dependent masks")
        rows[k], rows[piv] = rows[piv], rows[k]
        for i in range(8):
            if i != k and (rows[i][0] >> k) & 1:
                rows[i][0] ^= rows[k][0]
                rows[i][1] ^= rows[k][1]
    col = [0] * 8
    for k in range(8):
        ck = rows[k][1]
        for j in range(8):
            if (ck >> j) & 1:
                col[j] |= 1 << k
    pats = {}

    def add(w, X):
        if w == 0:
            raise ValueError("empty pattern")
        if w in pats:
            pats[w] = [p ^ q for p, q in zip(pats[w], X)]
        else:
            pats[w] = list(X)

    for i, (x, y, S) in enumerate(plan):
        r1 = col[2 * i]
        r2 = col[2 * i + 1]
        X = N[x]
        Y = N[y]
        if S is None:
            add(r1, X)
            add(r2, Y)
        else:
            add(r1, [p ^ q for p, q in zip(X, S)])
            add(r2, [p ^ q for p, q in zip(Y, S)])
            add(r1 ^ r2, S)
    return pats


def _mkpre(n, idx):
    pre = []
    if idx == 0:
        return pre
    rng = _Rng(909 + 1000 * n + idx)
    m = n + rng.below(2 * n + 1)
    for _g in range(m):
        c = rng.below(n)
        t = rng.below(n - 1)
        if t >= c:
            t += 1
        pre.append((c, t))
    return pre


def _search2(n, table, best, H=None):
    """Output-basis planes with three-kernel sharing, over linear changes of the address."""
    a = n // 2
    nT = 1 << (n - a)
    D = nT - 1
    t0 = time.time()
    big = n >= 9
    screen_budget = 4.0 if big else 1.5
    total_budget = 12.0 if big else 4.5
    max_runs = 3 if big else 30
    tries = 3 if big else 4
    memo = {}
    cl = []
    for idx in range(0, 300):
        if idx > 0 and time.time() - t0 > screen_budget:
            break
        try:
            pre = _mkpre(n, idx)
            t2 = _xform(n, pre, table)
            M = _cross(n, a, t2)
            N, cor = _combos(M, nT)
            buckets = _planes(cor, D, memo)
            sels = _select(buckets, _Rng(31 * idx + 7), 4)
            if not sels:
                continue
            cl.append((sels[0][0], idx, pre))
        except Exception:
            continue
    cl.sort(key=lambda e: (e[0], e[1]))
    runs = 0
    for (_est_tot, idx, pre) in cl:
        if runs >= max_runs or time.time() - t0 > total_budget:
            break
        runs += 1
        try:
            t2 = _xform(n, pre, table)
            M = _cross(n, a, t2)
            N, cor = _combos(M, nT)
            buckets = _planes(cor, D, memo)
            sels = _select(buckets, _Rng(31 * idx + 7), 12 if big else 30)
            rng = _Rng(4242 + idx)
            cache = {}
            bplan = None
            for (_tot, sel) in sels[:(3 if big else 6)]:
                plan = []
                c = 0
                for (x, y) in sel:
                    pc, px, py, pS = _plane_best(N, cor, x, y, nT, rng, tries, cache)
                    c += pc
                    plan.append((px, py, pS))
                if bplan is None or c < bplan[0]:
                    bplan = (c, plan)
            if bplan is None:
                continue
            pats = _make_pats(N, bplan[1])
            gates, nq = _gen3(n, a, t2, pats)
            g2 = [('cx', c, t) for (c, t) in pre]
            g2 += gates
            g2 += [('cx', c, t) for (c, t) in reversed(pre)]
            if not _verify(n, g2, nq, table):
                continue
            tof = sum(1 for g in g2 if g[0] in ('ccx', 'ac'))
            score = tof * nq
            if H is not None:
                H.append((score, a, pre, t2, pats))
            if best is None or score < best[0]:
                best = (score, g2, nq)
        except Exception:
            continue
    return best


def _post(n, table, H, best):
    """Rebuild the best pattern plans with time-multiplexed h-monomials (fewer qubits)."""
    t0 = time.time()
    H2 = sorted(H, key=lambda e: e[0])
    for (_sc, a, pre, t2, pats) in H2[:6]:
        if time.time() - t0 > 20.0:
            break
        for kcap in (64, 12, 11, 10, 8, 6, 4):
            try:
                gates, nq = _gen4(n, a, t2, pats, kcap)
                g2 = [('cx', c, t) for (c, t) in pre]
                g2 += gates
                g2 += [('cx', c, t) for (c, t) in reversed(pre)]
                if not _verify(n, g2, nq, table):
                    continue
                tof = sum(1 for g in g2 if g[0] in ('ccx', 'ac'))
                score = tof * nq
                if best is None or score < best[0]:
                    best = (score, g2, nq)
                break
            except Exception:
                continue
    return best


_CACHE = {}


def _best(n):
    if n in _CACHE:
        return _CACHE[n]
    best = None
    try:
        table = DATA[: 1 << n]
        if len(table) == (1 << n):
            H = []
            for a in range(0, n + 1):
                for variant in (3, 0, 1, 2):
                    try:
                        po = []
                        if variant == 3:
                            gates, nq = _gen3(n, a, table, None, po)
                        elif variant == 0:
                            gates, nq = _gen2(n, a, table, True)
                        elif variant == 1:
                            gates, nq = _gen2(n, a, table, False)
                        else:
                            gates, nq = _gen(n, a, table)
                        if not _verify(n, gates, nq, table):
                            continue
                        tof = sum(1 for g in gates if g[0] in ('ccx', 'ac'))
                        score = tof * nq
                        if variant == 3 and po:
                            H.append((score, a, [], table, po[0]))
                        if best is None or score < best[0]:
                            best = (score, gates, nq)
                    except Exception:
                        continue
            if n >= 6 and n % 2 == 0:
                try:
                    nb = _search(n, table, best, H)
                    if nb is not None:
                        best = nb
                except Exception:
                    pass
                try:
                    nb = _search2(n, table, best, H)
                    if nb is not None:
                        best = nb
                except Exception:
                    pass
            if n >= 6 and H:
                try:
                    nb = _post(n, table, H, best)
                    if nb is not None:
                        best = nb
                except Exception:
                    pass
    except Exception:
        best = None
    _CACHE[n] = best
    return best


def build(n: int) -> ReversibleCircuit:
    best = _best(n)
    if best is None:
        return _baseline(n)
    _, gates, nq = best
    c = ReversibleCircuit(nq)
    for g in gates:
        op = g[0]
        if op == 'x':
            c.x(g[1])
        elif op == 'cx':
            c.cx(g[1], g[2])
        elif op == 'ccx':
            c.ccx(g[1], g[2], g[3])
        elif op == 'ac':
            c.and_compute(g[1], g[2], g[3])
        else:
            c.and_uncompute(g[1], g[2], g[3])
    return c
