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
so that S, M_k1 + S and M_k2 + S all have low rank: S agrees with M_k1 on one subspace, with M_k2 on
another and vanishes on a third (built from pairs (a, b) with M_k1 a = M_k2 b).

New here:
  * kernel-aware shared matrices: when M_k1 and M_k2 are both singular, their kernel vectors are put
    into the shared basis with image 0 and one pair fewer is used, which makes the three ranks
    (even, even, even) and saves one Toffoli per pair (e.g. 14, 16, 16 instead of 16, 15, 16);
  * a search over invertible linear changes of the address (a CNOT prefix, undone at the end), screened
    by how many of the eight matrices become singular, so that the kernel trick applies to more pairs.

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


def _gen3(n, a, table):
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

    if nS >= 2 and nT >= 2:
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


def _search(n, table, best):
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
            gates, nq = _gen3(n, a, t2)
            g2 = [('cx', c, t) for (c, t) in pre]
            g2 += gates
            g2 += [('cx', c, t) for (c, t) in reversed(pre)]
            if not _verify(n, g2, nq, table):
                continue
            tof = sum(1 for g in g2 if g[0] in ('ccx', 'ac'))
            score = tof * nq
            if best is None or score < best[0]:
                best = (score, g2, nq)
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
            for a in range(0, n + 1):
                for variant in (3, 0, 1, 2):
                    try:
                        if variant == 3:
                            gates, nq = _gen3(n, a, table)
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
                        if best is None or score < best[0]:
                            best = (score, gates, nq)
                    except Exception:
                        continue
            if n >= 6 and n % 2 == 0:
                try:
                    nb = _search(n, table, best)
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
