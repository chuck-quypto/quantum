"""qrom via the algebraic normal form (ANF) of the table.

Split the address into high bits h (a bits) and low bits l (b = n - a bits).
  out[k] = XOR over monomials T of l:  m_T(l) * g_{T,k}(h)
All monomials of h are computed once into ancillas (2^a - a - 1 ANDs, uncomputed for free), so every
g_{T,k}(h) is a linear form over available qubits and costs only CNOTs (accumulated in place on a pivot).
The T = 0 term is free; every other (T, k) costs one Toffoli. Monomials of l are built on the fly from
two stored halves with one AND into a shared temp. The split a is chosen per n to minimise
Toffolis * qubits. Each candidate is checked by a bit-parallel simulation over all inputs; if nothing
verifies, the naive multi-controlled baseline is used instead.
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


def _gen(n, a, table):
    """Return (gates, n_qubits) for the split with a high bits and n - a low bits."""
    b = n - a
    N = 1 << n
    # Moebius transform: A[mask] bit k = ANF coefficient of monomial `mask` for output bit k.
    A = list(table)
    for i in range(n):
        bit = 1 << i
        for x in range(N):
            if x & bit:
                A[x] ^= A[x ^ bit]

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

    # T = 0: purely linear in the available monomial qubits, free.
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
    init = []
    for i in range(n):
        v = 0
        for x in range(N):
            if (x >> i) & 1:
                v |= 1 << x
        init.append(v)
        s[i] = v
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


def build(n: int) -> ReversibleCircuit:
    best = None
    try:
        table = DATA[: 1 << n]
        if len(table) == (1 << n):
            for a in range(0, n + 1):
                try:
                    gates, nq = _gen(n, a, table)
                    if not _verify(n, gates, nq, table):
                        continue
                    tof = sum(1 for g in gates if g[0] in ('ccx', 'ac'))
                    score = tof * nq
                    if best is None or score < best[0]:
                        best = (score, gates, nq)
                except Exception:
                    continue
    except Exception:
        best = None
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
