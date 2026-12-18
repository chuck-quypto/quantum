"""Lookup of T_n[x] = top byte of (x*A + n*B) mod 2^32, exploiting that the table is linear arithmetic.

Split the address bits into 2 or 3 parts.  A*x + c is then a sum of one small table per part, and
the top byte of the sum equals the top byte of a sum of short (8+g bit) integers W_j(part_j):
  * 2 parts: exact "rank" construction (g = size of the smaller part): the carry out of the low 24
    bits is a comparison u(l) >= theta(h), which only depends on the rank of u(l).
  * 3 parts: truncated tables with per-entry integer corrections found by a min-conflicts search.
    New: for n >= 10 an extra bounded search over random bit layouts tries to lower the number of
    guard bits g further (each guard bit removed saves 2 Toffolis and 2 qubits).
Every table candidate is checked exhaustively.

Circuit: materialise all monomials of each part (2^s - s - 1 ANDs), which makes every bit of every
W_j a free CNOT combination; add the short integers with a carry-save / ripple network where each
full adder costs one AND (operands are 'hosted' temporarily on existing qubits by CNOTs).
The last carry into each of the top 8 columns is computed directly on the matching out qubit;
during the undo pass, at the moment that carry would be uncomputed, the rest of the column sum is
XORed onto it instead, turning it into the output bit.  This saves up to 8 ancilla qubits.
Each candidate circuit is simulated on all inputs; the best verified one (Toffolis * qubits) is used,
with the earlier constructions kept as fallbacks."""
import itertools
import random
import time

from qwb.referees.reversible import ReversibleCircuit

A_MUL = 0x9E3779B1
B_MUL = 0x7F4A7C15
M32 = (1 << 32) - 1
ZERO = (frozenset(), 0)


# ----------------------------------------------------------------------------- fallback (ANF split)
def _anf(n, table):
    res = []
    for k in range(8):
        arr = [(table[x] >> k) & 1 for x in range(1 << n)]
        for i in range(n):
            bit = 1 << i
            for x in range(1 << n):
                if x & bit:
                    arr[x] ^= arr[x ^ bit]
        res.append(arr)
    return res


def _gen(n, b, anf):
    a = n - b
    ops = []
    tof = [0]
    xl = list(range(a, n))
    out = list(range(n, n + 8))
    nxt = n + 8

    mono = {}
    for i in range(a):
        mono[1 << i] = i
    computes = []
    for mask in range(1, 1 << a):
        if mask & (mask - 1) == 0:
            continue
        low = mask & -mask
        rest = mask ^ low
        q = nxt
        nxt += 1
        mono[mask] = q
        ops.append(("and", mono[rest], mono[low], q))
        tof[0] += 1
        computes.append((mono[rest], mono[low], q))

    anc = list(range(nxt, nxt + max(0, b - 1)))
    nq = nxt + max(0, b - 1)

    def leaf(ctrl, sl):
        base = sl << a
        for k in range(8):
            row = anf[k]
            const = row[base]
            nonconst = [sh for sh in range(1, 1 << a) if row[base | sh]]
            if ctrl is None:
                for sh in nonconst:
                    ops.append(("cx", mono[sh], out[k]))
                if const:
                    ops.append(("x", out[k]))
            else:
                if const:
                    ops.append(("cx", ctrl, out[k]))
                if nonconst:
                    p = mono[nonconst[0]]
                    others = [mono[sh] for sh in nonconst[1:]]
                    for o in others:
                        ops.append(("cx", o, p))
                    ops.append(("ccx", ctrl, p, out[k]))
                    tof[0] += 1
                    for o in reversed(others):
                        ops.append(("cx", o, p))

    def walk(ctrl, level, sl, depth):
        if level == 0:
            leaf(ctrl, sl)
            return
        bit = xl[level - 1]
        walk(ctrl, level - 1, sl, depth)
        sl2 = sl | (1 << (level - 1))
        if ctrl is None:
            walk(bit, level - 1, sl2, depth)
        else:
            t = anc[depth]
            ops.append(("and", ctrl, bit, t))
            tof[0] += 1
            walk(t, level - 1, sl2, depth + 1)
            ops.append(("unand", ctrl, bit, t))

    walk(None, b, 0, 0)

    for (r, l, q) in reversed(computes):
        ops.append(("unand", r, l, q))

    return ops, nq, tof[0]


# ----------------------------------------------------------------------------- table helpers
def _spread(v, bits):
    r = 0
    for i, b in enumerate(bits):
        if (v >> i) & 1:
            r |= 1 << b
    return r


def _zs(n, parts):
    cb = (n * B_MUL) & M32
    zs = []
    for j, bits in enumerate(parts):
        z = []
        for v in range(1 << len(bits)):
            val = _spread(v, bits) * A_MUL
            if j == 0:
                val += cb
            z.append(val & M32)
        zs.append(z)
    return zs


def _pvals(n, parts):
    res = []
    for bits in parts:
        lst = []
        for x in range(1 << n):
            v = 0
            for i, b in enumerate(bits):
                if (x >> b) & 1:
                    v |= 1 << i
            lst.append(v)
        res.append(lst)
    return res


def _check(n, parts, W, g, T):
    p = 8 + g
    mask = (1 << p) - 1
    pv = _pvals(n, parts)
    for x in range(1 << n):
        s = 0
        for j in range(len(parts)):
            s += W[j][pv[j][x]]
        if ((s & mask) >> g) != T[x]:
            return False
    return True


def _rank_tables(n, parts):
    zs = _zs(n, parts)
    if len(parts[0]) <= len(parts[1]):
        r, s = 0, 1
    else:
        r, s = 1, 0
    g = len(parts[r])
    m = 1 << g
    p = 8 + g
    mask = (1 << p) - 1
    l24 = (1 << 24) - 1
    lowr = [z & l24 for z in zs[r]]
    order = sorted(range(m), key=lambda v: (lowr[v], v))
    rank = [0] * m
    for i, v in enumerate(order):
        rank[v] = i
    W = [None, None]
    W[r] = [(((zs[r][v] >> 24) << g) + rank[v]) & mask for v in range(m)]
    ws = []
    for v in range(len(zs[s])):
        theta = (1 << 24) - (zs[s][v] & l24)
        t = 0
        for u in lowr:
            if u < theta:
                t += 1
        ws.append((((zs[s][v] >> 24) << g) + m - t) & mask)
    W[s] = ws
    return W, g


def _search(n, parts, T, g, rng):
    p = 8 + g
    mask = (1 << p) - 1
    sh = 24 - g
    zs = _zs(n, parts)
    base = [[zv >> sh for zv in z] for z in zs]
    N = 1 << n
    np_ = len(parts)
    pv = _pvals(n, parts)
    groups = [[[] for _ in range(1 << len(bits))] for bits in parts]
    for j in range(np_):
        pj = pv[j]
        gj = groups[j]
        for x in range(N):
            gj[pj[x]].append(x)
    variables = [(j, v) for j in range(np_) for v in range(1 << len(parts[j]))]
    dom = (-1, 0, 1, 2)

    for attempt in range(2):
        if attempt == 0:
            k = [[0] * len(b) for b in base]
            for v in range(len(k[0])):
                k[0][v] = 1
        else:
            k = [[rng.choice((0, 1)) for _ in b] for b in base]
        tot = []
        for x in range(N):
            s = 0
            for j in range(np_):
                v = pv[j][x]
                s += base[j][v] + k[j][v]
            tot.append(s)
        bestbad = None
        for sweep in range(31):
            bad = 0
            for x in range(N):
                if ((tot[x] & mask) >> g) != T[x]:
                    bad += 1
            if bad == 0:
                return [[(base[j][v] + k[j][v]) & mask for v in range(len(base[j]))]
                        for j in range(np_)]
            if sweep == 30:
                break
            if bestbad is None or bad < bestbad:
                bestbad = bad
            if sweep >= 8 and bestbad > 8:
                break
            rng.shuffle(variables)
            for (j, v) in variables:
                xs = groups[j][v]
                cur = k[j][v]
                bc = None
                bl = []
                for cand in dom:
                    d = cand - cur
                    c = 0
                    for x in xs:
                        if (((tot[x] + d) & mask) >> g) != T[x]:
                            c += 1
                    if bc is None or c < bc:
                        bc = c
                        bl = [cand]
                    elif c == bc:
                        bl.append(cand)
                if cur in bl and rng.random() < 0.7:
                    new = cur
                else:
                    new = rng.choice(bl)
                if new != cur:
                    d = new - cur
                    for x in xs:
                        tot[x] += d
                    k[j][v] = new
    return None


def _three_way(n, T):
    if n < 5:
        return None
    rng = random.Random(12345 + n)
    q, r = divmod(n, 3)
    sizes = [q + (1 if i < r else 0) for i in range(3)]
    perms = sorted(set(itertools.permutations(sizes)))
    layouts = []
    for sz in perms:
        parts = []
        pos = 0
        for s in sz:
            parts.append(list(range(pos, pos + s)))
            pos += s
        layouts.append(parts)
    for _ in range(3):
        bits = list(range(n))
        rng.shuffle(bits)
        sz = sorted(sizes, reverse=True)
        parts = []
        pos = 0
        for s in sz:
            parts.append(sorted(bits[pos:pos + s]))
            pos += s
        layouts.append(parts)
    best = None
    glo = max(1, n - 6)
    for parts in layouts:
        ghi = best[0] if best is not None else 25
        for g in range(glo, ghi):
            W = _search(n, parts, T, g, rng)
            if W is not None and _check(n, parts, W, g, T):
                best = (g, parts, W)
                break
    return best


def _extra(n, T, res):
    """Bounded extra search over random layouts for fewer guard bits (only for n >= 10)."""
    if res is None or n < 10:
        return []
    t0 = time.time()
    rng = random.Random(777 + n)
    g = res[0]
    q, r = divmod(n, 3)
    sizes = sorted([q + (1 if i < r else 0) for i in range(3)], reverse=True)
    found = []
    for _ in range(60):
        if g <= 1 or time.time() - t0 > 15.0:
            break
        bits = list(range(n))
        rng.shuffle(bits)
        parts = []
        pos = 0
        for s in sizes:
            parts.append(sorted(bits[pos:pos + s]))
            pos += s
        W = _search(n, parts, T, g - 1, rng)
        if W is not None and _check(n, parts, W, g - 1, T):
            g -= 1
            found.append((g, parts, W))
    return found


# ----------------------------------------------------------------------------- adder circuit
def _fxor(f1, f2):
    return (f1[0] ^ f2[0], f1[1] ^ f2[1])


def _gen_add(n, parts, W, g, reuse=False):
    p = 8 + g
    ops = []
    nxt = [n + 8]

    def new():
        q = nxt[0]
        nxt[0] += 1
        return q

    cols = [[] for _ in range(p)]
    for j, bits in enumerate(parts):
        s = len(bits)
        size = 1 << s
        arrs = []
        for i in range(p):
            arr = [(W[j][v] >> i) & 1 for v in range(size)]
            for t in range(s):
                bit = 1 << t
                for v in range(size):
                    if v & bit:
                        arr[v] ^= arr[v ^ bit]
            arrs.append(arr)
        needed = [False] * size
        for arr in arrs:
            for m in range(1, size):
                if arr[m]:
                    needed[m] = True
        for m in range(size - 1, 0, -1):
            if needed[m] and (m & (m - 1)) != 0:
                low = m & -m
                needed[m ^ low] = True
        mono = {}
        for i in range(s):
            mono[1 << i] = bits[i]
        for m in range(1, size):
            if m & (m - 1) == 0:
                continue
            if not needed[m]:
                continue
            low = m & -m
            rest = m ^ low
            q = new()
            ops.append(("and", mono[rest], mono[low], q))
            mono[m] = q
        for i in range(p):
            arr = arrs[i]
            f = (frozenset(mono[m] for m in range(1, size) if arr[m]), arr[0])
            if f[0] or f[1]:
                cols[i].append(f)

    scratch = [None, None]

    def get_scratch(i):
        if scratch[i] is None:
            scratch[i] = new()
        return scratch[i]

    def and_forms(l1, l2):
        q1, c1 = l1
        q2, c2 = l2
        if not q1:
            return (l2 if c1 else ZERO), None, None
        if not q2:
            return (l1 if c2 else ZERO), None, None
        if q1 == q2:
            if c1 == c2:
                return l1, None, None
            return ZERO, None, None
        prep = []
        d1 = q1 - q2
        d2 = q2 - q1
        if d1:
            h1 = min(d1)
            for q in sorted(q1):
                if q != h1:
                    prep.append(("cx", q, h1))
        else:
            h1 = get_scratch(0)
            for q in sorted(q1):
                prep.append(("cx", q, h1))
        if c1:
            prep.append(("x", h1))
        if d2:
            h2 = min(d2)
            for q in sorted(q2):
                if q != h2:
                    prep.append(("cx", q, h2))
        else:
            h2 = get_scratch(1)
            for q in sorted(q2):
                prep.append(("cx", q, h2))
        if c2:
            prep.append(("x", h2))
        t = new()
        ops.extend(prep)
        aidx = len(ops)
        ops.append(("and", h1, h2, t))
        ops.extend(reversed(prep))
        return (frozenset([t]), 0), t, aidx

    carries = []  # (target column, and index, fix start, fix end, qubit)
    outs = []
    for i in range(p):
        col = cols[i]
        if i < p - 1:
            while len(col) >= 2:
                if len(col) >= 3:
                    trio = col[:3]
                    col = col[3:]
                else:
                    trio = col[:2] + [ZERO]
                    col = []
                trio.sort(key=lambda f: len(f[0]))
                c_, a_, b_ = trio
                ssum = _fxor(_fxor(a_, b_), c_)
                prod, tq, aidx = and_forms(_fxor(a_, c_), _fxor(b_, c_))
                if tq is not None:
                    fstart = len(ops)
                    for q in sorted(c_[0]):
                        ops.append(("cx", q, tq))
                    if c_[1]:
                        ops.append(("x", tq))
                    carries.append((i + 1, aidx, fstart, len(ops), tq))
                    carry = (frozenset([tq]), 0)
                else:
                    carry = _fxor(prod, c_)
                if ssum[0] or ssum[1]:
                    col.append(ssum)
                if carry[0] or carry[1]:
                    cols[i + 1].append(carry)
        total = ZERO
        for f in col:
            total = _fxor(total, f)
        if i >= g:
            outs.append(total)

    tof = sum(1 for op in ops if op[0] == "and")

    if not reuse:
        full = list(ops)
        for kk, f in enumerate(outs):
            for q in sorted(f[0]):
                full.append(("cx", q, n + kk))
            if f[1]:
                full.append(("x", n + kk))
        for op in reversed(ops):
            if op[0] == "and":
                full.append(("unand", op[1], op[2], op[3]))
            else:
                full.append(op)
        return full, nxt[0], tof

    # ---- reuse out qubits for the last carry into each top column
    chosen = {}
    for (colt, aidx, fstart, e, tq) in carries:
        if g <= colt <= p - 1:
            chosen[colt] = (aidx, fstart, e, tq)
    ren = {}
    for colt, (aidx, fstart, e, tq) in chosen.items():
        ren[tq] = n + (colt - g)
    nx = n + 8
    for q in range(n + 8, nxt[0]):
        if q not in ren:
            ren[q] = nx
            nx += 1

    def R(q):
        return ren.get(q, q)

    def rop(op):
        return (op[0],) + tuple(R(q) for q in op[1:])

    skip = set()
    by_e = {}
    for colt, (aidx, fstart, e, tq) in chosen.items():
        skip.add(aidx)
        for idx in range(fstart, e):
            skip.add(idx)
        by_e[e] = (colt, tq)

    full = [rop(op) for op in ops]
    for kk, f in enumerate(outs):
        if (g + kk) in chosen:
            continue
        for q in sorted(f[0]):
            full.append(("cx", R(q), n + kk))
        if f[1]:
            full.append(("x", n + kk))
    for idx in range(len(ops) - 1, -1, -1):
        if (idx + 1) in by_e:
            colt, tq = by_e[idx + 1]
            f = outs[colt - g]
            for q in sorted(f[0]):
                if q != tq:
                    full.append(("cx", R(q), n + colt - g))
            if f[1]:
                full.append(("x", n + colt - g))
        if idx in skip:
            continue
        op = ops[idx]
        if op[0] == "and":
            full.append(("unand", R(op[1]), R(op[2]), R(op[3])))
        else:
            full.append(rop(op))
    return full, nx, tof


# ----------------------------------------------------------------------------- classical verification
def _verify(n, ops, nq, T):
    N = 1 << n
    ALL = (1 << N) - 1
    st = [0] * nq
    init = []
    for i in range(n):
        v = 0
        for x in range(N):
            if (x >> i) & 1:
                v |= 1 << x
        init.append(v)
        st[i] = v
    for op in ops:
        kind = op[0]
        qs = op[1:]
        if len(set(qs)) != len(qs):
            return False
        for q in qs:
            if q < 0 or q >= nq:
                return False
        if kind == "x":
            st[op[1]] ^= ALL
        elif kind == "cx":
            st[op[2]] ^= st[op[1]]
        elif kind == "ccx":
            st[op[3]] ^= st[op[1]] & st[op[2]]
        elif kind == "and":
            if st[op[3]] != 0:
                return False
            st[op[3]] = st[op[1]] & st[op[2]]
        elif kind == "unand":
            if st[op[3]] != (st[op[1]] & st[op[2]]):
                return False
            st[op[3]] = 0
        else:
            return False
    for i in range(n):
        if st[i] != init[i]:
            return False
    for k in range(8):
        v = 0
        for x in range(N):
            if (T[x] >> k) & 1:
                v |= 1 << x
        if st[n + k] != v:
            return False
    for q in range(n + 8, nq):
        if st[q] != 0:
            return False
    return True


# ----------------------------------------------------------------------------- driver
def _best(n):
    T = [((x * A_MUL + n * B_MUL) % (1 << 32)) >> 24 for x in range(1 << n)]
    best = None

    # fallback: ANF split (previously verified construction)
    anf = _anf(n, T)
    for b in range(0, n + 1):
        ops, nq, tof = _gen(n, b, anf)
        key = (tof * nq, nq, tof)
        if best is None or key < best[0]:
            best = (key, ops, nq)

    # two-part rank construction
    for a in range(0, n + 1):
        try:
            parts = [list(range(0, a)), list(range(a, n))]
            W, g = _rank_tables(n, parts)
            if not _check(n, parts, W, g, T):
                continue
        except Exception:
            continue
        for reuse in (False, True):
            try:
                ops, nq, tof = _gen_add(n, parts, W, g, reuse)
                key = (tof * nq, nq, tof)
                if key < best[0] and _verify(n, ops, nq, T):
                    best = (key, ops, nq)
            except Exception:
                pass

    # three-part truncated construction
    try:
        res = _three_way(n, T)
    except Exception:
        res = None
    cands = []
    if res is not None:
        cands.append(res)
        try:
            cands.extend(_extra(n, T, res))
        except Exception:
            pass
    for (g, parts, W) in cands:
        for reuse in (False, True):
            try:
                ops, nq, tof = _gen_add(n, parts, W, g, reuse)
                key = (tof * nq, nq, tof)
                if key < best[0] and _verify(n, ops, nq, T):
                    best = (key, ops, nq)
            except Exception:
                pass

    return best[1], best[2]


_CACHE = {}


def build(n: int) -> ReversibleCircuit:
    if n not in _CACHE:
        _CACHE[n] = _best(n)
    ops, nq = _CACHE[n]
    c = ReversibleCircuit(nq)
    for op in ops:
        kind = op[0]
        if kind == "x":
            c.x(op[1])
        elif kind == "cx":
            c.cx(op[1], op[2])
        elif kind == "ccx":
            c.ccx(op[1], op[2], op[3])
        elif kind == "and":
            c.and_compute(op[1], op[2], op[3])
        else:
            c.and_uncompute(op[1], op[2], op[3])
    return c
