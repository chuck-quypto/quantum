"""Popcount by block-wise carry-save accumulation with a virtual parity bit.

Blocks of x bits are added into count level by level (full adder = 1 Toffoli).
Tricks used to save qubits:
  * count[0] is just the parity of x, so it is only written at the very end
    (CNOTs).  During the computation the running parity is XORed in from the
    already processed x bits when needed, and count[0] serves as scratch.
  * count bits that are provably still zero during a block serve as scratch.
  * carries are written directly into count[k+1] (no ancilla) when that bit is
    known to be zero, or when no carry out of level k+1 is possible.
  * block boundaries are chosen by dynamic programming to minimise
    Toffolis * qubits.
"""
import math

from qwb.referees.reversible import ReversibleCircuit


def _block(n, w, M, B, pool):
    ops = []
    r = [n + k for k in range(w)]
    Mn = M + B
    nz = [M >= (1 << k) for k in range(w + 3)]
    st = {"used": 0, "tof": 0}

    def cx(a, b):
        ops.append(("cx", a, b))

    def target(k):
        if Mn < (1 << (k + 2)):
            return r[k + 1], True
        if not nz[k + 1]:
            nz[k + 1] = True
            return r[k + 1], True
        t = pool[st["used"]]
        st["used"] += 1
        return t, False

    def gate(a, b, T, direct):
        ops.append(("ccx" if direct else "and", a, b, T))
        st["tof"] += 1

    # ---------- level 0 (parity is virtual: XOR of processed x bits) ----------
    rec0 = []
    cur = []

    def ha0(s, T, mode):
        wq = s - 1
        for i in range(wq):
            cx(i, wq)
        if mode == "u":
            ops.append(("uand", s, wq, T))
        else:
            gate(s, wq, T, mode == "d")
        for i in range(wq):
            cx(i, wq)

    def fa0(j, T, mode):
        b1, b2 = j, j + 1
        for i in range(j):
            cx(i, b1)
            cx(i, b2)
        if mode == "u":
            for i in range(j):
                cx(i, T)
            ops.append(("uand", b1, b2, T))
        else:
            gate(b1, b2, T, mode == "d")
            for i in range(j):
                cx(i, T)
        for i in range(j):
            cx(i, b1)
            cx(i, b2)

    if Mn >= 2:
        j = M
        if B % 2 == 1:
            s = M
            j = M + 1
            if M >= 1:
                T, direct = target(0)
                ha0(s, T, "d" if direct else "a")
                if not direct:
                    cur.append(T)
                    rec0.append(("ha", s, T))
        while j + 1 < Mn:
            T, direct = target(0)
            fa0(j, T, "d" if direct else "a")
            if not direct:
                cur.append(T)
                rec0.append(("fa", j, T))
            j += 2

    # ---------- higher levels ----------
    records = []
    k = 1
    while cur:
        ck = r[k]
        items = []
        nxt = []
        cp = Mn >= (1 << (k + 1))
        lst = list(cur)
        if len(lst) % 2 == 1:
            s = lst.pop(0)
            if nz[k] and cp:
                T, direct = target(k)
                gate(s, ck, T, direct)
                cx(s, ck)
                if direct:
                    items.append(((s,), None))
                else:
                    items.append(((s,), T))
                    nxt.append(T)
            else:
                cx(s, ck)
                items.append(((s,), None))
            nz[k] = True
        for i in range(0, len(lst), 2):
            b1, b2 = lst[i], lst[i + 1]
            if not cp:
                cx(b1, ck)
                cx(b2, ck)
                items.append(((b1, b2), None))
            else:
                T, direct = target(k)
                cx(ck, b1)
                cx(ck, b2)
                gate(b1, b2, T, direct)
                cx(ck, T)
                cx(ck, b1)
                cx(ck, b2)
                cx(b1, ck)
                cx(b2, ck)
                if direct:
                    items.append(((b1, b2), None))
                else:
                    items.append(((b1, b2), T))
                    nxt.append(T)
            nz[k] = True
        records.append((k, items))
        cur = nxt
        k += 1

    # ---------- uncompute scratch carries, top level first ----------
    for (k, items) in reversed(records):
        if all(T is None for (_, T) in items):
            continue
        ck = r[k]
        for (bits, T) in reversed(items):
            for b in bits:
                cx(b, ck)
            if T is not None:
                if len(bits) == 1:
                    ops.append(("uand", bits[0], ck, T))
                else:
                    b1, b2 = bits
                    cx(ck, b1)
                    cx(ck, b2)
                    cx(ck, T)
                    ops.append(("uand", b1, b2, T))
                    cx(ck, b1)
                    cx(ck, b2)
        for (bits, T) in items:
            for b in bits:
                cx(b, ck)

    for (kind, a, T) in reversed(rec0):
        if kind == "ha":
            ha0(a, T, "u")
        else:
            fa0(a, T, "u")

    return ops, st["tof"], st["used"]


def _free_bits(n, w, Mn):
    fb = [n]
    for j in range(1, w):
        if (1 << j) > Mn:
            fb.append(n + j)
    return fb


def build(n: int) -> ReversibleCircuit:
    w = max(1, math.ceil(math.log2(n + 1)))
    anc_list = [n + w + i for i in range(n + 4)]

    # cost table
    cost = {}
    for M in range(n):
        for B in range(1, n - M + 1):
            fb = _free_bits(n, w, M + B)
            _, tof, used = _block(n, w, M, B, fb + anc_list)
            cost[(M, B)] = (tof, max(0, used - len(fb)))

    INF = float("inf")
    best = None
    for A in range(0, n + 1):
        f = [INF] * (n + 1)
        back = [0] * (n + 1)
        f[0] = 0
        for m in range(1, n + 1):
            for B in range(1, m + 1):
                tof, anc = cost[(m - B, B)]
                if anc <= A and f[m - B] + tof < f[m]:
                    f[m] = f[m - B] + tof
                    back[m] = B
        if f[n] == INF:
            continue
        blocks = []
        m = n
        while m > 0:
            B = back[m]
            blocks.append((m - B, B))
            m -= B
        blocks.reverse()
        real_anc = max(cost[b][1] for b in blocks)
        key = (max(f[n], 1) * (n + w + real_anc), f[n], real_anc)
        if best is None or key < best[0]:
            best = (key, blocks, real_anc)

    _, blocks, real_anc = best
    c = ReversibleCircuit(n + w + real_anc)
    for (M, B) in blocks:
        fb = _free_bits(n, w, M + B)
        ops, _, _ = _block(n, w, M, B, fb + anc_list)
        for op in ops:
            kind = op[0]
            if kind == "cx":
                c.cx(op[1], op[2])
            elif kind == "ccx":
                c.ccx(op[1], op[2], op[3])
            elif kind == "and":
                c.and_compute(op[1], op[2], op[3])
            else:
                c.and_uncompute(op[1], op[2], op[3])
    # count[0] = parity of x
    for i in range(n):
        c.cx(i, n)
    return c
