"""Popcount by block-wise carry-save accumulation into the count register.

Each block of x bits is added into count level by level: two bits of weight
2^k plus count[k] go through a full adder (1 Toffoli) whose carry lands in an
ancilla of weight 2^(k+1). A leftover single bit is half-added, with static
bounds on the running count used to skip carries that cannot occur. Carries
are uncomputed for free with and_uncompute after each block, so ancillas are
reused across blocks. The block size is chosen to minimise Toffolis * qubits.
"""
import heapq
import math

from qwb.referees.reversible import ReversibleCircuit


def _plan(n, w, B):
    ops = []
    x = list(range(n))
    r = list(range(n, n + w))
    base = n + w
    free = []
    state = {"next": base, "tof": 0}

    def alloc():
        if free:
            return heapq.heappop(free)
        q = state["next"]
        state["next"] += 1
        return q

    def release(q):
        heapq.heappush(free, q)

    def cx(a, b):
        ops.append(("cx", a, b))

    M = 0
    for start in range(0, n, B):
        bits = x[start:start + B]
        M_new = M + len(bits)
        records = []
        cur = list(bits)
        k = 0
        while cur:
            ck = r[k]
            nxt = []
            single = None
            fas = []
            lst = list(cur)
            carry_possible = M_new >= (1 << (k + 1))
            if len(lst) % 2 == 1:
                s = lst.pop(0)
                old_maybe = M >= (1 << k)
                if (not old_maybe) or (not carry_possible):
                    cx(s, ck)
                elif len(lst) == 0 and M_new < (1 << (k + 2)):
                    ops.append(("ccx", s, ck, r[k + 1]))
                    state["tof"] += 1
                    cx(s, ck)
                else:
                    t = alloc()
                    ops.append(("and", s, ck, t))
                    state["tof"] += 1
                    cx(s, ck)
                    nxt.append(t)
                    single = (s, t)
            for i in range(0, len(lst), 2):
                b1, b2 = lst[i], lst[i + 1]
                if not carry_possible:
                    cx(b1, ck)
                    cx(b2, ck)
                    continue
                t = alloc()
                cx(ck, b1)
                cx(ck, b2)
                ops.append(("and", b1, b2, t))
                state["tof"] += 1
                cx(ck, t)
                cx(ck, b1)
                cx(ck, b2)
                cx(b1, ck)
                cx(b2, ck)
                nxt.append(t)
                fas.append((b1, b2, t))
            records.append((k, single, fas))
            cur = nxt
            k += 1

        # Uncompute carries, top level first, keeping the count register.
        for (k, single, fas) in reversed(records):
            ck = r[k]
            for (b1, b2, t) in reversed(fas):
                cx(b2, ck)
                cx(b1, ck)
                cx(ck, b1)
                cx(ck, b2)
                cx(ck, t)
                ops.append(("uand", b1, b2, t))
                cx(ck, b1)
                cx(ck, b2)
                release(t)
            if single is not None:
                s, t = single
                cx(s, ck)
                ops.append(("uand", s, ck, t))
                cx(s, ck)
                release(t)
            for (b1, b2, t) in fas:
                cx(b1, ck)
                cx(b2, ck)
        M = M_new

    return ops, state["tof"], state["next"]


def build(n: int) -> ReversibleCircuit:
    w = max(1, math.ceil(math.log2(n + 1)))
    best = None
    for B in range(1, n + 1):
        ops, tof, nq = _plan(n, w, B)
        key = (max(tof, 1) * nq, tof, nq)
        if best is None or key < best[0]:
            best = (key, ops, nq)
    _, ops, nq = best

    c = ReversibleCircuit(nq)
    for op in ops:
        kind = op[0]
        if kind == "cx":
            c.cx(op[1], op[2])
        elif kind == "ccx":
            c.ccx(op[1], op[2], op[3])
        elif kind == "and":
            c.and_compute(op[1], op[2], op[3])
        elif kind == "uand":
            c.and_uncompute(op[1], op[2], op[3])
    return c
